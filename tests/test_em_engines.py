# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""Standard vs GPU EM engine on generated meshes.

The GPU kernels run on Warp's CPU device (BEAMONTARGET_WARP_DEVICE=cpu), so no
GPU is needed. Tests that need warp-lang are skipped without it.
"""
import os

import numpy as np
import pytest
import trimesh

os.environ.setdefault("BEAMONTARGET_WARP_DEVICE", "cpu")

from beamontarget.engine import engine as std_engine            # noqa: E402
from beamontarget.engine import engine_used                     # noqa: E402
from beamontarget.particles.particles import GaussianTwissBeam  # noqa: E402

N = 40_000
E0 = 1.0e5                     # eV: low energy, so the fields bend the beam visibly
FIELD = {"type": "composite", "components": {
    "Bz": {"mode": "fixed", "value": 0.02},
    "Ey": {"mode": "rid_ey", "v_rid_v": 5.0e3, "x_min_m": 1.0, "x_max_m": 2.0}}}
REACTIONS = {"type": "beam_gas_cross_sections", "background_density_m3": 1.0e20}


def _scene():
    """A wall behind the beam, two side plates (where bent ions land) and a far plate."""
    far = trimesh.creation.box(extents=(0.1, 0.8, 0.8)); far.apply_translation((4.0, 0.0, 0.0))
    up = trimesh.creation.box(extents=(3.0, 0.05, 0.8)); up.apply_translation((2.5, 0.3, 0.0))
    down = trimesh.creation.box(extents=(3.0, 0.05, 0.8)); down.apply_translation((2.5, -0.3, 0.0))
    meshes = [far, up, down]
    counts = [len(m.faces) for m in meshes]
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    return trimesh.util.concatenate(meshes), offsets, counts


def _sources(n=N, energy=(E0, E0)):
    return [GaussianTwissBeam(n, (0.0, 0.05, 0.0), (1.0, 0.0, 0.0), 0.0, 10.0, 5.0, 0.0, 10.0, 5.0,
                              energy_range=energy, total_current=1.0, charge_state=-1,
                              mass=1.6726e-27, source_index=0)]


def _run(fn, sources=None, seed=11, **kw):
    scene, off, cnt = _scene()
    np.random.seed(seed)
    args = dict(em_step_length_m=0.02, em_max_steps=2000, external_field_cfg=FIELD,
                reaction_model_cfg=REACTIONS, bounding_box_min_corner_m=[-0.5, -1.0, -1.0],
                bounding_box_max_corner_m=[5.0, 1.0, 1.0])
    args.update(kw)
    power, _, species = fn(scene, off, cnt, sources or _sources(), lambda e: np.ones_like(e),
                           20_000, 2, **args)
    obj = np.array([p.sum(dtype=np.float64) for p in power])
    spc = np.array([float(sum(a.sum(dtype=np.float64) for a in species.get(q, [])))
                    for q in (-1, 0, 1)])
    return obj, spc


def _assert_close(a, b, total_w, n):
    """Within 5 sigma of the binomial noise of a share, for two independent runs."""
    p = np.clip(np.maximum(a, b) / total_w, 1e-9, 1.0)
    sigma = np.sqrt(2.0 * p * (1.0 - p) / n) * total_w
    assert np.all(np.abs(a - b) <= 5.0 * sigma + 1e-6 * total_w), (a, b, sigma)


@pytest.fixture(scope="module")
def reference():
    return _run(std_engine.run_simulation_em_track_then_bvh)


def test_gpu_engine_matches_standard(reference):
    pytest.importorskip("warp")
    from beamontarget.engine import em_gpu, engine_gpu
    ok, desc = engine_gpu.gpu_status()
    if not ok:
        pytest.skip(desc)
    engine_used.reset()
    obj, spc = _run(em_gpu.run_simulation_em_gpu)
    assert engine_used.label("x") == "em-gpu"
    total = E0 * 1.0
    _assert_close(reference[0], obj, total, N)
    _assert_close(reference[1], spc, total, N)


def test_gpu_engine_with_dkd_and_fine_region_matches_standard_dkd():
    pytest.importorskip("warp")
    from beamontarget.engine import em_gpu, engine_gpu
    if not engine_gpu.gpu_status()[0]:
        pytest.skip("no Warp device")
    kw = dict(em_pusher="dkd", em_step_length_m=0.1, em_fine_region_min_m=[0.8, -1, -1],
              em_fine_region_max_m=[2.2, 1, 1], em_fine_step_length_m=0.02)
    ref = _run(std_engine.run_simulation_em_track_then_bvh, **kw)
    gpu = _run(em_gpu.run_simulation_em_gpu, **kw)
    _assert_close(ref[0], gpu[0], E0, N)
    _assert_close(ref[1], gpu[1], E0, N)


def test_gpu_random_streams_do_not_depend_on_launch_size(monkeypatch):
    pytest.importorskip("warp")
    from beamontarget.engine import em_gpu, engine_gpu
    if not engine_gpu.gpu_status()[0]:
        pytest.skip("no Warp device")
    small = _sources(n=8_000)
    one = _run(em_gpu.run_simulation_em_gpu, sources=small)
    monkeypatch.setattr(em_gpu, "MIN_CHUNK", 1000)
    monkeypatch.setattr(em_gpu, "MAX_CHUNK", 1000)
    many = _run(em_gpu.run_simulation_em_gpu, sources=small)
    np.testing.assert_allclose(one[0], many[0], rtol=1e-9)


def test_max_distance_zero_behaves_like_standard():
    """EM_MAX_DISTANCE_M = 0 stops every particle after its first step, as in the standard engine."""
    ref, _ = _run(std_engine.run_simulation_em_track_then_bvh, em_max_distance_m=0.0)
    assert np.all(ref == 0.0)
    pytest.importorskip("warp")
    from beamontarget.engine import em_gpu, engine_gpu
    if not engine_gpu.gpu_status()[0]:
        pytest.skip("no Warp device")
    gpu, _ = _run(em_gpu.run_simulation_em_gpu, em_max_distance_m=0.0)
    np.testing.assert_array_equal(gpu, ref)


def test_unsupported_case_falls_back_to_standard_engine_with_warning(capsys):
    """Impact records: the GPU engine runs the unchanged standard engine instead."""
    pytest.importorskip("warp")
    from beamontarget.engine import em_gpu
    scene, off, cnt = _scene()
    small = _sources(n=2_000)
    common = dict(em_step_length_m=0.05, em_max_steps=500, external_field_cfg=FIELD,
                  save_impact_flags=[True, False, False], max_impact_records=[10, None, None])
    np.random.seed(5)
    a, _, _ = em_gpu.run_simulation_em_gpu(scene, off, cnt, small, lambda e: np.ones_like(e),
                                           20_000, 1, **common)
    np.random.seed(5)
    b, _, _ = std_engine.run_simulation_em_track_then_bvh(scene, off, cnt, small,
                                                          lambda e: np.ones_like(e), 20_000, 1, **common)
    assert "WARNING" in capsys.readouterr().out
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_em_fraction_table_covers_energy_changes():
    pytest.importorskip("warp")
    from beamontarget.engine import em_gpu
    mode, const, table, e0, de = em_gpu.em_fraction_model(lambda e: 1.0 - e / 1e7, _sources())
    assert mode == 1 and e0 == 0.0
    top = e0 + de * (len(table) - 1)
    assert top >= 2 * E0
    x = 1.3 * E0
    assert abs(np.interp(x, e0 + de * np.arange(len(table)), table) - (1.0 - x / 1e7)) < 1e-12
