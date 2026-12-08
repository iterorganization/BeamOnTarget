# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""Fast compiled CPU EM engine vs the standard EM engine (skipped without numba)."""
import numpy as np
import pytest

from beamontarget.engine import engine as std_engine
from beamontarget.engine import engine_used

from test_em_engines import E0, FIELD, N, _assert_close, _run, _scene, _sources

em_fast = pytest.importorskip("beamontarget.engine.em_fast")
if not em_fast.status()[0]:
    pytest.skip(em_fast.status()[1], allow_module_level=True)


def test_fast_engine_matches_standard():
    ref = _run(std_engine.run_simulation_em_track_then_bvh)
    engine_used.reset()
    obj, spc = _run(em_fast.run_simulation_em_fast)
    assert engine_used.label("x") == "em-fast"
    _assert_close(ref[0], obj, E0, N)
    _assert_close(ref[1], spc, E0, N)
    assert spc[2] > 0 and spc[1] > 0            # reactions happened, ions and neutrals land


def test_fast_engine_with_dkd_and_fine_region_matches_standard_dkd():
    kw = dict(em_pusher="dkd", em_step_length_m=0.1, em_fine_region_min_m=[0.8, -1, -1],
              em_fine_region_max_m=[2.2, 1, 1], em_fine_step_length_m=0.02)
    ref = _run(std_engine.run_simulation_em_track_then_bvh, **kw)
    fast = _run(em_fast.run_simulation_em_fast, **kw)
    _assert_close(ref[0], fast[0], E0, N)
    _assert_close(ref[1], fast[1], E0, N)


def test_max_distance_zero_behaves_like_standard():
    ref, _ = _run(std_engine.run_simulation_em_track_then_bvh, em_max_distance_m=0.0)
    fast, _ = _run(em_fast.run_simulation_em_fast, em_max_distance_m=0.0)
    np.testing.assert_array_equal(fast, ref)


def test_unsupported_case_falls_back_to_standard_engine_with_warning(capsys):
    scene, off, cnt = _scene()
    small = _sources(n=2_000)
    common = dict(em_step_length_m=0.05, em_max_steps=500, external_field_cfg=FIELD,
                  save_impact_flags=[True, False, False], max_impact_records=[10, None, None])
    np.random.seed(5)
    a, _, _ = em_fast.run_simulation_em_fast(scene, off, cnt, small, lambda e: np.ones_like(e),
                                             20_000, 1, **common)
    np.random.seed(5)
    b, _, _ = std_engine.run_simulation_em_track_then_bvh(scene, off, cnt, small,
                                                          lambda e: np.ones_like(e), 20_000, 1, **common)
    assert "WARNING" in capsys.readouterr().out
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_fast_engine_thread_safe_and_reproducible(monkeypatch):
    """Same seed gives the same result on 1 thread and on 4 threads across concurrent chunks."""
    from test_em_engines import REACTIONS
    monkeypatch.setattr(em_fast, "CHUNK", 1024)
    scene, off, cnt = _scene()
    small = _sources(n=8_000)
    common = dict(em_step_length_m=0.02, em_max_steps=2000, external_field_cfg=FIELD,
                  reaction_model_cfg=REACTIONS, bounding_box_min_corner_m=[-0.5, -1.0, -1.0],
                  bounding_box_max_corner_m=[5.0, 1.0, 1.0])

    def run_threads(n_threads):
        np.random.seed(17)
        power, _, species = em_fast.run_simulation_em_fast(
            scene, off, cnt, small, lambda e: np.ones_like(e), 20_000, n_threads, **common)
        obj = np.array([p.sum(dtype=np.float64) for p in power])
        spc = np.array([float(sum(a.sum(dtype=np.float64) for a in species.get(q, [])))
                        for q in (-1, 0, 1)])
        return obj, spc

    one_obj, one_spc = run_threads(1)
    four_obj, four_spc = run_threads(4)
    np.testing.assert_allclose(one_obj, four_obj, rtol=1e-12)
    np.testing.assert_allclose(one_spc, four_spc, rtol=1e-12)
