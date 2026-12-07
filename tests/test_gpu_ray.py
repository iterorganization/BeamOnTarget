# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""CPU vs GPU ray engine on generated meshes.

The GPU kernels run on Warp's CPU device here (BEAMONTARGET_WARP_DEVICE=cpu),
so the tests need warp-lang but no GPU. They are skipped without warp-lang.
"""
import os

import numpy as np
import pytest
import trimesh

os.environ.setdefault("BEAMONTARGET_WARP_DEVICE", "cpu")
pytest.importorskip("warp")

from beamontarget.engine import engine as cpu_engine          # noqa: E402
from beamontarget.engine import engine_gpu, engine_used         # noqa: E402
from beamontarget.particles.particles import GaussianTwissBeam  # noqa: E402

N = 200_000


def _scene(*meshes):
    face_counts = [len(m.faces) for m in meshes]
    face_offsets = np.concatenate([[0], np.cumsum(face_counts)[:-1]]).astype(np.int64)
    return trimesh.util.concatenate(meshes), face_offsets, face_counts


def _beam(center, direction, n=N, emit=2.0, beta=10.0, energy=(1.0e6, 1.0e6), index=0):
    return GaussianTwissBeam(n, center, direction, 0.0, beta, emit, 0.0, beta, emit,
                             energy_range=energy, total_current=1.0, charge_state=0,
                             mass=1.67e-27, source_index=index)


def _run(engine_fn, scene, offsets, counts, sources, **kw):
    np.random.seed(1234)
    power, _ = engine_fn(scene, offsets, counts, sources, lambda e: np.ones_like(e),
                         100_000, 1, **kw)
    return np.array([p.sum(dtype=np.float64) for p in power])


def _assert_close(cpu, gpu, n_particles, power_per_particle):
    # Binomial noise of the hit count on each object, for both runs.
    hits = cpu / power_per_particle
    p = np.clip(hits / n_particles, 1e-12, 1.0)
    sigma = np.sqrt(2.0 * n_particles * p * (1.0 - p)) * power_per_particle
    assert np.all(np.abs(gpu - cpu) <= 5.0 * sigma + 1e-9 * np.abs(cpu)), (cpu, gpu, sigma)


@pytest.fixture(scope="module")
def gpu_ok():
    ok, desc = engine_gpu.gpu_status()
    if not ok:
        pytest.skip(desc)
    return desc


def test_distant_source_small_target(gpu_ok):
    """A 0.5 m target 25 m from the source: rays must not be cut short (Embree has no
    length limit; a limit derived from the scene's size alone would miss it)."""
    target = trimesh.creation.box(extents=(0.1, 0.5, 0.5))
    target.apply_translation((25.0, 0.0, 0.0))
    scene, off, cnt = _scene(target)
    src = [_beam((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), emit=20.0)]
    cpu = _run(cpu_engine.run_simulation_single_hit, scene, off, cnt, src)
    gpu = _run(engine_gpu.run_simulation_single_hit_gpu, scene, off, cnt, src)
    assert engine_used.label("cpu") == "ray-gpu"
    assert gpu[0] > 0.0
    _assert_close(cpu, gpu, N, 1.0e6 / N)


def test_source_on_a_surface(gpu_ok):
    """Particles start on the face of a plate and fly away from it, towards a second plate."""
    plate = trimesh.creation.box(extents=(0.1, 1.0, 1.0))         # faces at x = +-0.05
    back = trimesh.creation.box(extents=(0.1, 0.6, 0.6))
    back.apply_translation((3.0, 0.0, 0.0))
    scene, off, cnt = _scene(plate, back)
    src = [_beam((0.05, 0.0, 0.0), (1.0, 0.0, 0.0), emit=20.0)]
    cpu = _run(cpu_engine.run_simulation_single_hit, scene, off, cnt, src)
    gpu = _run(engine_gpu.run_simulation_single_hit_gpu, scene, off, cnt, src)
    _assert_close(cpu, gpu, N, 1.0e6 / N)


def test_two_objects_and_energy_spread(gpu_ok):
    """Two objects, two sources, an energy spread (including a reversed range)."""
    a = trimesh.creation.icosphere(subdivisions=3, radius=0.3)
    a.apply_translation((2.0, 0.2, 0.0))
    b = trimesh.creation.box(extents=(0.1, 2.0, 2.0))
    b.apply_translation((4.0, 0.0, 0.0))
    scene, off, cnt = _scene(a, b)
    src = [_beam((0.0, 0.0, 0.0), (1.0, 0.05, 0.0), energy=(0.8e6, 1.2e6), index=0),
           _beam((0.0, -0.5, 0.0), (1.0, 0.0, 0.0), energy=(1.2e6, 0.8e6), index=1)]
    cpu = _run(cpu_engine.run_simulation_single_hit, scene, off, cnt, src)
    gpu = _run(engine_gpu.run_simulation_single_hit_gpu, scene, off, cnt, src)
    assert np.all(gpu > 0)
    _assert_close(cpu, gpu, 2 * N, 1.2e6 / N)


def test_random_streams_do_not_depend_on_launch_size(gpu_ok, monkeypatch):
    """Each particle's random numbers depend on its global index only, so splitting the
    run into many launches gives the same particles; and np.random.seed repeats a run."""
    target = trimesh.creation.box(extents=(0.1, 0.5, 0.5))
    target.apply_translation((5.0, 0.0, 0.0))
    scene, off, cnt = _scene(target)
    src = [_beam((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), emit=50.0)]
    one = _run(engine_gpu.run_simulation_single_hit_gpu, scene, off, cnt, src)
    monkeypatch.setattr(engine_gpu, "_LAUNCH_CHUNK", 4096)
    many = _run(engine_gpu.run_simulation_single_hit_gpu, scene, off, cnt, src)
    np.testing.assert_allclose(one, many, rtol=1e-12)


def test_falls_back_to_cpu_engine_with_warning(gpu_ok, capsys):
    """Impact records are not done on the GPU: the CPU engine runs, with a WARNING."""
    target = trimesh.creation.box(extents=(0.1, 1.0, 1.0))
    target.apply_translation((2.0, 0.0, 0.0))
    scene, off, cnt = _scene(target)
    src = [_beam((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), n=10_000)]
    engine_used.reset()
    np.random.seed(7)
    gpu, _ = engine_gpu.run_simulation_single_hit_gpu(
        scene, off, cnt, src, lambda e: np.ones_like(e), 100_000, 1,
        save_impact_flags=[True], max_impact_records=[100])
    np.random.seed(7)
    cpu, _ = cpu_engine.run_simulation_single_hit(
        scene, off, cnt, src, lambda e: np.ones_like(e), 100_000, 1,
        save_impact_flags=[True], max_impact_records=[100])
    assert "WARNING" in capsys.readouterr().out
    assert engine_used.label("ray-cpu") == "ray-cpu"
    np.testing.assert_array_equal(gpu[0], cpu[0])      # same engine, same seed: identical


def test_trajectory_sample_plan_matches_cpu_quota():
    srcs = [_beam((0, 0, 0), (1, 0, 0), n=5, index=0), _beam((0, 0, 0), (1, 0, 0), n=5, index=0),
            _beam((0, 0, 0), (1, 0, 0), n=100, index=1)]
    # 20 trajectories, 2 origins -> 10 per origin, first particles in source order.
    assert engine_gpu.trajectory_sample_plan(srcs, 20) == [(0, 5), (1, 5), (2, 10)]
