# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""
GPU ray tracing for TRACKING_MODE "ray", using NVIDIA Warp (pip install warp-lang).

Enable with "GPU_RAY_TRACING": true in the configuration. If Warp or a CUDA
GPU is missing, the CPU engine runs instead.

Two paths, chosen automatically:

* Full-GPU path -- every source is a GaussianTwissBeam (what .bl files
  produce), and no impact records or trajectories are requested. One kernel
  thread per particle samples the particle from its beamlet's Twiss
  parameters, traces it against the mesh BVH and adds its power to the hit
  triangle's total with an atomic add (float64 accumulators). Nothing per
  particle is stored or copied back; PARTICLE_BATCH_SIZE does not matter.

  Trajectory export stays on this path: the ~200 trajectories come from a
  small separate sample of particles traced on the GPU afterwards (for viewing
  only; their power is not added).

* Hybrid path -- anything else (other source types, impact records). Particles are generated on the CPU exactly as in the
  CPU engine, only the first-hit query runs on the GPU, and the CPU engine's
  own per-batch code does the rest, so every output is produced as before.

The sampling follows particles.GaussianTwissBeam.generate line for line
(Gaussian u1/u2 per plane, uniform energy in the source's range, constant
current per macro-particle, power = E * I / max(|q|, 1)), so results agree
with the CPU engine within Monte Carlo noise. Random streams differ, so runs
are not bit-identical to CPU runs (CPU runs are not reproducible either: the
generators use the unseeded global numpy RNG).

Geometry is single precision on the GPU, as it already is inside Embree.
"""
import math
import os
import time

import numpy as np
from tqdm import tqdm

from beamontarget.engine import engine as cpu_engine
from beamontarget.particles.particles import GaussianTwissBeam

_LAUNCH_CHUNK = 1 << 22          # particles per kernel launch (4.2 M); short launches stay
                                 # far below the ~2 s Windows display-driver timeout (TDR)
_HYBRID_SUB_CHUNK = 1 << 22      # rays per GPU query in the hybrid path
_FRACTION_TABLE_SIZE = 4097

_wp = None
_kernels = None


# ---------------------------------------------------------------------------
# Warp setup
# ---------------------------------------------------------------------------

def _device_name():
    """CUDA unless BEAMONTARGET_WARP_DEVICE overrides it (e.g. "cpu" for testing)."""
    return os.environ.get("BEAMONTARGET_WARP_DEVICE", "cuda:0")


def gpu_status():
    """Return (usable, description). Never raises."""
    global _wp
    try:
        import warp as wp
    except Exception as exc:  # not installed
        return False, f"NVIDIA Warp is not installed ({exc.__class__.__name__}); run 'pip install warp-lang'"
    try:
        wp.config.quiet = True
        wp.init()
        name = _device_name()
        if name.startswith("cuda") and not wp.is_cuda_available():
            return False, "no CUDA GPU/driver found by Warp"
        dev = wp.get_device(name)
        _wp = wp
        return True, f"{dev.name} ({name}), Warp {wp.__version__}"
    except Exception as exc:
        return False, f"Warp could not start: {exc}"


def _build_kernels():
    global _kernels
    if _kernels is not None:
        return _kernels
    wp = _wp

    @wp.func
    def _source_of(offsets: wp.array(dtype=wp.int64), n_sources: int, gidx: wp.int64):
        # Largest s with offsets[s] <= gidx (offsets has n_sources + 1 entries).
        lo = int(0)
        hi = n_sources - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if offsets[mid] <= gidx:
                lo = mid
            else:
                hi = mid - 1
        return lo

    @wp.func
    def _fraction(energy: float, mode: int, f_const: float,
                  table: wp.array(dtype=wp.float32), e0: float, de: float):
        if mode == 0:
            return f_const
        x = (energy - e0) / de
        n = table.shape[0]
        x = wp.clamp(x, 0.0, float(n - 1))
        i = wp.min(int(x), n - 2)
        w = x - float(i)
        return table[i] * (1.0 - w) + table[i + 1] * w

    @wp.kernel
    def trace_twiss_sources(
            mesh: wp.uint64,
            offsets: wp.array(dtype=wp.int64),
            n_sources: int,
            center: wp.array(dtype=wp.vec3),
            uvec: wp.array(dtype=wp.vec3),
            vvec: wp.array(dtype=wp.vec3),
            mdir: wp.array(dtype=wp.vec3),
            pos_scale: wp.array(dtype=wp.vec2),     # sqrt(beta*emit) for x, y
            ang_scale: wp.array(dtype=wp.vec2),     # sqrt(emit/beta) for x, y
            alpha: wp.array(dtype=wp.vec2),
            erange: wp.array(dtype=wp.vec2),
            power_per_ev: wp.array(dtype=wp.float32),   # I_particle / max(|q|, 1)
            start: wp.int64,
            count: int,
            seed: int,
            frac_mode: int,
            frac_const: float,
            frac_table: wp.array(dtype=wp.float32),
            frac_e0: float,
            frac_de: float,
            max_t: float,
            acc: wp.array(dtype=wp.float64),
            hits: wp.array(dtype=wp.int64)):
        tid = wp.tid()
        if tid >= count:
            return
        gidx = start + wp.int64(tid)
        s = _source_of(offsets, n_sources, gidx)
        rng = wp.rand_init(seed, tid)
        u1x = wp.randn(rng)
        u2x = wp.randn(rng)
        u1y = wp.randn(rng)
        u2y = wp.randn(rng)
        ps = pos_scale[s]
        an = ang_scale[s]
        al = alpha[s]
        x_pos = ps[0] * u1x
        x_prime = an[0] * (-al[0] * u1x + u2x)
        y_pos = ps[1] * u1y
        y_prime = an[1] * (-al[1] * u1y + u2y)
        origin = center[s] + x_pos * uvec[s] + y_pos * vvec[s]
        direction = wp.normalize(mdir[s] + x_prime * uvec[s] + y_prime * vvec[s])
        er = erange[s]
        energy = wp.randf(rng, er[0], er[1])
        if er[1] <= er[0]:
            energy = er[0]
        q = wp.mesh_query_ray(mesh, origin, direction, max_t)
        if q.result:
            frac = _fraction(energy, frac_mode, frac_const, frac_table, frac_e0, frac_de)
            p = wp.float64(energy) * wp.float64(power_per_ev[s]) * wp.float64(frac)
            wp.atomic_add(acc, q.face, p)
            wp.atomic_add(hits, 0, wp.int64(1))

    @wp.kernel
    def first_hit(mesh: wp.uint64,
                  origins: wp.array(dtype=wp.vec3),
                  dirs: wp.array(dtype=wp.vec3),
                  max_t: float,
                  face: wp.array(dtype=wp.int32),
                  dist: wp.array(dtype=wp.float32)):
        i = wp.tid()
        q = wp.mesh_query_ray(mesh, origins[i], dirs[i], max_t)
        if q.result:
            face[i] = q.face
            dist[i] = q.t
        else:
            face[i] = -1

    _kernels = {"trace_twiss_sources": trace_twiss_sources, "first_hit": first_hit}
    return _kernels


class GpuScene:
    """The concatenated scene mesh as a Warp mesh (BVH built on the device)."""

    def __init__(self, scene_mesh):
        wp = _wp
        self.device = _device_name()
        verts = np.ascontiguousarray(scene_mesh.vertices, dtype=np.float32)
        faces = np.ascontiguousarray(scene_mesh.faces, dtype=np.int32).reshape(-1)
        self.points = wp.array(verts, dtype=wp.vec3, device=self.device)
        self.indices = wp.array(faces, dtype=wp.int32, device=self.device)
        self.mesh = wp.Mesh(points=self.points, indices=self.indices)
        self.num_faces = int(len(scene_mesh.faces))
        extent = np.ptp(verts, axis=0) if len(verts) else np.ones(3)
        # Longest possible useful ray: from anywhere near the scene to anywhere in it.
        self.max_t = float(10.0 * max(1.0, float(np.linalg.norm(extent))))


class GpuIntersector:
    """Drop-in for trimesh's RayMeshIntersector.intersects_location(multiple_hits=False)."""

    def __init__(self, gpu_scene):
        self.scene = gpu_scene
        self.mesh = None  # attribute exists on the trimesh intersector; unused here

    def intersects_location(self, ray_origins, ray_directions, multiple_hits=False):
        wp = _wp
        kern = _build_kernels()["first_hit"]
        origins = np.asarray(ray_origins, dtype=np.float64)
        dirs = np.asarray(ray_directions, dtype=np.float64)
        norms = np.linalg.norm(dirs, axis=1)
        norms[norms == 0] = 1.0
        dirs = dirs / norms[:, None]
        n = len(origins)
        faces = np.empty(n, dtype=np.int32)
        dists = np.empty(n, dtype=np.float32)
        dev = self.scene.device
        for start in range(0, n, _HYBRID_SUB_CHUNK):
            end = min(start + _HYBRID_SUB_CHUNK, n)
            o = wp.array(origins[start:end].astype(np.float32), dtype=wp.vec3, device=dev)
            d = wp.array(dirs[start:end].astype(np.float32), dtype=wp.vec3, device=dev)
            f = wp.empty(end - start, dtype=wp.int32, device=dev)
            t = wp.empty(end - start, dtype=wp.float32, device=dev)
            wp.launch(kern, dim=end - start,
                      inputs=[self.scene.mesh.id, o, d, self.scene.max_t, f, t], device=dev)
            faces[start:end] = f.numpy()
            dists[start:end] = t.numpy()
        index_ray = np.flatnonzero(faces >= 0)
        index_tri = faces[index_ray].astype(np.int64)
        locations = origins[index_ray] + dists[index_ray, None].astype(np.float64) * dirs[index_ray]
        return locations, index_ray, index_tri


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _twiss_parameters(sources):
    """Per-source arrays for the kernel, computed with the same formulas as the CPU."""
    n = len(sources)
    center = np.zeros((n, 3)); uvec = np.zeros((n, 3)); vvec = np.zeros((n, 3)); mdir = np.zeros((n, 3))
    pos_scale = np.zeros((n, 2)); ang_scale = np.zeros((n, 2)); alpha = np.zeros((n, 2))
    erange = np.zeros((n, 2)); power_per_ev = np.zeros(n)
    counts = np.zeros(n, dtype=np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i, src in enumerate(sources):
            d = np.asarray(src.main_direction, dtype=np.float64)
            u = np.array([0.0, 1.0, 0.0]) if not np.allclose(d, [0, 1, 0]) else np.array([1.0, 0.0, 0.0])
            v = np.cross(d, u); v /= np.linalg.norm(v)
            u = np.cross(v, d)
            center[i], uvec[i], vvec[i], mdir[i] = src.center, u, v, d
            pos_scale[i] = (np.sqrt(src.beta_x * src.emit_x), np.sqrt(src.beta_y * src.emit_y))
            ang_scale[i] = (np.sqrt(src.emit_x / src.beta_x), np.sqrt(src.emit_y / src.beta_y))
            alpha[i] = (src.alpha_x, src.alpha_y)
            erange[i] = (src.energy_range[0], src.energy_range[1])
            per_particle_current = src.total_current / src.num_particles if src.num_particles > 0 else 0.0
            power_per_ev[i] = per_particle_current / max(abs(int(src.charge_state)), 1)
            counts[i] = src.num_particles
    # A zero divergence gives 0/0 on the CPU too (NaN direction: the ray misses).
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return dict(center=center, uvec=uvec, vvec=vvec, mdir=mdir, pos_scale=pos_scale,
                ang_scale=ang_scale, alpha=alpha, erange=erange,
                power_per_ev=power_per_ev, offsets=offsets)


def _fraction_model(deposition_model, sources):
    """Constant fraction, or a lookup table over the sources' energy span."""
    lo = min(float(s.energy_range[0]) for s in sources)
    hi = max(float(s.energy_range[1]) for s in sources)
    if hi <= lo:
        hi = lo + 1.0
    grid = np.linspace(lo, hi, _FRACTION_TABLE_SIZE)
    vals = np.broadcast_to(np.asarray(deposition_model(grid), dtype=np.float64), grid.shape)
    if np.allclose(vals, vals[0], rtol=0, atol=0):
        return 0, float(vals[0]), np.zeros(2, dtype=np.float32), lo, 1.0
    return 1, 0.0, vals.astype(np.float32), lo, float(grid[1] - grid[0])


def _split_per_object(acc, face_offsets, face_counts):
    return [acc[int(o):int(o) + int(c)].astype(np.float32) for o, c in zip(face_offsets, face_counts)]


# ---------------------------------------------------------------------------
# Entry point (same signature and return value as engine.run_simulation_single_hit)
# ---------------------------------------------------------------------------

def run_simulation_single_hit_gpu(scene_mesh, face_offsets, face_counts, particle_sources_list,
                                  deposition_model, particle_batch_size, num_cpu_cores,
                                  save_impact_flags=None, max_impact_records=None,
                                  trajectory_export_enabled=False,
                                  trajectory_export_max_particles=200,
                                  trajectory_export_dir=None):
    ok, desc = gpu_status()
    num_objects = len(face_counts)
    if not ok or num_objects == 0:
        if not ok:
            print(f"  - GPU ray tracing unavailable: {desc}. Using the CPU engine.")
        return cpu_engine.run_simulation_single_hit(
            scene_mesh, face_offsets, face_counts, particle_sources_list, deposition_model,
            particle_batch_size, num_cpu_cores, save_impact_flags, max_impact_records,
            trajectory_export_enabled, trajectory_export_max_particles, trajectory_export_dir)

    if save_impact_flags is None:
        save_impact_flags = [False] * num_objects
    if max_impact_records is None:
        max_impact_records = [None] * num_objects

    print("\nInitializing GPU ray tracing engine...")
    print(f"  - Device: {desc}")
    t0 = time.perf_counter()
    scene = GpuScene(scene_mesh)
    _wp.synchronize()
    print(f"  - Mesh BVH built on the GPU: {scene.num_faces:,} triangles in {time.perf_counter() - t0:.1f} s")

    full_gpu = (len(particle_sources_list) > 0
                and all(type(s) is GaussianTwissBeam for s in particle_sources_list)
                and not any(save_impact_flags))
    if full_gpu:
        final_power = _run_full_gpu(scene, face_offsets, face_counts, particle_sources_list,
                                    deposition_model)
        impact_data = cpu_engine._empty_impact_data(num_objects)
        if trajectory_export_enabled:
            _export_trajectories(scene, scene_mesh, face_offsets, face_counts, particle_sources_list,
                                 deposition_model, trajectory_export_max_particles,
                                 trajectory_export_dir)
    else:
        reasons = []
        if any(type(s) is not GaussianTwissBeam for s in particle_sources_list):
            reasons.append("non-Twiss sources")
        if any(save_impact_flags):
            reasons.append("impact records")
        print(f"  - Hybrid path ({', '.join(reasons) or 'no sources'}): particles generated on the CPU, "
              "first-hit queries on the GPU.")
        final_power, impact_data = _run_hybrid(
            scene, face_offsets, face_counts, particle_sources_list, deposition_model,
            particle_batch_size, save_impact_flags, max_impact_records,
            trajectory_export_enabled, trajectory_export_max_particles, trajectory_export_dir,
            scene_mesh)

    total = sum(float(a.sum(dtype=np.float64)) for a in final_power)
    print(f"Total power deposited: {total:.2f} W")
    return final_power, impact_data


def _run_full_gpu(scene, face_offsets, face_counts, sources, deposition_model):
    wp = _wp
    kern = _build_kernels()["trace_twiss_sources"]
    dev = scene.device
    prm = _twiss_parameters(sources)
    frac_mode, frac_const, frac_table, frac_e0, frac_de = _fraction_model(deposition_model, sources)
    total = int(prm["offsets"][-1])
    n_launch = math.ceil(total / _LAUNCH_CHUNK) if total else 0
    print(f"  - Full-GPU path: {total:,} particles from {len(sources):,} sources, "
          f"{n_launch} launch(es) of up to {_LAUNCH_CHUNK:,}")

    def arr(x, dtype):
        return wp.array(np.ascontiguousarray(x, dtype=np.float32 if dtype is not wp.int64 else np.int64),
                        dtype=dtype, device=dev)

    d_offsets = wp.array(prm["offsets"], dtype=wp.int64, device=dev)
    d_center = arr(prm["center"], wp.vec3); d_u = arr(prm["uvec"], wp.vec3)
    d_v = arr(prm["vvec"], wp.vec3); d_dir = arr(prm["mdir"], wp.vec3)
    d_pos = arr(prm["pos_scale"], wp.vec2); d_ang = arr(prm["ang_scale"], wp.vec2)
    d_alpha = arr(prm["alpha"], wp.vec2); d_er = arr(prm["erange"], wp.vec2)
    d_ppe = wp.array(prm["power_per_ev"].astype(np.float32), dtype=wp.float32, device=dev)
    d_table = wp.array(frac_table, dtype=wp.float32, device=dev)
    acc = wp.zeros(scene.num_faces, dtype=wp.float64, device=dev)
    hits = wp.zeros(1, dtype=wp.int64, device=dev)

    t0 = time.perf_counter()
    with tqdm(total=n_launch, desc="GPU particle launches") as pbar:
        for k in range(n_launch):
            start = k * _LAUNCH_CHUNK
            count = min(_LAUNCH_CHUNK, total - start)
            seed = int(np.random.randint(0, 2**31 - 1))   # unseeded, like the CPU generators
            wp.launch(kern, dim=count, device=dev, inputs=[
                scene.mesh.id, d_offsets, len(sources), d_center, d_u, d_v, d_dir,
                d_pos, d_ang, d_alpha, d_er, d_ppe, wp.int64(start), count, seed,
                frac_mode, frac_const, d_table, float(frac_e0), float(frac_de),
                scene.max_t, acc, hits])
            wp.synchronize_device(dev)
            pbar.update(1)
    elapsed = time.perf_counter() - t0
    n_hits = int(hits.numpy()[0])
    rate = total / elapsed / 1e6 if elapsed > 0 else float("inf")
    print(f"  - Traced {total:,} particles in {elapsed:.1f} s ({rate:,.1f} M particles/s); "
          f"{n_hits:,} hit the geometry ({100.0 * n_hits / max(total, 1):.1f} %)")
    return _split_per_object(acc.numpy(), face_offsets, face_counts)


def _export_trajectories(scene, scene_mesh, face_offsets, face_counts, sources, deposition_model,
                         max_particles, export_dir):
    """Trajectories for the full-GPU path: a small extra sample, traced separately.

    The GPU kernel keeps no per-particle data, so the trajectories come from a
    few extra particles per beamlet, sampled on the CPU from the same sources
    with the same quota rules as the CPU engine and traced against the same GPU
    mesh. They are for viewing only: their power is not added to the results.
    """
    t0 = time.perf_counter()
    tracker, recorder = cpu_engine._setup_trajectory_export(sources, True, max_particles)
    if tracker is None or recorder is None:
        return
    n_origins = max(1, len({int(s.source_index) for s in sources}))
    per_source = max(1, math.ceil(int(max_particles) / n_origins))
    parts = [cpu_engine._generate_source_particle_data(s, min(per_source, int(s.num_particles)))
             for s in sources if int(s.num_particles) > 0]
    parts = [p for p in parts if len(p["origins"])]
    if not parts:
        return
    batch = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    cpu_engine._process_particle_batch_ray(
        batch, GpuIntersector(scene), face_offsets, face_counts, deposition_model,
        trajectory_tracker=tracker, trajectory_recorder=recorder, trajectory_id_offset=0,
        scene_bounds=cpu_engine._scene_bounds(scene_mesh))
    cpu_engine._save_trajectory_export(recorder, export_dir)
    print(f"  - Trajectory export: {recorder.n_particles_recorded} trajectories from a separate "
          f"sample of {len(batch['origins']):,} particles ({time.perf_counter() - t0:.1f} s; "
          "not added to the deposited power)")


def _run_hybrid(scene, face_offsets, face_counts, sources, deposition_model, particle_batch_size,
                save_impact_flags, max_impact_records, trajectory_export_enabled,
                trajectory_export_max_particles, trajectory_export_dir, scene_mesh):
    num_objects = len(face_counts)
    intersector = GpuIntersector(scene)
    final_power = [np.zeros(c, dtype=np.float32) for c in face_counts]
    impact_data = cpu_engine._empty_impact_data(num_objects)
    tracker, recorder = cpu_engine._setup_trajectory_export(
        sources, trajectory_export_enabled, trajectory_export_max_particles)
    scene_bounds = cpu_engine._scene_bounds(scene_mesh) if recorder is not None else None
    total = sum(int(s.num_particles) for s in sources)
    n_batches = math.ceil(total / particle_batch_size) if total else 0
    batches = cpu_engine._iter_particle_batches(sources, particle_batch_size)
    for batch_idx, batch in enumerate(tqdm(batches, total=n_batches, desc="Processing Particle Batches")):
        sparse, impacts = cpu_engine._process_particle_batch_ray(
            batch, intersector, face_offsets, face_counts, deposition_model,
            save_impact_flags, max_impact_records,
            trajectory_tracker=tracker, trajectory_recorder=recorder,
            trajectory_id_offset=batch_idx * int(particle_batch_size),
            scene_bounds=scene_bounds)
        for obj_idx, (idxs, vals) in enumerate(sparse):
            if idxs is not None:
                np.add.at(final_power[obj_idx], idxs, vals)
        cpu_engine._merge_impact_records(impact_data, impacts, save_impact_flags, max_impact_records)
    cpu_engine._save_trajectory_export(recorder, trajectory_export_dir)
    return final_power, impact_data
