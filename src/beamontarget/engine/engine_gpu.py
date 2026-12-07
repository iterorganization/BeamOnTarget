# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""
Optional GPU engine for TRACKING_MODE "ray", using NVIDIA Warp (pip install warp-lang).

Enable with "GPU_RAY_TRACING": true (GUI: "Use GPU (ray tracing)"). It is off by
default and sits beside the CPU engine (engine.run_simulation_single_hit), which
it never changes. Whenever the GPU engine cannot run, that CPU engine runs
instead and the log says why with a WARNING line:

* Warp missing, no CUDA device, or Warp fails to start;
* a case the GPU engine does not cover: sources other than GaussianTwissBeam
  (.bl files give GaussianTwissBeam), or impact records requested;
* any error while the GPU runs (kernel compilation, GPU memory, a driver reset).

How it works: one kernel thread per particle samples the particle from its
beamlet's Twiss parameters, traces it against the mesh BVH and adds its power
to the hit triangle's total with an atomic add (float64 accumulators). Nothing
per particle is stored or copied back; PARTICLE_BATCH_SIZE does not matter.
Launches hold at most 4.2 M particles, far below the Windows driver timeout.

The sampling follows particles.GaussianTwissBeam.generate (Gaussian u1/u2 per
plane, uniform energy over the source's energy_range, constant current per
macro-particle, power = E * I / max(|q|, 1)), so results agree with the CPU
engine within Monte Carlo noise; they are not bit-identical to it.

Random numbers come from a counter-based generator: each draw is a 64-bit hash
of (run seed, global particle index, draw number). Every particle of a run has
its own stream, whatever the launch it falls in, and np.random.seed(...)
before a run makes GPU runs repeatable (the run seed is drawn from numpy's
global generator; float64 atomic sums may differ in the last bits).

Rays have no length limit, as in Embree. Geometry is single precision on the
GPU, as it already is inside Embree.

Trajectory export (TRAJECTORY_EXPORT_ENABLED) is kept: the kernel stores no
per-particle data, so the trajectories come from a small separate sample,
selected as the CPU engine selects them (the first particles of each beam
origin, in source order) and traced against the same GPU mesh. Their power is
not added to the results.
"""
import math
import os
import time

import numpy as np
from tqdm import tqdm

from beamontarget.engine import engine as cpu_engine
from beamontarget.engine import engine_used
from beamontarget.particles.particles import GaussianTwissBeam

_LAUNCH_CHUNK = 1 << 22          # particles per kernel launch (4.2 M)
_QUERY_CHUNK = 1 << 22           # rays per query in GpuIntersector
_FRACTION_TABLE_SIZE = 4097
_NO_LIMIT = 1.0e30               # ray length: no limit, as in Embree

_wp = None
_kernels = None


# ---------------------------------------------------------------------------
# Warp setup
# ---------------------------------------------------------------------------

def _device_name():
    """CUDA unless BEAMONTARGET_WARP_DEVICE overrides it ("cpu" runs the same
    kernels on the CPU, used by the tests)."""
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


def run_seed():
    """64-bit seed for one run, from numpy's global generator (np.random.seed works)."""
    hi, lo = np.random.randint(0, 2**31, size=2)
    return (int(hi) << 32) | int(lo)


def define_rng(wp):
    """Counter-based random numbers (splitmix64 hashing), shared with the EM GPU engine."""

    @wp.func
    def rng_mix(z: wp.uint64):
        z = (z ^ (z >> wp.uint64(30))) * wp.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> wp.uint64(27))) * wp.uint64(0x94D049BB133111EB)
        return z ^ (z >> wp.uint64(31))

    @wp.func
    def rng_key(seed: wp.uint64, particle: wp.int64):
        """Stream key of one particle: distinct for every (seed, particle)."""
        return rng_mix(seed ^ rng_mix(wp.uint64(particle) + wp.uint64(0x632BE59BD9B4E019)))

    @wp.func
    def rng_uniform(key: wp.uint64, draw: int):
        """Uniform in (0, 1), 53 random bits; draw = 0, 1, 2, ... within one particle."""
        z = rng_mix(key + wp.uint64(draw + 1) * wp.uint64(0x9E3779B97F4A7C15))
        return (wp.float64(z >> wp.uint64(11)) + wp.float64(0.5)) * wp.float64(1.1102230246251565e-16)

    @wp.func
    def rng_normal(key: wp.uint64, draw: int):
        """Standard normal (Box-Muller); uses draws `draw` and `draw + 1`."""
        u1 = rng_uniform(key, draw)
        u2 = rng_uniform(key, draw + 1)
        return wp.sqrt(wp.float64(-2.0) * wp.log(u1)) * wp.cos(wp.float64(6.283185307179586) * u2)

    return rng_key, rng_uniform, rng_normal


def _build_kernels():
    global _kernels
    if _kernels is not None:
        return _kernels
    wp = _wp
    rng_key, rng_uniform, rng_normal = define_rng(wp)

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
    def _fraction(energy: wp.float64, mode: int, f_const: wp.float64,
                  table: wp.array(dtype=wp.float64), e0: wp.float64, de: wp.float64):
        if mode == 0:
            return f_const
        n = table.shape[0]
        x = wp.clamp((energy - e0) / de, wp.float64(0.0), wp.float64(n - 1))
        i = wp.min(int(x), n - 2)
        w = x - wp.float64(i)
        return table[i] * (wp.float64(1.0) - w) + table[i + 1] * w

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
            e_lo: wp.array(dtype=wp.float64),
            e_span: wp.array(dtype=wp.float64),     # energy_range[1] - energy_range[0] (may be < 0)
            power_per_ev: wp.array(dtype=wp.float64),   # I_particle / max(|q|, 1)
            start: wp.int64,
            count: int,
            seed: wp.uint64,
            frac_mode: int,
            frac_const: wp.float64,
            frac_table: wp.array(dtype=wp.float64),
            frac_e0: wp.float64,
            frac_de: wp.float64,
            max_t: float,
            acc: wp.array(dtype=wp.float64),
            hits: wp.array(dtype=wp.int64)):
        tid = wp.tid()
        if tid >= count:
            return
        gidx = start + wp.int64(tid)
        s = _source_of(offsets, n_sources, gidx)
        key = rng_key(seed, gidx)
        u1x = float(rng_normal(key, 0))
        u2x = float(rng_normal(key, 2))
        u1y = float(rng_normal(key, 4))
        u2y = float(rng_normal(key, 6))
        ps = pos_scale[s]
        an = ang_scale[s]
        al = alpha[s]
        x_pos = ps[0] * u1x
        x_prime = an[0] * (-al[0] * u1x + u2x)
        y_pos = ps[1] * u1y
        y_prime = an[1] * (-al[1] * u1y + u2y)
        origin = center[s] + x_pos * uvec[s] + y_pos * vvec[s]
        direction = wp.normalize(mdir[s] + x_prime * uvec[s] + y_prime * vvec[s])
        # Uniform over the range in either order, as numpy's uniform(lo, hi) does.
        energy = e_lo[s] + e_span[s] * rng_uniform(key, 8)
        q = wp.mesh_query_ray(mesh, origin, direction, max_t)
        if q.result:
            frac = _fraction(energy, frac_mode, frac_const, frac_table, frac_e0, frac_de)
            wp.atomic_add(acc, q.face, energy * power_per_ev[s] * frac)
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
        self.max_t = _NO_LIMIT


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
        for start in range(0, n, _QUERY_CHUNK):
            end = min(start + _QUERY_CHUNK, n)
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
    """Constant fraction, or a float64 table over every energy the sources can produce.

    In ray mode a particle keeps its sampled energy, so the table spans
    [min, max] of all energy_range ends; linear interpolation between 4097 points.
    """
    lo = min(min(float(s.energy_range[0]), float(s.energy_range[1])) for s in sources)
    hi = max(max(float(s.energy_range[0]), float(s.energy_range[1])) for s in sources)
    if hi <= lo:
        hi = lo + 1.0
    grid = np.linspace(lo, hi, _FRACTION_TABLE_SIZE)
    vals = np.broadcast_to(np.asarray(deposition_model(grid), dtype=np.float64), grid.shape)
    if np.all(vals == vals[0]):
        return 0, float(vals[0]), np.zeros(2, dtype=np.float64), lo, 1.0
    return 1, 0.0, np.ascontiguousarray(vals, dtype=np.float64), lo, float(grid[1] - grid[0])


def _split_per_object(acc, face_offsets, face_counts):
    return [acc[int(o):int(o) + int(c)].astype(np.float32) for o, c in zip(face_offsets, face_counts)]


def _warn(msg):
    print(f"  - WARNING: {msg} Running the CPU engine instead.")


# ---------------------------------------------------------------------------
# Entry point (same signature and return value as engine.run_simulation_single_hit)
# ---------------------------------------------------------------------------

def run_simulation_single_hit_gpu(scene_mesh, face_offsets, face_counts, particle_sources_list,
                                  deposition_model, particle_batch_size, num_cpu_cores,
                                  save_impact_flags=None, max_impact_records=None,
                                  trajectory_export_enabled=False,
                                  trajectory_export_max_particles=200,
                                  trajectory_export_dir=None):
    def cpu(reason):
        _warn(reason)
        return cpu_engine.run_simulation_single_hit(
            scene_mesh, face_offsets, face_counts, particle_sources_list, deposition_model,
            particle_batch_size, num_cpu_cores, save_impact_flags, max_impact_records,
            trajectory_export_enabled, trajectory_export_max_particles, trajectory_export_dir)

    num_objects = len(face_counts)
    if num_objects == 0:
        return cpu("GPU ray tracing: the scene has no geometry.")
    ok, desc = gpu_status()
    if not ok:
        return cpu(f"GPU ray tracing unavailable: {desc}.")
    if not particle_sources_list:
        return cpu("GPU ray tracing: no particle sources.")
    if any(type(s) is not GaussianTwissBeam for s in particle_sources_list):
        return cpu("GPU ray tracing covers GaussianTwissBeam sources (.bl files) only.")
    if save_impact_flags is not None and any(save_impact_flags):
        return cpu("GPU ray tracing does not record impacts (save_impact_data is on for an object).")

    print("\nInitializing GPU ray tracing engine...")
    print(f"  - Device: {desc}")
    try:
        t0 = time.perf_counter()
        scene = GpuScene(scene_mesh)
        _wp.synchronize()
        print(f"  - Mesh BVH built on the GPU: {scene.num_faces:,} triangles in "
              f"{time.perf_counter() - t0:.1f} s")
        final_power = _run_full_gpu(scene, face_offsets, face_counts, particle_sources_list,
                                    deposition_model)
        if trajectory_export_enabled:
            _export_trajectories(scene, scene_mesh, face_offsets, face_counts, particle_sources_list,
                                 deposition_model, trajectory_export_max_particles,
                                 trajectory_export_dir)
    except Exception as exc:   # compile error, out of GPU memory, driver reset (TDR), ...
        return cpu(f"the GPU run failed ({exc.__class__.__name__}: {exc}).")

    total = sum(float(a.sum(dtype=np.float64)) for a in final_power)
    print(f"Total power deposited: {total:.2f} W")
    engine_used.record("ray-gpu")
    return final_power, cpu_engine._empty_impact_data(num_objects)


def _run_full_gpu(scene, face_offsets, face_counts, sources, deposition_model):
    wp = _wp
    kern = _build_kernels()["trace_twiss_sources"]
    dev = scene.device
    prm = _twiss_parameters(sources)
    frac_mode, frac_const, frac_table, frac_e0, frac_de = _fraction_model(deposition_model, sources)
    total = int(prm["offsets"][-1])
    n_launch = math.ceil(total / _LAUNCH_CHUNK) if total else 0
    seed = run_seed()
    print(f"  - {total:,} particles from {len(sources):,} sources, "
          f"{n_launch} launch(es) of up to {_LAUNCH_CHUNK:,}")

    def arr(x, dtype):
        return wp.array(np.ascontiguousarray(x, dtype=np.float32), dtype=dtype, device=dev)

    def arr64(x):
        return wp.array(np.ascontiguousarray(x, dtype=np.float64), dtype=wp.float64, device=dev)

    d_offsets = wp.array(prm["offsets"], dtype=wp.int64, device=dev)
    d_center = arr(prm["center"], wp.vec3); d_u = arr(prm["uvec"], wp.vec3)
    d_v = arr(prm["vvec"], wp.vec3); d_dir = arr(prm["mdir"], wp.vec3)
    d_pos = arr(prm["pos_scale"], wp.vec2); d_ang = arr(prm["ang_scale"], wp.vec2)
    d_alpha = arr(prm["alpha"], wp.vec2)
    d_elo = arr64(prm["erange"][:, 0]); d_espan = arr64(prm["erange"][:, 1] - prm["erange"][:, 0])
    d_ppe = arr64(prm["power_per_ev"])
    d_table = arr64(frac_table)
    acc = wp.zeros(scene.num_faces, dtype=wp.float64, device=dev)
    hits = wp.zeros(1, dtype=wp.int64, device=dev)

    t0 = time.perf_counter()
    with tqdm(total=n_launch, desc="GPU particle launches") as pbar:
        for k in range(n_launch):
            start = k * _LAUNCH_CHUNK
            count = min(_LAUNCH_CHUNK, total - start)
            wp.launch(kern, dim=count, device=dev, inputs=[
                scene.mesh.id, d_offsets, len(sources), d_center, d_u, d_v, d_dir,
                d_pos, d_ang, d_alpha, d_elo, d_espan, d_ppe, wp.int64(start), count,
                wp.uint64(seed), frac_mode, wp.float64(frac_const), d_table,
                wp.float64(frac_e0), wp.float64(frac_de), scene.max_t, acc, hits])
            wp.synchronize_device(dev)
            pbar.update(1)
    elapsed = time.perf_counter() - t0
    n_hits = int(hits.numpy()[0])
    rate = total / elapsed / 1e6 if elapsed > 0 else float("inf")
    print(f"  - Traced {total:,} particles in {elapsed:.1f} s ({rate:,.1f} M particles/s); "
          f"{n_hits:,} hit the geometry ({100.0 * n_hits / max(total, 1):.1f} %)")
    return _split_per_object(acc.numpy(), face_offsets, face_counts)


def trajectory_sample_plan(sources, max_particles):
    """(source position, count) pairs selecting the same particles as the CPU engine.

    The CPU engine records, for each beam origin (source_index), the first
    particles of that origin in source order, up to an equal quota per origin
    (io.trajectory_export.OriginQuotaTracker). Generating exactly those
    counts per source reproduces that selection.
    """
    origins = sorted({int(s.source_index) for s in sources})
    if not origins or not max_particles:
        return []
    quota = max(1, int(max_particles) // len(origins))
    left = {o: quota for o in origins}
    plan = []
    for pos, s in enumerate(sources):
        need = left[int(s.source_index)]
        take = min(need, int(s.num_particles))
        if take > 0:
            plan.append((pos, take))
            left[int(s.source_index)] = need - take
    return plan


def _export_trajectories(scene, scene_mesh, face_offsets, face_counts, sources, deposition_model,
                         max_particles, export_dir):
    """Trajectories for the GPU path: the CPU engine's selection, traced on the GPU mesh."""
    t0 = time.perf_counter()
    tracker, recorder = cpu_engine._setup_trajectory_export(sources, True, max_particles)
    if tracker is None or recorder is None:
        return
    plan = trajectory_sample_plan(sources, max_particles)
    parts = [cpu_engine._generate_source_particle_data(sources[pos], n) for pos, n in plan]
    parts = [p for p in parts if len(p["origins"])]
    if not parts:
        return
    batch = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    cpu_engine._process_particle_batch_ray(
        batch, GpuIntersector(scene), face_offsets, face_counts, deposition_model,
        trajectory_tracker=tracker, trajectory_recorder=recorder, trajectory_id_offset=0,
        scene_bounds=cpu_engine._scene_bounds(scene_mesh))
    cpu_engine._save_trajectory_export(recorder, export_dir)
    print(f"  - Trajectory export: {recorder.n_particles_recorded} trajectories, selected as in the "
          f"CPU engine ({time.perf_counter() - t0:.1f} s; not added to the deposited power)")
