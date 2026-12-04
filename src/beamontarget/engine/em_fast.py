# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""
Faster CPU EM engine (prototype): compiled per-particle push + small chunks.

Same physics as engine.run_simulation_em_track_then_bvh (Boris pusher, +-10 %
step jitter, optional gyro-orbit step cap, bounding box, max distance, min
energy, first hit along the trajectory, power = 1/2 m v^2 * I / max(|q|,1) *
deposition fraction), organised differently:

* A Numba-compiled loop pushes each particle through the field for one BVH
  checkpoint interval at a time. It runs without Python's lock (nogil).
* Particles are processed in chunks of CHUNK particles that stay in cache,
  instead of whole 2.5 M-particle batches; memory is a few MB per thread.
* After each interval Embree finds every particle's first hit in that
  interval (embreex >= 4.4 releases the lock too); hit particles stop.
* Chunks run in a thread pool; each returns its hits as small arrays.

Enable with "EM_FAST_ENGINE": true. Falls back to the standard engine when
Numba is missing or the run uses something this prototype does not cover:
reactions, 3D grid field files, impact records.
"""
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait

import numpy as np
import trimesh
from tqdm import tqdm

from beamontarget.engine import engine as std_engine
from beamontarget.interactions.em_tracker_v2 import SEGMENT_DTYPE
from beamontarget.interactions.field_provider import (
    create_field_provider, CompositeFieldProvider, UniformFieldProvider,
    ZeroFieldProvider, RIDSegmentFieldProvider)

ELEMENTARY_CHARGE_C = 1.602176634e-19
CHUNK = 16384                 # particles per task
DEFAULT_CHECKPOINT_STEPS = 10 # used when BVH checkpoints are disabled

_push = None


# ---------------------------------------------------------------------------
# Field description for the compiled code
# ---------------------------------------------------------------------------
# Component order Bx, By, Bz, Ex, Ey, Ez. Modes: 0 zero, 1 fixed, 2 line(x), 3 rid_ey.

def _field_tables(external_field_cfg):
    """Return (modes, values, scales, line_x, line_y, line_off, rid) or raise NotImplementedError."""
    prov = create_field_provider(external_field_cfg)
    modes = np.zeros(6, np.int64); values = np.zeros(6); scales = np.ones(6)
    rid = np.zeros((6, 3))
    xs, ys, off = [], [], [0]
    keys = ("Bx", "By", "Bz", "Ex", "Ey", "Ez")

    def add_line(xv, yv):
        xs.append(np.asarray(xv, np.float64)); ys.append(np.asarray(yv, np.float64))

    if isinstance(prov, ZeroFieldProvider):
        pass
    elif isinstance(prov, UniformFieldProvider):
        for k in range(3):
            modes[k], values[k] = 1, prov._magnetic[k]
            modes[3 + k], values[3 + k] = 1, prov._electric[k]
    elif isinstance(prov, RIDSegmentFieldProvider):
        for k in range(3):
            modes[k], values[k] = 1, prov._magnetic[k]
        modes[4] = 3
        rid[4] = (prov._v_rid_v, prov._x_min_m, prov._x_max_m)
    elif isinstance(prov, CompositeFieldProvider):
        for i, key in enumerate(keys):
            src = prov._sources[key]
            scales[i] = prov._scales[key]
            if src[0] == "zero":
                pass
            elif src[0] == "fixed":
                modes[i], values[i] = 1, src[1]
            elif src[0] == "line":
                interp = src[1]._interp
                modes[i] = 2
                add_line(interp.x, interp.y)
            elif src[0] == "rid_ey" and key == "Ey":
                modes[i] = 3
                p = src[1]
                rid[i] = (p["v_rid_v"], p["x_min_m"], p["x_max_m"])
            else:
                raise NotImplementedError(f"field component {key} of type '{src[0]}'")
    else:
        raise NotImplementedError(f"field provider {type(prov).__name__}")

    # line tables in component order, with offsets (-1 = no table)
    line_off = np.full(6, -1, np.int64)
    line_len = np.zeros(6, np.int64)
    flat_x, flat_y, pos, j = [], [], 0, 0
    for i in range(6):
        if modes[i] == 2:
            line_off[i], line_len[i] = pos, len(xs[j])
            flat_x.append(xs[j]); flat_y.append(ys[j]); pos += len(xs[j]); j += 1
    lx = np.concatenate(flat_x) if flat_x else np.zeros(1)
    ly = np.concatenate(flat_y) if flat_y else np.zeros(1)
    return modes, values, scales, lx, ly, line_off, line_len, rid


# ---------------------------------------------------------------------------
# Compiled push
# ---------------------------------------------------------------------------

def _compile():
    global _push
    if _push is not None:
        return _push
    import numba as nb

    # The field is evaluated inline in the step loop. Calling a helper that
    # takes the field arrays costs ~100 ns per call (Numba updates each array's
    # reference count on every call, even when inlined), against a few ns here.

    @nb.njit(cache=True, nogil=True)
    def push(pos, vel, qm, mass, active, travel, n_steps, step_len, max_gyro_angle,
             modes, values, scales, lx, ly, loff, llen, rid,
             use_bb, bbmin, bbmax, max_dist, min_e, seed,
             seg_s, seg_e, seg_v, seg_ok):
        np.random.seed(seed)
        n = pos.shape[0]
        f = np.zeros(6)                     # Bx, By, Bz, Ex, Ey, Ez at the step start
        for i in range(n):
            for k in range(n_steps):
                seg_ok[i, k] = False
            if not active[i]:
                continue
            px = pos[i, 0]; py = pos[i, 1]; pz = pos[i, 2]
            vx = vel[i, 0]; vy = vel[i, 1]; vz = vel[i, 2]
            q = qm[i]
            for k in range(n_steps):
                speed = math.sqrt(max(vx * vx + vy * vy + vz * vz, 0.0))
                if not (speed > 1e-12):
                    active[i] = False          # zero speed: no segment, stops
                    break
                jitter = np.random.uniform(0.9, 1.1)
                dt = (step_len * jitter) / speed
                for c in range(6):
                    m = modes[c]
                    if m == 0:
                        f[c] = 0.0
                    elif m == 1:
                        f[c] = values[c] * scales[c]
                    elif m == 2:
                        # linear interpolation in x, clamped to the end values
                        o = loff[c]
                        last = o + llen[c] - 1
                        if px <= lx[o]:
                            f[c] = ly[o] * scales[c]
                        elif px >= lx[last]:
                            f[c] = ly[last] * scales[c]
                        else:
                            lo = o
                            hi = last
                            while hi - lo > 1:
                                mid = (lo + hi) // 2
                                if lx[mid] <= px:
                                    lo = mid
                                else:
                                    hi = mid
                            w = (px - lx[lo]) / (lx[hi] - lx[lo])
                            f[c] = (ly[lo] * (1.0 - w) + ly[hi] * w) * scales[c]
                    else:
                        # RID piecewise Ey
                        val = 0.0
                        if px > rid[c, 1] and px < rid[c, 2]:
                            mag = rid[c, 0] / 0.108
                            if py > 0.118 and py < 0.24:
                                val = -mag
                            elif py > 0.0 and py < 0.118:
                                val = mag
                            elif py > -0.118 and py < 0.0:
                                val = -mag
                            elif py > -0.24 and py < -0.118:
                                val = mag
                        f[c] = val * scales[c]
                bx = f[0]; by = f[1]; bz = f[2]; ex = f[3]; ey = f[4]; ez = f[5]
                if max_gyro_angle > 0.0:
                    omega = abs(q) * math.sqrt(bx * bx + by * by + bz * bz)
                    if omega > 0.0:
                        dtc = max_gyro_angle * (jitter / 1.1) / max(omega, 1e-300)
                        if dtc < dt:
                            dt = dtc
                h = q * 0.5 * dt
                # Boris
                vmx = vx + ex * h; vmy = vy + ey * h; vmz = vz + ez * h
                tx = bx * h; ty = by * h; tz = bz * h
                t2 = tx * tx + ty * ty + tz * tz
                sx = 2.0 * tx / (1.0 + t2); sy = 2.0 * ty / (1.0 + t2); sz = 2.0 * tz / (1.0 + t2)
                vpx = vmx + (vmy * tz - vmz * ty)
                vpy = vmy + (vmz * tx - vmx * tz)
                vpz = vmz + (vmx * ty - vmy * tx)
                vx = vmx + (vpy * sz - vpz * sy) + ex * h
                vy = vmy + (vpz * sx - vpx * sz) + ey * h
                vz = vmz + (vpx * sy - vpy * sx) + ez * h
                nx = px + vx * dt; ny = py + vy * dt; nz = pz + vz * dt
                seg_s[i, k, 0] = px; seg_s[i, k, 1] = py; seg_s[i, k, 2] = pz
                seg_e[i, k, 0] = nx; seg_e[i, k, 1] = ny; seg_e[i, k, 2] = nz
                seg_v[i, k, 0] = vx; seg_v[i, k, 1] = vy; seg_v[i, k, 2] = vz
                seg_ok[i, k] = True
                dx = nx - px; dy = ny - py; dz = nz - pz
                travel[i] += math.sqrt(dx * dx + dy * dy + dz * dz)
                px = nx; py = ny; pz = nz
                if use_bb and (nx < bbmin[0] or ny < bbmin[1] or nz < bbmin[2]
                               or nx > bbmax[0] or ny > bbmax[1] or nz > bbmax[2]):
                    active[i] = False
                    break
                if max_dist > 0.0 and travel[i] >= max_dist:
                    active[i] = False
                    break
                if min_e >= 0.0:
                    e_ev = 0.5 * mass[i] * (vx * vx + vy * vy + vz * vz) / 1.602176634e-19
                    if e_ev <= min_e:
                        active[i] = False
                        break
            pos[i, 0] = px; pos[i, 1] = py; pos[i, 2] = pz
            vel[i, 0] = vx; vel[i, 1] = vy; vel[i, 2] = vz

    _push = push
    return push


def status():
    try:
        import numba  # noqa: F401
        return True, f"Numba {numba.__version__}"
    except Exception as exc:
        return False, f"Numba not installed ({exc.__class__.__name__}); run 'pip install numba'"


# ---------------------------------------------------------------------------
# Engine (same signature and return value as run_simulation_em_track_then_bvh)
# ---------------------------------------------------------------------------

def run_simulation_em_fast(scene_mesh, face_offsets, face_counts, particle_sources_list,
                           deposition_model, particle_batch_size, num_cpu_cores,
                           em_step_length_m, em_max_steps, em_max_distance_m=None,
                           em_min_energy_ev=None, external_field_cfg=None,
                           reaction_model_cfg=None, bounding_box_min_corner_m=None,
                           bounding_box_max_corner_m=None, save_impact_flags=None,
                           max_impact_records=None, em_bvh_checkpoint_distance_m=None,
                           em_min_steps_per_gyro_orbit=None, trajectory_export_enabled=False,
                           trajectory_export_max_particles=200, trajectory_export_dir=None):
    args = dict(particle_batch_size=particle_batch_size, num_cpu_cores=num_cpu_cores,
                em_step_length_m=em_step_length_m, em_max_steps=em_max_steps,
                em_max_distance_m=em_max_distance_m, em_min_energy_ev=em_min_energy_ev,
                external_field_cfg=external_field_cfg, reaction_model_cfg=reaction_model_cfg,
                bounding_box_min_corner_m=bounding_box_min_corner_m,
                bounding_box_max_corner_m=bounding_box_max_corner_m,
                save_impact_flags=save_impact_flags, max_impact_records=max_impact_records,
                em_bvh_checkpoint_distance_m=em_bvh_checkpoint_distance_m,
                em_min_steps_per_gyro_orbit=em_min_steps_per_gyro_orbit,
                trajectory_export_enabled=trajectory_export_enabled,
                trajectory_export_max_particles=trajectory_export_max_particles,
                trajectory_export_dir=trajectory_export_dir)

    def fallback(why):
        print(f"  - Fast EM engine not used: {why}. Running the standard EM engine.")
        return std_engine.run_simulation_em_track_then_bvh(
            scene_mesh, face_offsets, face_counts, particle_sources_list, deposition_model, **args)

    ok, desc = status()
    if not ok:
        return fallback(desc)
    if str((reaction_model_cfg or {}).get("type", "none")).strip().lower() not in ("none", "off", "null", ""):
        return fallback("reactions are enabled")
    if save_impact_flags and any(save_impact_flags):
        return fallback("impact records are requested")
    if len(face_counts) == 0:
        return fallback("no geometry")
    try:
        modes, values, scales, lx, ly, loff, llen, rid = _field_tables(external_field_cfg)
    except NotImplementedError as exc:
        return fallback(f"unsupported field ({exc})")

    push = _compile()
    num_objects = len(face_counts)
    available = os.cpu_count() or 1
    n_threads = available if num_cpu_cores == -1 else max(1, int(num_cpu_cores))
    if em_bvh_checkpoint_distance_m:
        ck = max(1, int(math.ceil(em_bvh_checkpoint_distance_m / em_step_length_m)))
    else:
        ck = DEFAULT_CHECKPOINT_STEPS
    max_gyro = (2.0 * np.pi / float(em_min_steps_per_gyro_orbit)
                if em_min_steps_per_gyro_orbit else -1.0)
    use_bb = bounding_box_min_corner_m is not None and bounding_box_max_corner_m is not None
    if use_bb:
        a = np.asarray(bounding_box_min_corner_m, np.float64); b = np.asarray(bounding_box_max_corner_m, np.float64)
        bbmin, bbmax = np.minimum(a, b), np.maximum(a, b)
    else:
        bbmin = bbmax = np.zeros(3)
    max_dist = float(em_max_distance_m) if em_max_distance_m is not None else -1.0
    min_e = float(em_min_energy_ev) if em_min_energy_ev is not None else -1.0

    print("\nInitializing fast EM engine (compiled per-particle push)...")
    print(f"  - {n_threads} thread(s), chunks of {CHUNK:,} particles, Embree check every {ck} step(s)")
    t0 = time.perf_counter()
    intersector = trimesh.ray.ray_pyembree.RayMeshIntersector(scene_mesh)
    wrap = intersector._scene
    # Commit Embree's scene once, before any thread queries it.
    wrap.scene.run(np.zeros((1, 3), np.float32), np.array([[1, 0, 0]], np.float32))
    # Compile (or load from cache) once in this thread.
    _one = np.zeros((1, 3)); _ok = np.zeros((1, 1), np.bool_)
    push(_one.copy(), np.array([[1.0, 0, 0]]), np.zeros(1), np.ones(1), np.ones(1, np.bool_), np.zeros(1),
         1, em_step_length_m, max_gyro, modes, values, scales, lx, ly, loff, llen, rid,
         use_bb, bbmin, bbmax, max_dist, min_e, 1,
         np.zeros((1, 1, 3)), np.zeros((1, 1, 3)), np.zeros((1, 1, 3)), _ok)
    print(f"  - Setup and compilation: {time.perf_counter() - t0:.1f} s")

    total_particles = sum(int(s.num_particles) for s in particle_sources_list)
    n_chunks = math.ceil(total_particles / CHUNK) if total_particles else 0
    base_seed = int(np.random.randint(0, 2**31 - 1))
    offsets_arr = np.asarray(face_offsets)
    lock = threading.Lock()
    stats = {"out_of_steps": 0}

    def run_chunk(batch, chunk_idx):
        n = len(batch["origins"])
        pos = batch["origins"].astype(np.float64, copy=True)
        mass = batch["masses_kg"].astype(np.float64, copy=True)
        charge = batch["charge_states"].astype(np.int64, copy=True)
        current = batch["currents_a"].astype(np.float64, copy=True)
        energy = batch["energies_ev"].astype(np.float64)
        speed = np.sqrt(2.0 * np.maximum(energy, 0.0) * ELEMENTARY_CHARGE_C / np.maximum(mass, 1e-30))
        vel = batch["directions"].astype(np.float64) * speed[:, None]
        qm = charge * ELEMENTARY_CHARGE_C / np.maximum(mass, 1e-30)
        active = np.ones(n, np.bool_)
        travel = np.zeros(n)
        seg_s = np.empty((n, ck, 3)); seg_e = np.empty((n, ck, 3)); seg_v = np.empty((n, ck, 3))
        seg_ok = np.empty((n, ck), np.bool_)
        energy0 = energy.copy()
        src_idx = batch["source_indices"].astype(np.int32)

        def _record(pids, k, step0, pos_unused=None):
            ok = seg_ok[pids, :k]
            pp, kk = np.nonzero(ok)
            if pp.size == 0:
                return
            gp = pids[pp]
            segs = np.empty(pp.size, dtype=SEGMENT_DTYPE)
            segs["particle_id"] = gp
            segs["step_index"] = step0 + kk
            segs["start_pos"] = seg_s[gp, kk]
            segs["end_pos"] = seg_e[gp, kk]
            segs["velocity"] = seg_v[gp, kk]
            segs["mass_kg"] = mass[gp]
            segs["charge_state"] = charge[gp]
            segs["kinetic_energy_ev"] = energy0[gp]
            segs["current_a"] = current[gp]
            segs["source_index"] = src_idx[gp]
            recorder.add_segments(segs, allowed, particle_id_offset=traj_offset)
        hit_tri, hit_dep, hit_cs = [], [], []
        allowed = None
        traj_offset = chunk_idx * CHUNK      # chunks never exceed CHUNK, so ids stay unique
        if tracker is not None:
            with lock:
                allowed = tracker.reserve(batch["source_indices"]) or None
        allowed_arr = np.fromiter(allowed, dtype=np.int64) if allowed else None
        step = 0
        while step < em_max_steps and active.any():
            k = min(ck, int(em_max_steps) - step)
            push(pos, vel, qm, mass, active, travel, k, em_step_length_m, max_gyro,
                 modes, values, scales, lx, ly, loff, llen, rid,
                 use_bb, bbmin, bbmax, max_dist, min_e,
                 (base_seed + 7919 * chunk_idx + step) % (2**31 - 1),
                 seg_s, seg_e, seg_v, seg_ok)
            ok_flat = seg_ok[:, :k].reshape(-1)
            idx = np.flatnonzero(ok_flat)                  # particle-major: p * k + step
            if idx.size:
                s = seg_s[:, :k].reshape(-1, 3)[idx]
                e = seg_e[:, :k].reshape(-1, 3)[idx]
                d = e - s
                L = np.sqrt(np.einsum("ij,ij->i", d, d))
                good = L > 1e-14
                dirs = np.zeros_like(d)
                dirs[good] = d[good] / L[good, None]
                tri = wrap.scene.run(((s - wrap.origin) * wrap.scale).astype(np.float32),
                                     dirs.astype(np.float32),
                                     dists=((L + 1e-9) * wrap.scale).astype(np.float32))
                hit = tri != -1
                if hit.any():
                    hseg = idx[hit]
                    pid = hseg // k
                    _, first = np.unique(pid, return_index=True)   # earliest step per particle
                    hseg, pid, htri = hseg[first], pid[first], tri[hit][first].astype(np.int64)
                    v = seg_v[:, :k].reshape(-1, 3)[hseg]
                    e_ev = 0.5 * mass[pid] * np.einsum("ij,ij->i", v, v) / ELEMENTARY_CHARGE_C
                    dep = e_ev * current[pid] / np.maximum(np.abs(charge[pid]), 1) * deposition_model(e_ev)
                    hit_tri.append(htri); hit_dep.append(np.broadcast_to(dep, htri.shape).astype(np.float64))
                    hit_cs.append(charge[pid])
                    active[pid] = False
                    if allowed_arr is not None:
                        sel = np.isin(pid, allowed_arr)
                        if sel.any():
                            hit_info = {}
                            for sg, p_, t_, en in zip(hseg[sel], pid[sel], htri[sel], e_ev[sel]):
                                o = seg_s[:, :k].reshape(-1, 3)[sg]
                                dvec = seg_e[:, :k].reshape(-1, 3)[sg] - o
                                den = float(np.dot(dvec, tri_n[t_]))
                                t = float(np.dot(tri_v0[t_] - o, tri_n[t_])) / den if abs(den) > 1e-300 else 0.0
                                hit_info[int(p_)] = (int(step + sg % k), o + min(max(t, 0.0), 1.0) * dvec,
                                                     int(charge[p_]), float(en))
                            pending_hits = hit_info
                        else:
                            pending_hits = None
                    else:
                        pending_hits = None
                else:
                    pending_hits = None
            else:
                pending_hits = None
            if allowed_arr is not None:
                _record(allowed_arr, k, step, pos_unused=None)
                if pending_hits:
                    recorder.truncate_at_impact(pending_hits, particle_id_offset=traj_offset)
            step += k
        with lock:
            stats["out_of_steps"] += int(active.sum())
        if hit_tri:
            return np.concatenate(hit_tri), np.concatenate(hit_dep), np.concatenate(hit_cs)
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int64)

    tracker, recorder = std_engine._setup_trajectory_export(
        particle_sources_list, trajectory_export_enabled, trajectory_export_max_particles)
    tri_v0 = np.asarray(scene_mesh.triangles[:, 0, :]) if recorder is not None else None
    tri_n = np.asarray(scene_mesh.face_normals) if recorder is not None else None

    n_faces_total = int(sum(face_counts))
    acc = {}   # charge state -> float64 per-face accumulator
    t1 = time.perf_counter()
    chunks = std_engine._iter_particle_batches(particle_sources_list, CHUNK)
    with ThreadPoolExecutor(max_workers=n_threads) as ex, \
            tqdm(total=n_chunks, desc="EM chunks") as pbar:
        futures = {}
        submitted = 0

        def top_up():
            nonlocal submitted
            while len(futures) < 3 * n_threads:
                try:
                    b = next(chunks)
                except StopIteration:
                    return
                futures[ex.submit(run_chunk, b, submitted)] = None
                submitted += 1

        top_up()
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for f in done:
                del futures[f]
                tri, dep, cs = f.result()
                for c in np.unique(cs):
                    m = cs == c
                    a = acc.setdefault(int(c), np.zeros(n_faces_total))
                    np.add.at(a, tri[m], dep[m])
                pbar.update(1)
            top_up()
    elapsed = time.perf_counter() - t1
    if recorder is not None:
        std_engine._save_trajectory_export(recorder, trajectory_export_dir)
    print(f"  - Traced {total_particles:,} particles in {elapsed:.1f} s "
          f"({total_particles / max(elapsed, 1e-9) / 1e6:.2f} M particles/s)")

    def split(a):
        return [a[int(o):int(o) + int(c)].astype(np.float32) for o, c in zip(offsets_arr, face_counts)]

    total_acc = np.zeros(n_faces_total)
    for a in acc.values():
        total_acc += a
    final_power = split(total_acc)
    per_species = {c: split(a) for c, a in acc.items()}
    total_deposited = float(total_acc.sum())
    print(f"Total power deposited: {total_deposited:.2f} W")
    if stats["out_of_steps"]:
        print(f"  WARNING: {stats['out_of_steps']:,} of {total_particles:,} particles were still in "
              f"flight when EM_MAX_STEPS ({int(em_max_steps)}) ran out and deposited nothing.")
    for c in sorted(per_species):
        sp = float(acc[c].sum())
        label = {-1: "H-", 0: "H0", 1: "H+"}.get(c, f"q={c}")
        print(f"  Species {label}: {sp:.2f} W ({100 * sp / total_deposited if total_deposited else 0:.1f}%)")
    return final_power, std_engine._empty_impact_data(num_objects), per_species
