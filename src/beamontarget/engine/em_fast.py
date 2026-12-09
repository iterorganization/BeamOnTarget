# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""
Fast CPU engine for EM mode: compiled per-particle push, reactions, small chunks.

Same physics as engine.run_simulation_em_track_then_bvh, step for step:

* time step = step length x jitter(0.9-1.1) / speed, optionally capped by the
  gyro-orbit limit, the deflection limit and the reaction-probability limit
  (see "Adaptive step" below);
* fields evaluated at the start of the step; non-relativistic Boris push;
* bounding box checked at the end of the step (the step is still recorded);
* reactions (beam-gas cross-sections): rates n(x) sigma(E) v at the end of the
  step, event time drawn from an exponential, at most one reaction per
  step; on a reaction the step is cut at the reaction point and the particle
  continues with its new charge (H-/D- -> H0 or H+, H0 -> H+, H+ -> H0);
* first hit along the recorded steps found with Embree, power
  1/2 m v^2 * I / max(|q|,1) * deposition fraction, credited to the charge
  state the particle had on that step.

Organised for speed:

* a Numba-compiled, nogil loop pushes each particle through one BVH
  checkpoint interval at a time, with the fields, cross-sections and gas
  density read from flat tables (em_tables.py);
* particles are processed in chunks of CHUNK that stay in cache;
* chunks run in a thread pool; each returns its hits as small arrays.

Adaptive step (optional, also in the standard and GPU engines):
EM_MAX_DEFLECTION_PER_STEP_DEG limits the turn of the velocity in one step
from the magnetic and electric fields together, so a long EM_STEP_LENGTH_M
can be used and steps shrink where the fields are strong (e.g. the RID);
EM_MAX_REACTION_PROB_PER_STEP limits the chance of a reaction in one step.
Both read the fields at the step start: a long step that starts just outside
a strong-field region is not shortened, so cover such regions and their
edges with the fine-step region (EM_FINE_REGION_*), which looks along the
step. Hits are found on the straight chord of each step.

Optional: enable with "EM_FAST_ENGINE": true (off by default; the standard
engine is unchanged and stays the default). The standard engine runs instead,
with a WARNING, when Numba is missing, a field uses a 3D grid file, impact
records are on, or the run fails.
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
from beamontarget.engine import engine_used
from beamontarget.engine.em_tables import field_tables, pusher_options, reaction_tables
from beamontarget.interactions.em_tracker_v2 import SEGMENT_DTYPE

ELEMENTARY_CHARGE_C = 1.602176634e-19
CHUNK = 16384                 # particles per task
DEFAULT_CHECKPOINT_STEPS = 10 # used when BVH checkpoints are disabled

# SplitMix64 constants for the thread-local PRNG inside the nogil Numba loop.
_SM_INC = np.uint64(0x9E3779B97F4A7C15)
_SM_M1 = np.uint64(0xBF58476D1CE4E5B9)
_SM_M2 = np.uint64(0x94D049BB133111EB)

_push = None


def _compile():
    global _push
    if _push is not None:
        return _push
    import numba as nb

    # Everything is written inline in one function: calling helpers that take
    # the table arrays costs ~100 ns per call in Numba (array reference counts
    # are updated on every call, even when inlined), against a few ns here.
    @nb.njit(cache=True, nogil=True)
    def push(pos, vel, charge, mass, active, travel, n_steps, step_len,
             max_gyro_angle, max_defl, p_max,
             modes, values, scales, lx, ly, loff, llen, rid,
             rx_on, xs_mode, xs_e0, xs_de, xs_tab, xs_const,
             dens_mode, dens_bg, dens_s, dens_v, dens_dir,
             use_bb, bbmin, bbmax, max_dist, min_e, seed,
             seg_s, seg_e, seg_v, seg_q, seg_ok, dkd, fine):
        # Thread-local PRNG state: Numba's global np.random is not thread-safe under nogil=True.
        rng_state = np.uint64(seed)
        n = pos.shape[0]
        f = np.zeros(6)           # Bx, By, Bz, Ex, Ey, Ez
        sig = np.zeros(4)         # cross-sections of the four channels
        n_xs = xs_tab.shape[1]
        n_dens = dens_s.shape[0]
        log_pmax = -math.log(1.0 - p_max) if p_max > 0.0 else 0.0
        for i in range(n):
            for k in range(n_steps):
                seg_ok[i, k] = False
            if not active[i]:
                continue
            px = pos[i, 0]; py = pos[i, 1]; pz = pos[i, 2]
            vx = vel[i, 0]; vy = vel[i, 1]; vz = vel[i, 2]
            q = charge[i]
            m = mass[i]
            for k in range(n_steps):
                speed = math.sqrt(max(vx * vx + vy * vy + vz * vz, 0.0))
                if not (speed > 1e-12):
                    active[i] = False          # zero speed: no segment, stops
                    break
                rng_state = rng_state + _SM_INC
                _z = rng_state
                _z = (_z ^ (_z >> np.uint64(30))) * _SM_M1
                _z = (_z ^ (_z >> np.uint64(27))) * _SM_M2
                _z = _z ^ (_z >> np.uint64(31))
                jitter = 0.9 + 0.2 * (float(_z >> np.uint64(11)) * 1.1102230246251565e-16)
                dt = (step_len * jitter) / speed
                # --- fine-step region: shorten any step whose straight path would touch the box
                if fine[0] > 0.0 and fine[7] < step_len:
                    t_in = 0.0
                    t_out = dt
                    for c in range(3):
                        pc = px if c == 0 else (py if c == 1 else pz)
                        vc = vx if c == 0 else (vy if c == 1 else vz)
                        lo_c = fine[1 + c]
                        hi_c = fine[4 + c]
                        if abs(vc) < 1e-300:
                            if pc < lo_c or pc > hi_c:
                                t_in = 1.0
                                t_out = 0.0
                        else:
                            ta = (lo_c - pc) / vc
                            tb = (hi_c - pc) / vc
                            if ta > tb:
                                ta, tb = tb, ta
                            if ta > t_in:
                                t_in = ta
                            if tb < t_out:
                                t_out = tb
                    if t_in <= t_out:
                        dtf = (fine[7] * jitter) / speed
                        if dtf < dt:
                            dt = dtf
                # --- fields: pass 0 at the step start (sets the step limits);
                #     pass 1 (DKD mode) at the half-drift point, used for the kick
                qx = px; qy = py; qz = pz
                for fp in range(2 if dkd else 1):
                    for c in range(6):
                        mo = modes[c]
                        if mo == 0:
                            f[c] = 0.0
                        elif mo == 1:
                            f[c] = values[c] * scales[c]
                        elif mo == 2:
                            o = loff[c]
                            last = o + llen[c] - 1
                            if qx <= lx[o]:
                                f[c] = ly[o] * scales[c]
                            elif qx >= lx[last]:
                                f[c] = ly[last] * scales[c]
                            else:
                                lo = o
                                hi = last
                                while hi - lo > 1:
                                    mid = (lo + hi) // 2
                                    if lx[mid] <= qx:
                                        lo = mid
                                    else:
                                        hi = mid
                                w = (qx - lx[lo]) / (lx[hi] - lx[lo])
                                f[c] = (ly[lo] * (1.0 - w) + ly[hi] * w) * scales[c]
                        else:
                            # (v_rid_v, x_min, x_max, y_inner, y_outer, gap) —
                            # the plate geometry comes from the deflector's
                            # "device", see em_tables.
                            val = 0.0
                            if qx > rid[c, 1] and qx < rid[c, 2]:
                                y_in = rid[c, 3]
                                y_out = rid[c, 4]
                                mag = rid[c, 0] / rid[c, 5]
                                if qy > y_in and qy < y_out:
                                    val = -mag
                                elif qy > 0.0 and qy < y_in:
                                    val = mag
                                elif qy > -y_in and qy < 0.0:
                                    val = -mag
                                elif qy > -y_out and qy < -y_in:
                                    val = mag
                            f[c] = val * scales[c]
                    if fp == 1:
                        break
                    bx = f[0]; by = f[1]; bz = f[2]; ex = f[3]; ey = f[4]; ez = f[5]
                    qm = q * 1.602176634e-19 / max(m, 1e-30)
                    bmag = math.sqrt(bx * bx + by * by + bz * bz)
                    # --- adaptive step limits (all scaled by the same jitter)
                    if max_gyro_angle > 0.0:
                        omega = abs(qm) * bmag
                        if omega > 0.0:
                            dtc = max_gyro_angle * (jitter / 1.1) / max(omega, 1e-300)
                            if dtc < dt:
                                dt = dtc
                    if max_defl > 0.0 and q != 0:
                        emag = math.sqrt(ex * ex + ey * ey + ez * ez)
                        turn = abs(qm) * (bmag + emag / speed)      # rad per second
                        if turn > 0.0:
                            dtd = max_defl * (jitter / 1.1) / turn
                            if dtd < dt:
                                dt = dtd
                    if rx_on and p_max > 0.0 and q >= -1 and q <= 1:
                        # reaction rate at the start of the step
                        e_ev0 = 0.5 * m * speed * speed / 1.602176634e-19
                        if xs_mode == 1:
                            for c in range(4):
                                sig[c] = xs_const[c]
                        else:
                            xi = (math.log10(max(e_ev0, 1e-300)) - xs_e0) / xs_de
                            if xi < 0.0:
                                xi = 0.0
                            if xi > n_xs - 1.0:
                                xi = n_xs - 1.0
                            j0 = min(int(xi), n_xs - 2)
                            w = xi - j0
                            for c in range(4):
                                sig[c] = xs_tab[c, j0] * (1.0 - w) + xs_tab[c, j0 + 1] * w
                        if dens_mode == 1:
                            s_ = px * dens_dir[0] + py * dens_dir[1] + pz * dens_dir[2]
                            if s_ <= dens_s[0]:
                                nd = dens_v[0]
                            elif s_ >= dens_s[n_dens - 1]:
                                nd = dens_v[n_dens - 1]
                            else:
                                lo = 0
                                hi = n_dens - 1
                                while hi - lo > 1:
                                    mid = (lo + hi) // 2
                                    if dens_s[mid] <= s_:
                                        lo = mid
                                    else:
                                        hi = mid
                                w = (s_ - dens_s[lo]) / (dens_s[hi] - dens_s[lo])
                                nd = dens_v[lo] * (1.0 - w) + dens_v[hi] * w
                        else:
                            nd = dens_bg
                        if q == -1:
                            r0 = (max(sig[0], 0.0) + max(sig[1], 0.0)) * speed * nd
                        elif q == 0:
                            r0 = max(sig[2], 0.0) * speed * nd
                        else:
                            r0 = max(sig[3], 0.0) * speed * nd
                        if r0 > 0.0:
                            dtr = log_pmax * (jitter / 1.1) / r0
                            if dtr < dt:
                                dt = dtr
                    if dkd and fp == 0:
                        qx = px + vx * 0.5 * dt; qy = py + vy * 0.5 * dt; qz = pz + vz * 0.5 * dt
                bx = f[0]; by = f[1]; bz = f[2]; ex = f[3]; ey = f[4]; ez = f[5]
                qm = q * 1.602176634e-19 / max(m, 1e-30)
                v0x = vx; v0y = vy; v0z = vz
                # --- Boris push (charge at the start of the step)
                h = qm * 0.5 * dt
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
                if dkd:
                    nx = px + (v0x + vx) * 0.5 * dt; ny = py + (v0y + vy) * 0.5 * dt; nz = pz + (v0z + vz) * 0.5 * dt
                else:
                    nx = px + vx * dt; ny = py + vy * dt; nz = pz + vz * dt
                oob = use_bb and (nx < bbmin[0] or ny < bbmin[1] or nz < bbmin[2]
                                  or nx > bbmax[0] or ny > bbmax[1] or nz > bbmax[2])
                q_seg = q
                # --- reaction at the end of the step (not for particles leaving the box)
                if rx_on and (not oob) and q >= -1 and q <= 1:
                    sp2 = vx * vx + vy * vy + vz * vz
                    spd = math.sqrt(max(sp2, 0.0))
                    e_ev = 0.5 * m * sp2 / 1.602176634e-19
                    if xs_mode == 1:
                        for c in range(4):
                            sig[c] = xs_const[c]
                    else:
                        xi = (math.log10(max(e_ev, 1e-300)) - xs_e0) / xs_de
                        if xi < 0.0:
                            xi = 0.0
                        if xi > n_xs - 1.0:
                            xi = n_xs - 1.0
                        j0 = min(int(xi), n_xs - 2)
                        w = xi - j0
                        for c in range(4):
                            sig[c] = xs_tab[c, j0] * (1.0 - w) + xs_tab[c, j0 + 1] * w
                    if dens_mode == 1:
                        s_ = nx * dens_dir[0] + ny * dens_dir[1] + nz * dens_dir[2]
                        if s_ <= dens_s[0]:
                            nd = dens_v[0]
                        elif s_ >= dens_s[n_dens - 1]:
                            nd = dens_v[n_dens - 1]
                        else:
                            lo = 0
                            hi = n_dens - 1
                            while hi - lo > 1:
                                mid = (lo + hi) // 2
                                if dens_s[mid] <= s_:
                                    lo = mid
                                else:
                                    hi = mid
                            w = (s_ - dens_s[lo]) / (dens_s[hi] - dens_s[lo])
                            nd = dens_v[lo] * (1.0 - w) + dens_v[hi] * w
                    else:
                        nd = dens_bg
                    s0 = max(sig[0], 0.0) * spd * nd
                    s1 = max(sig[1], 0.0) * spd * nd
                    if q == -1:
                        rate = s0 + s1
                    elif q == 0:
                        rate = max(sig[2], 0.0) * spd * nd
                    else:
                        rate = max(sig[3], 0.0) * spd * nd
                    if rate > 0.0:
                        rng_state = rng_state + _SM_INC
                        _z = rng_state
                        _z = (_z ^ (_z >> np.uint64(30))) * _SM_M1
                        _z = (_z ^ (_z >> np.uint64(27))) * _SM_M2
                        _z = _z ^ (_z >> np.uint64(31))
                        u = float(_z >> np.uint64(11)) * 1.1102230246251565e-16
                        if u > 1.0 - 2.220446049250313e-16:
                            u = 1.0 - 2.220446049250313e-16
                        t_ev = -math.log1p(-u) / max(rate, 1e-300)
                        if t_ev < dt:
                            # cut the step at the reaction point, change charge
                            if dkd and t_ev < 0.5 * dt:
                                vx = v0x; vy = v0y; vz = v0z      # reaction before the kick
                                nx = px + vx * t_ev; ny = py + vy * t_ev; nz = pz + vz * t_ev
                            elif dkd:
                                nx = px + v0x * 0.5 * dt + vx * (t_ev - 0.5 * dt)
                                ny = py + v0y * 0.5 * dt + vy * (t_ev - 0.5 * dt)
                                nz = pz + v0z * 0.5 * dt + vz * (t_ev - 0.5 * dt)
                            else:
                                nx = px + vx * t_ev; ny = py + vy * t_ev; nz = pz + vz * t_ev
                            if q == -1:
                                rng_state = rng_state + _SM_INC
                                _z = rng_state
                                _z = (_z ^ (_z >> np.uint64(30))) * _SM_M1
                                _z = (_z ^ (_z >> np.uint64(27))) * _SM_M2
                                _z = _z ^ (_z >> np.uint64(31))
                                u2 = float(_z >> np.uint64(11)) * 1.1102230246251565e-16
                                if u2 < (s0 / rate if rate > 0.0 else 0.5):
                                    q = 0
                                else:
                                    q = 1
                            elif q == 0:
                                q = 1
                            else:
                                q = 0
                seg_s[i, k, 0] = px; seg_s[i, k, 1] = py; seg_s[i, k, 2] = pz
                seg_e[i, k, 0] = nx; seg_e[i, k, 1] = ny; seg_e[i, k, 2] = nz
                seg_v[i, k, 0] = vx; seg_v[i, k, 1] = vy; seg_v[i, k, 2] = vz
                seg_q[i, k] = q_seg
                seg_ok[i, k] = True
                dx = nx - px; dy = ny - py; dz = nz - pz
                travel[i] += math.sqrt(dx * dx + dy * dy + dz * dz)
                px = nx; py = ny; pz = nz
                if oob:
                    active[i] = False
                    break
                if travel[i] >= max_dist:          # +inf when EM_MAX_DISTANCE_M is unset
                    active[i] = False
                    break
                if min_e >= 0.0:
                    e_now = 0.5 * m * (vx * vx + vy * vy + vz * vz) / 1.602176634e-19
                    if e_now <= min_e:
                        active[i] = False
                        break
            pos[i, 0] = px; pos[i, 1] = py; pos[i, 2] = pz
            vel[i, 0] = vx; vel[i, 1] = vy; vel[i, 2] = vz
            charge[i] = q

    _push = push
    return push


def status():
    try:
        import numba  # noqa: F401
        return True, f"Numba {numba.__version__}"
    except Exception as exc:
        return False, f"Numba not installed ({exc.__class__.__name__}); run 'pip install numba'"


def step_limits(em_min_steps_per_gyro_orbit, em_max_deflection_per_step_deg, em_max_reaction_prob_per_step):
    """(max gyro angle [rad], max deflection [rad], max reaction probability); <= 0 = off."""
    max_gyro = (2.0 * np.pi / float(em_min_steps_per_gyro_orbit)
                if em_min_steps_per_gyro_orbit else -1.0)
    max_defl = (np.deg2rad(float(em_max_deflection_per_step_deg))
                if em_max_deflection_per_step_deg else -1.0)
    p_max = float(em_max_reaction_prob_per_step) if em_max_reaction_prob_per_step else -1.0
    if p_max >= 1.0:
        p_max = -1.0
    return max_gyro, max_defl, p_max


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
                           trajectory_export_max_particles=200, trajectory_export_dir=None,
                           em_max_deflection_per_step_deg=None, em_max_reaction_prob_per_step=None,
                           em_pusher="kd", em_fine_region_min_m=None, em_fine_region_max_m=None,
                           em_fine_step_length_m=None, _quiet=False):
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
                trajectory_export_dir=trajectory_export_dir,
                em_max_deflection_per_step_deg=em_max_deflection_per_step_deg,
                em_max_reaction_prob_per_step=em_max_reaction_prob_per_step,
                em_pusher=em_pusher, em_fine_region_min_m=em_fine_region_min_m,
                em_fine_region_max_m=em_fine_region_max_m, em_fine_step_length_m=em_fine_step_length_m)

    def fallback(why):
        print(f"  - WARNING: Fast EM engine not used: {why}. Running the standard EM engine instead.")
        return std_engine.run_simulation_em_track_then_bvh(
            scene_mesh, face_offsets, face_counts, particle_sources_list, deposition_model, **args)

    ok, desc = status()
    if not ok:
        return fallback(desc)
    if save_impact_flags and any(save_impact_flags):
        return fallback("impact records are requested")
    if len(face_counts) == 0:
        return fallback("no geometry")
    try:
        F = field_tables(external_field_cfg)
    except NotImplementedError as exc:
        return fallback(f"unsupported field ({exc})")
    try:
        R = reaction_tables(reaction_model_cfg, particle_sources_list)
    except NotImplementedError as exc:
        return fallback(f"unsupported reaction model ({exc})")

    def _run():
        push = _compile()
        num_objects = len(face_counts)
        available = os.cpu_count() or 1
        n_threads = available if num_cpu_cores == -1 else max(1, int(num_cpu_cores))
        if em_bvh_checkpoint_distance_m:
            ck = max(1, int(math.ceil(em_bvh_checkpoint_distance_m / em_step_length_m)))
        else:
            ck = DEFAULT_CHECKPOINT_STEPS
        max_gyro, max_defl, p_max = step_limits(em_min_steps_per_gyro_orbit,
                                                em_max_deflection_per_step_deg,
                                                em_max_reaction_prob_per_step)
        dkd, fine = pusher_options(em_pusher, em_fine_region_min_m, em_fine_region_max_m, em_fine_step_length_m)
        use_bb = bounding_box_min_corner_m is not None and bounding_box_max_corner_m is not None
        if use_bb:
            a = np.asarray(bounding_box_min_corner_m, np.float64); b = np.asarray(bounding_box_max_corner_m, np.float64)
            bbmin, bbmax = np.minimum(a, b), np.maximum(a, b)
        else:
            bbmin = bbmax = np.zeros(3)
        # Same rule as the standard engine: any value (0 included) stops a particle
        # once it has travelled that far; unset = no limit.
        max_dist = float(em_max_distance_m) if em_max_distance_m is not None else float("inf")
        min_e = float(em_min_energy_ev) if em_min_energy_ev is not None else -1.0
        table_args = (F.modes, F.values, F.scales, F.line_x, F.line_y, F.line_off, F.line_len, F.rid,
                      bool(R.enabled), int(R.xs_mode), float(R.xs_log10_e0), float(R.xs_dlog10),
                      np.ascontiguousarray(R.xs_table), R.xs_const, int(R.dens_mode),
                      float(R.dens_background), R.dens_s, R.dens_v, R.dens_dir,
                      use_bb, bbmin, bbmax, max_dist, min_e)

        if not _quiet:
            print("\nInitializing fast EM engine (compiled per-particle push)...")
            print(f"  - {n_threads} thread(s), chunks of {CHUNK:,} particles, Embree check every {ck} step(s)")
            print(f"  - Reactions: {'on' if R.enabled else 'off'}"
                  + (f"; adaptive step: deflection <= {em_max_deflection_per_step_deg} deg" if max_defl > 0 else "")
                  + (f"; reaction probability <= {p_max:g} per step" if p_max > 0 else ""))
            print(f"  - Pusher: {'drift-kick-drift' if dkd else 'kick-drift'}"
                  + (f"; fine-step region {fine[1:4].tolist()} .. {fine[4:7].tolist()} m, step {fine[7]:g} m"
                     if fine[0] > 0 else ""))
        t0 = time.perf_counter()
        intersector = trimesh.ray.ray_pyembree.RayMeshIntersector(scene_mesh)
        wrap = intersector._scene
        # Commit Embree's scene once, before any thread queries it.
        wrap.scene.run(np.zeros((1, 3), np.float32), np.array([[1, 0, 0]], np.float32))
        # Compile (or load from cache) once in this thread.
        step_len = float(em_step_length_m)
        push(np.zeros((1, 3)), np.array([[1.0, 0, 0]]), np.zeros(1, np.int64), np.ones(1),
             np.ones(1, np.bool_), np.zeros(1), 1, step_len, max_gyro, max_defl, p_max,
             *table_args, np.uint64(1),
             np.zeros((1, 1, 3)), np.zeros((1, 1, 3)), np.zeros((1, 1, 3)), np.zeros((1, 1), np.int64),
             np.zeros((1, 1), np.bool_), dkd, fine)
        if not _quiet:
            print(f"  - Setup and compilation: {time.perf_counter() - t0:.1f} s")

        total_particles = sum(int(s.num_particles) for s in particle_sources_list)
        n_chunks = math.ceil(total_particles / CHUNK) if total_particles else 0
        base_seed = int(np.random.randint(0, 2**31 - 1))
        offsets_arr = np.asarray(face_offsets)
        lock = threading.Lock()
        stats = {"out_of_steps": 0}

        tracker, recorder = std_engine._setup_trajectory_export(
            particle_sources_list, trajectory_export_enabled, trajectory_export_max_particles)
        tri_v0 = np.asarray(scene_mesh.triangles[:, 0, :]) if recorder is not None else None
        tri_n = np.asarray(scene_mesh.face_normals) if recorder is not None else None

        def run_chunk(batch, chunk_idx):
            n = len(batch["origins"])
            pos = batch["origins"].astype(np.float64, copy=True)
            mass = batch["masses_kg"].astype(np.float64, copy=True)
            charge = batch["charge_states"].astype(np.int64, copy=True)
            current = batch["currents_a"].astype(np.float64, copy=True)
            energy0 = batch["energies_ev"].astype(np.float64)
            speed = np.sqrt(2.0 * np.maximum(energy0, 0.0) * ELEMENTARY_CHARGE_C / np.maximum(mass, 1e-30))
            vel = batch["directions"].astype(np.float64) * speed[:, None]
            active = np.ones(n, np.bool_)
            travel = np.zeros(n)
            seg_s = np.empty((n, ck, 3)); seg_e = np.empty((n, ck, 3)); seg_v = np.empty((n, ck, 3))
            seg_q = np.empty((n, ck), np.int64)
            seg_ok = np.empty((n, ck), np.bool_)
            src_idx = batch["source_indices"].astype(np.int32)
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
                chunk_seed = np.uint64(
                    (base_seed * 0x9E3779B97F4A7C15
                     + chunk_idx * 0xBF58476D1CE4E5B9
                     + step * 0x94D049BB133111EB)
                    & 0xFFFFFFFFFFFFFFFF
                )
                push(pos, vel, charge, mass, active, travel, k, step_len, max_gyro, max_defl, p_max,
                     *table_args, chunk_seed,
                     seg_s, seg_e, seg_v, seg_q, seg_ok, dkd, fine)
                idx = np.flatnonzero(seg_ok[:, :k].reshape(-1))      # particle-major: p * k + step
                pending_hits = None
                if allowed_arr is not None and idx.size:
                    pp, kk = np.nonzero(seg_ok[allowed_arr, :k])
                    if pp.size:
                        gp = allowed_arr[pp]
                        segs = np.empty(pp.size, dtype=SEGMENT_DTYPE)
                        segs["particle_id"] = gp
                        segs["step_index"] = step + kk
                        segs["start_pos"] = seg_s[gp, kk]
                        segs["end_pos"] = seg_e[gp, kk]
                        segs["velocity"] = seg_v[gp, kk]
                        segs["mass_kg"] = mass[gp]
                        segs["charge_state"] = seg_q[gp, kk]
                        segs["kinetic_energy_ev"] = energy0[gp]
                        segs["current_a"] = current[gp]
                        segs["source_index"] = src_idx[gp]
                        recorder.add_segments(segs, allowed, particle_id_offset=traj_offset)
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
                    hit = (tri != -1) & good
                    if hit.any():
                        hseg = idx[hit]
                        pid = hseg // k
                        _, first = np.unique(pid, return_index=True)   # earliest step per particle
                        hseg, pid, htri = hseg[first], pid[first], tri[hit][first].astype(np.int64)
                        v = seg_v[:, :k].reshape(-1, 3)[hseg]
                        qh = seg_q[:, :k].reshape(-1)[hseg]
                        e_ev = 0.5 * mass[pid] * np.einsum("ij,ij->i", v, v) / ELEMENTARY_CHARGE_C
                        dep = e_ev * current[pid] / np.maximum(np.abs(qh), 1) * deposition_model(e_ev)
                        hit_tri.append(htri); hit_dep.append(np.broadcast_to(dep, htri.shape).astype(np.float64))
                        hit_cs.append(qh)
                        active[pid] = False
                        if allowed_arr is not None:
                            sel = np.isin(pid, allowed_arr)
                            if sel.any():
                                pending_hits = {}
                                for sg, p_, t_, en, qq in zip(hseg[sel], pid[sel], htri[sel], e_ev[sel], qh[sel]):
                                    o = seg_s[:, :k].reshape(-1, 3)[sg]
                                    dvec = seg_e[:, :k].reshape(-1, 3)[sg] - o
                                    den = float(np.dot(dvec, tri_n[t_]))
                                    t = float(np.dot(tri_v0[t_] - o, tri_n[t_])) / den if abs(den) > 1e-300 else 0.0
                                    pending_hits[int(p_)] = (int(step + sg % k), o + min(max(t, 0.0), 1.0) * dvec,
                                                             int(qq), float(en))
                if pending_hits:
                    recorder.truncate_at_impact(pending_hits, particle_id_offset=traj_offset)
                step += k
            with lock:
                stats["out_of_steps"] += int(active.sum())
            if hit_tri:
                return np.concatenate(hit_tri), np.concatenate(hit_dep), np.concatenate(hit_cs)
            return np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int64)

        n_faces_total = int(sum(face_counts))
        acc = {}   # charge state -> float64 per-face accumulator
        t1 = time.perf_counter()
        chunks = std_engine._iter_particle_batches(particle_sources_list, CHUNK)
        with ThreadPoolExecutor(max_workers=n_threads) as ex, \
                tqdm(total=n_chunks, desc="EM chunks", disable=_quiet) as pbar:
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
                for fut in done:
                    del futures[fut]
                    tri, dep, cs = fut.result()
                    for c in np.unique(cs):
                        msk = cs == c
                        a = acc.setdefault(int(c), np.zeros(n_faces_total))
                        np.add.at(a, tri[msk], dep[msk])
                    pbar.update(1)
                top_up()
        elapsed = time.perf_counter() - t1
        if recorder is not None:
            std_engine._save_trajectory_export(recorder, trajectory_export_dir)

        def split(a):
            return [a[int(o):int(o) + int(c)].astype(np.float32) for o, c in zip(offsets_arr, face_counts)]

        total_acc = np.zeros(n_faces_total)
        for a in acc.values():
            total_acc += a
        final_power = split(total_acc)
        per_species = {c: split(a) for c, a in acc.items()}
        total_deposited = float(total_acc.sum())
        if not _quiet:
            print(f"  - Traced {total_particles:,} particles in {elapsed:.1f} s "
                  f"({total_particles / max(elapsed, 1e-9) / 1e6:.2f} M particles/s)")
            print(f"Total power deposited: {total_deposited:.2f} W")
            if stats["out_of_steps"]:
                print(f"  WARNING: {stats['out_of_steps']:,} of {total_particles:,} particles were still in "
                      f"flight when EM_MAX_STEPS ({int(em_max_steps)}) ran out and deposited nothing.")
            for c in sorted(per_species):
                sp = float(acc[c].sum())
                label = {-1: "H-", 0: "H0", 1: "H+"}.get(c, f"q={c}")
                print(f"  Species {label}: {sp:.2f} W ({100 * sp / total_deposited if total_deposited else 0:.1f}%)")
        if not _quiet:
            engine_used.record("em-fast")
        return final_power, std_engine._empty_impact_data(num_objects), per_species

    try:
        return _run()
    except Exception as exc:   # e.g. a Numba compilation error: the standard engine runs instead
        return fallback(f"the run failed ({exc.__class__.__name__}: {exc})")
