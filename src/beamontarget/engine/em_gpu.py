# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""
EM mode on an NVIDIA GPU (NVIDIA Warp): fields, reactions and geometry in one kernel.

Optional: enable with "EM_GPU_ENGINE": true (off by default; the standard EM
engine is unchanged and stays the default). One GPU thread follows one
particle for its whole life:

1. samples it from its beamlet (GaussianTwissBeam, as in engine_gpu.py);
2. at every step: time step with the same jitter and optional limits as the
   other engines (fine-step region, gyro-orbit, deflection, reaction
   probability; fields at the step start), non-relativistic Boris push
   (kick-drift, or drift-kick-drift with the fields at mid-step), bounding box,
   reaction drawn at the end of the step (exponential event time, at most
   one per step, step cut at the reaction point, new charge), then the
   step's straight segment is checked against the mesh BVH;
3. at the first hit, adds 1/2 m v^2 * I / max(|q|,1) * deposition fraction
   to that triangle's total for the charge state of that step (float64
   atomics), and stops. The deposition fraction comes from a float64 table
   over 0 .. 2 x the highest source energy (em_fraction_model); hits outside
   it are counted and reported with a WARNING.

Nothing per particle is stored or copied back; positions and velocities are
double precision, the mesh query single precision (as in Embree).

The physics is the same as engine.run_simulation_em_track_then_bvh, read
from tables (em_tables.py).
Random streams differ, so results agree within Monte Carlo noise. Random
numbers are counter-based (engine_gpu.define_rng): one stream per global
particle index, from one 64-bit run seed drawn from numpy's global generator.

Limits shared with the other engines: each step is checked against the mesh
as a straight chord from its start to its end (with long, strongly bent
steps a grazing hit on an edge can differ by the chord's sag, about
L * angle / 8); and the step limits use the field at the step start (see
config.py, EM_MAX_DEFLECTION_PER_STEP_DEG).

The standard EM engine runs instead, with a WARNING, when the GPU or Warp is
missing, sources are not GaussianTwissBeam, impact records are on, a field or
reaction model has no table form (e.g. 3D grid field files), or anything fails
on the GPU (compilation, GPU memory, a driver reset). Trajectory export comes
from a small separate sample, selected as the standard engine selects it and
traced by the standard engine.
"""
import contextlib
import copy
import io
import math
import time

import numpy as np
from tqdm import tqdm

from beamontarget.engine import engine as std_engine
from beamontarget.engine import engine_gpu
from beamontarget.engine import engine_used
from beamontarget.engine.em_tables import field_tables, reaction_tables
from beamontarget.particles.particles import GaussianTwissBeam

TARGET_LAUNCH_S = 0.25           # aim for short launches (Windows display-driver timeout ~2 s)
MIN_CHUNK, MAX_CHUNK = 1 << 14, 1 << 23

_kernel = None


def _build_kernel():
    global _kernel
    if _kernel is not None:
        return _kernel
    wp = engine_gpu._wp
    rng_key, rng_uniform, rng_normal = engine_gpu.define_rng(wp)

    @wp.func
    def field_value(c: int, x: wp.float64, y: wp.float64, modes: wp.array(dtype=wp.int32),
                    fvals: wp.array(dtype=wp.float64), fscales: wp.array(dtype=wp.float64),
                    lx: wp.array(dtype=wp.float64), ly: wp.array(dtype=wp.float64),
                    loff: wp.array(dtype=wp.int32), llen: wp.array(dtype=wp.int32),
                    rid: wp.array(dtype=wp.float64)):
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        mo = modes[c]
        val = zero
        if mo == 1:
            val = fvals[c] * fscales[c]
        elif mo == 2:
            fo = int(loff[c])
            flast = fo + int(llen[c]) - 1
            if x <= lx[fo]:
                val = ly[fo] * fscales[c]
            elif x >= lx[flast]:
                val = ly[flast] * fscales[c]
            else:
                flo = fo
                fhi = flast
                while fhi - flo > 1:
                    fmid = (flo + fhi) // 2
                    if lx[fmid] <= x:
                        flo = fmid
                    else:
                        fhi = fmid
                fw = (x - lx[flo]) / (lx[fhi] - lx[flo])
                val = (ly[flo] * (one - fw) + ly[fhi] * fw) * fscales[c]
        elif mo == 3:
            # (v_rid_v, x_min, x_max, y_inner, y_outer, gap) — the plate
            # geometry comes from the deflector's "device", see em_tables.
            vr = rid[c * 6 + 0]
            if x > rid[c * 6 + 1] and x < rid[c * 6 + 2]:
                y_in = rid[c * 6 + 3]
                y_out = rid[c * 6 + 4]
                mag = vr / rid[c * 6 + 5]
                if y > y_in and y < y_out:
                    val = -mag
                elif y > zero and y < y_in:
                    val = mag
                elif y > -y_in and y < zero:
                    val = -mag
                elif y > -y_out and y < -y_in:
                    val = mag
            val = val * fscales[c]
        return val

    @wp.kernel
    def em_trace(mesh: wp.uint64,
                 offsets: wp.array(dtype=wp.int64), n_sources: int,
                 center: wp.array(dtype=wp.vec3), uvec: wp.array(dtype=wp.vec3),
                 vvec: wp.array(dtype=wp.vec3), mdir: wp.array(dtype=wp.vec3),
                 pos_scale: wp.array(dtype=wp.vec2), ang_scale: wp.array(dtype=wp.vec2),
                 alpha: wp.array(dtype=wp.vec2), erange: wp.array(dtype=wp.vec2),
                 cur_pp: wp.array(dtype=wp.float64), src_mass: wp.array(dtype=wp.float64),
                 src_charge: wp.array(dtype=wp.int32),
                 start: wp.int64, count: int, seed: wp.uint64,
                 step_len: wp.float64, max_steps: int,
                 max_gyro: wp.float64, max_defl: wp.float64, log_keep: wp.float64,
                 modes: wp.array(dtype=wp.int32), fvals: wp.array(dtype=wp.float64),
                 fscales: wp.array(dtype=wp.float64), lx: wp.array(dtype=wp.float64),
                 ly: wp.array(dtype=wp.float64), loff: wp.array(dtype=wp.int32),
                 llen: wp.array(dtype=wp.int32), rid: wp.array(dtype=wp.float64),
                 rx_on: int, xs_mode: int, xs_e0: wp.float64, xs_de: wp.float64,
                 xs_tab: wp.array(dtype=wp.float64), xs_n: int, xs_const: wp.array(dtype=wp.float64),
                 dens_mode: int, dens_bg: wp.float64, dens_s: wp.array(dtype=wp.float64),
                 dens_v: wp.array(dtype=wp.float64), dens_dir: wp.vec3d,
                 use_bb: int, bbmin: wp.vec3d, bbmax: wp.vec3d, max_dist: wp.float64, min_e: wp.float64,
                 dkd: int, fine_on: int, fine_lo: wp.vec3d, fine_hi: wp.vec3d, fine_step: wp.float64,
                 frac_mode: int, frac_const: wp.float64, frac_table: wp.array(dtype=wp.float64),
                 frac_e0: wp.float64, frac_de: wp.float64,
                 n_faces: int, acc: wp.array(dtype=wp.float64), counters: wp.array(dtype=wp.int64)):
        tid = wp.tid()
        if tid >= count:
            return
        QE = wp.float64(1.602176634e-19)
        gidx = start + wp.int64(tid)
        # --- which source (binary search over cumulative counts)
        lo_s = int(0)
        hi_s = n_sources - 1
        while lo_s < hi_s:
            mid_s = (lo_s + hi_s + 1) // 2
            if offsets[mid_s] <= gidx:
                lo_s = mid_s
            else:
                hi_s = mid_s - 1
        s = lo_s
        # Counter-based random numbers: one stream per global particle index.
        key = rng_key(seed, gidx)
        # --- sample the particle (same formulas as GaussianTwissBeam.generate)
        u1x = float(rng_normal(key, 0))
        u2x = float(rng_normal(key, 2))
        u1y = float(rng_normal(key, 4))
        u2y = float(rng_normal(key, 6))
        ps = pos_scale[s]
        an = ang_scale[s]
        al = alpha[s]
        xpos = ps[0] * u1x
        xpr = an[0] * (-al[0] * u1x + u2x)
        ypos = ps[1] * u1y
        ypr = an[1] * (-al[1] * u1y + u2y)
        o32 = center[s] + xpos * uvec[s] + ypos * vvec[s]
        d32 = wp.normalize(mdir[s] + xpr * uvec[s] + ypr * vvec[s])
        er = erange[s]
        # Uniform over the range in either order, as numpy's uniform(lo, hi) does.
        e0 = wp.float64(er[0]) + (wp.float64(er[1]) - wp.float64(er[0])) * rng_uniform(key, 8)
        draw = int(9)
        m = src_mass[s]
        q = src_charge[s]
        cur = cur_pp[s]
        sp0 = wp.sqrt(wp.max(wp.float64(2.0) * wp.max(e0, wp.float64(0.0)) * QE / wp.max(m, wp.float64(1e-30)), wp.float64(0.0)))
        px = wp.float64(o32[0]); py = wp.float64(o32[1]); pz = wp.float64(o32[2])
        vx = wp.float64(d32[0]) * sp0; vy = wp.float64(d32[1]) * sp0; vz = wp.float64(d32[2]) * sp0
        travel = wp.float64(0.0)
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        alive = int(1)
        k = int(0)
        while alive == 1 and k < max_steps:
            k += 1
            speed = wp.sqrt(wp.max(vx * vx + vy * vy + vz * vz, zero))
            if speed <= wp.float64(1e-12):
                alive = 0
                break
            jitter = wp.float64(0.9) + wp.float64(0.2) * rng_uniform(key, draw)
            draw += 1
            dt = step_len * jitter / speed
            # --- fine-step region: shorten a step whose straight path would touch the box
            if fine_on == 1:
                t_in = zero
                t_out = dt
                for c in range(3):
                    pc = px
                    vc = vx
                    if c == 1:
                        pc = py
                        vc = vy
                    elif c == 2:
                        pc = pz
                        vc = vz
                    if wp.abs(vc) < wp.float64(1e-300):
                        if pc < fine_lo[c] or pc > fine_hi[c]:
                            t_in = one
                            t_out = zero
                    else:
                        ta = (fine_lo[c] - pc) / vc
                        tb = (fine_hi[c] - pc) / vc
                        if ta > tb:
                            tsw = ta
                            ta = tb
                            tb = tsw
                        t_in = wp.max(t_in, ta)
                        t_out = wp.min(t_out, tb)
                if t_in <= t_out:
                    dt = wp.min(dt, fine_step * jitter / speed)
            # --- fields at the start of the step (they set the step limits)
            bx = field_value(0, px, py, modes, fvals, fscales, lx, ly, loff, llen, rid)
            by = field_value(1, px, py, modes, fvals, fscales, lx, ly, loff, llen, rid)
            bz = field_value(2, px, py, modes, fvals, fscales, lx, ly, loff, llen, rid)
            ex = field_value(3, px, py, modes, fvals, fscales, lx, ly, loff, llen, rid)
            ey = field_value(4, px, py, modes, fvals, fscales, lx, ly, loff, llen, rid)
            ez = field_value(5, px, py, modes, fvals, fscales, lx, ly, loff, llen, rid)
            qm = wp.float64(q) * QE / wp.max(m, wp.float64(1e-30))
            bmag = wp.sqrt(bx * bx + by * by + bz * bz)
            # --- adaptive step limits (same jitter scaling as the CPU engines)
            if max_gyro > zero:
                omega = wp.abs(qm) * bmag
                if omega > zero:
                    dt = wp.min(dt, max_gyro * (jitter / wp.float64(1.1)) / omega)
            if max_defl > zero and q != 0:
                emag = wp.sqrt(ex * ex + ey * ey + ez * ez)
                turn = wp.abs(qm) * (bmag + emag / speed)
                if turn > zero:
                    dt = wp.min(dt, max_defl * (jitter / wp.float64(1.1)) / turn)
            # cross-sections and density are needed for the reaction limit (start
            # of step) and for the reaction itself (end of step): computed in a
            # two-pass loop, r == 0 at the start, r == 1 at the end.
            nx = px; ny = py; nz = pz
            q_seg = q
            v0x = vx; v0y = vy; v0z = vz
            for r in range(2):
                if r == 0 and not (rx_on == 1 and log_keep > zero):
                    continue
                if r == 1:
                    if dkd == 1:
                        # drift-kick-drift: kick with the fields at the half-drift point
                        hx = px + vx * wp.float64(0.5) * dt
                        hy = py + vy * wp.float64(0.5) * dt
                        bx = field_value(0, hx, hy, modes, fvals, fscales, lx, ly, loff, llen, rid)
                        by = field_value(1, hx, hy, modes, fvals, fscales, lx, ly, loff, llen, rid)
                        bz = field_value(2, hx, hy, modes, fvals, fscales, lx, ly, loff, llen, rid)
                        ex = field_value(3, hx, hy, modes, fvals, fscales, lx, ly, loff, llen, rid)
                        ey = field_value(4, hx, hy, modes, fvals, fscales, lx, ly, loff, llen, rid)
                        ez = field_value(5, hx, hy, modes, fvals, fscales, lx, ly, loff, llen, rid)
                    # --- Boris push (charge at the start of the step)
                    h = qm * wp.float64(0.5) * dt
                    vmx = vx + ex * h; vmy = vy + ey * h; vmz = vz + ez * h
                    tx = bx * h; ty = by * h; tz = bz * h
                    t2 = tx * tx + ty * ty + tz * tz
                    sx = wp.float64(2.0) * tx / (one + t2)
                    sy = wp.float64(2.0) * ty / (one + t2)
                    sz = wp.float64(2.0) * tz / (one + t2)
                    vpx = vmx + (vmy * tz - vmz * ty)
                    vpy = vmy + (vmz * tx - vmx * tz)
                    vpz = vmz + (vmx * ty - vmy * tx)
                    vx = vmx + (vpy * sz - vpz * sy) + ex * h
                    vy = vmy + (vpz * sx - vpx * sz) + ey * h
                    vz = vmz + (vpx * sy - vpy * sx) + ez * h
                    if dkd == 1:
                        nx = px + (v0x + vx) * wp.float64(0.5) * dt
                        ny = py + (v0y + vy) * wp.float64(0.5) * dt
                        nz = pz + (v0z + vz) * wp.float64(0.5) * dt
                    else:
                        nx = px + vx * dt; ny = py + vy * dt; nz = pz + vz * dt
                    if use_bb == 1:
                        if (nx < bbmin[0] or ny < bbmin[1] or nz < bbmin[2]
                                or nx > bbmax[0] or ny > bbmax[1] or nz > bbmax[2]):
                            alive = 0      # leaves the box: step recorded, no reaction
                    if rx_on == 0 or alive == 0 or q < -1 or q > 1:
                        continue
                # position and speed where the rates are evaluated
                rxp = px; ryp = py; rzp = pz
                if r == 1:
                    rxp = nx; ryp = ny; rzp = nz
                spd = wp.sqrt(wp.max(vx * vx + vy * vy + vz * vz, zero))
                e_ev = wp.float64(0.5) * m * spd * spd / QE
                s0 = zero; s1 = zero; s2 = zero; s3 = zero
                if xs_mode == 1:
                    s0 = xs_const[0]; s1 = xs_const[1]; s2 = xs_const[2]; s3 = xs_const[3]
                else:
                    xi = (wp.log10(wp.max(e_ev, wp.float64(1e-300))) - xs_e0) / xs_de
                    xi = wp.clamp(xi, zero, wp.float64(xs_n - 1))
                    j0 = wp.min(int(xi), xs_n - 2)
                    xw = xi - wp.float64(j0)
                    s0 = xs_tab[0 * xs_n + j0] * (one - xw) + xs_tab[0 * xs_n + j0 + 1] * xw
                    s1 = xs_tab[1 * xs_n + j0] * (one - xw) + xs_tab[1 * xs_n + j0 + 1] * xw
                    s2 = xs_tab[2 * xs_n + j0] * (one - xw) + xs_tab[2 * xs_n + j0 + 1] * xw
                    s3 = xs_tab[3 * xs_n + j0] * (one - xw) + xs_tab[3 * xs_n + j0 + 1] * xw
                nd = dens_bg
                if dens_mode == 1:
                    sc = rxp * dens_dir[0] + ryp * dens_dir[1] + rzp * dens_dir[2]
                    nds = dens_s.shape[0]
                    if sc <= dens_s[0]:
                        nd = dens_v[0]
                    elif sc >= dens_s[nds - 1]:
                        nd = dens_v[nds - 1]
                    else:
                        dlo = int(0)
                        dhi = nds - 1
                        while dhi - dlo > 1:
                            dmid = (dlo + dhi) // 2
                            if dens_s[dmid] <= sc:
                                dlo = dmid
                            else:
                                dhi = dmid
                        dw = (sc - dens_s[dlo]) / (dens_s[dhi] - dens_s[dlo])
                        nd = dens_v[dlo] * (one - dw) + dens_v[dhi] * dw
                rate0 = wp.max(s0, zero) * spd * nd
                rate1 = wp.max(s1, zero) * spd * nd
                rate = zero
                if q == -1:
                    rate = rate0 + rate1
                elif q == 0:
                    rate = wp.max(s2, zero) * spd * nd
                else:
                    rate = wp.max(s3, zero) * spd * nd
                if r == 0:
                    if rate > zero:
                        dt = wp.min(dt, log_keep * (jitter / wp.float64(1.1)) / rate)
                    continue
                if rate > zero:
                    u = rng_uniform(key, draw)
                    draw += 1
                    u = wp.min(u, wp.float64(1.0 - 1.0e-7))
                    t_ev = -wp.log(one - u) / rate
                    if t_ev < dt:
                        if dkd == 1 and t_ev < wp.float64(0.5) * dt:
                            vx = v0x; vy = v0y; vz = v0z          # reaction before the kick
                            nx = px + vx * t_ev; ny = py + vy * t_ev; nz = pz + vz * t_ev
                        elif dkd == 1:
                            th = wp.float64(0.5) * dt
                            nx = px + v0x * th + vx * (t_ev - th)
                            ny = py + v0y * th + vy * (t_ev - th)
                            nz = pz + v0z * th + vz * (t_ev - th)
                        else:
                            nx = px + vx * t_ev; ny = py + vy * t_ev; nz = pz + vz * t_ev
                        if q == -1:
                            u2 = rng_uniform(key, draw)
                            draw += 1
                            if u2 < rate0 / rate:
                                q = 0
                            else:
                                q = 1
                        elif q == 0:
                            q = 1
                        else:
                            q = 0
            # --- this step's straight segment against the mesh
            dx = nx - px; dy = ny - py; dz = nz - pz
            seg = wp.sqrt(dx * dx + dy * dy + dz * dz)
            if seg > wp.float64(1e-14):
                inv = one / seg
                origin = wp.vec3(float(px), float(py), float(pz))
                direc = wp.vec3(float(dx * inv), float(dy * inv), float(dz * inv))
                hit = wp.mesh_query_ray(mesh, origin, direc, float(seg) * 1.000001 + 1.0e-9)
                if hit.result:
                    e_hit = wp.float64(0.5) * m * (vx * vx + vy * vy + vz * vz) / QE
                    fr = frac_const
                    if frac_mode == 1:
                        nt = frac_table.shape[0]
                        xr = (e_hit - frac_e0) / frac_de
                        if xr < zero or xr > wp.float64(nt - 1):
                            wp.atomic_add(counters, 2, wp.int64(1))   # outside the table: clamped
                        xf = wp.clamp(xr, zero, wp.float64(nt - 1))
                        jf = wp.min(int(xf), nt - 2)
                        wf = xf - wp.float64(jf)
                        fr = frac_table[jf] * (one - wf) + frac_table[jf + 1] * wf
                    qa = wp.abs(q_seg)
                    if qa < 1:
                        qa = 1
                    pw = e_hit * cur / wp.float64(qa) * fr
                    sidx = wp.clamp(q_seg + 1, 0, 2)
                    wp.atomic_add(acc, sidx * n_faces + hit.face, pw)
                    wp.atomic_add(counters, 0, wp.int64(1))
                    alive = 0
                    break
            travel = travel + seg
            px = nx; py = ny; pz = nz
            if alive == 0:
                break
            if travel >= max_dist:                      # +inf when EM_MAX_DISTANCE_M is unset
                alive = 0
                break
            if min_e >= zero:
                e_now = wp.float64(0.5) * m * (vx * vx + vy * vy + vz * vz) / QE
                if e_now <= min_e:
                    alive = 0
                    break
        if alive == 1:
            wp.atomic_add(counters, 1, wp.int64(1))     # still in flight when max steps ran out

    _kernel = em_trace
    return em_trace


FRACTION_TABLE_SIZE = 65537


def em_fraction_model(deposition_model, sources):
    """Deposition fraction for the GPU kernel: a constant, or a float64 table.

    Unlike ray mode, a particle's energy at the hit can differ from its start
    energy (the RID's electric field accelerates or decelerates ions), so the
    table spans 0 .. 2 x the highest source energy, with 65537 points (about
    27 eV apart for a 0.9 MeV beam), and the kernel counts hits outside it.
    The CPU engines evaluate deposition_model(e) exactly.
    """
    e_hi = max(max(float(s.energy_range[0]), float(s.energy_range[1])) for s in sources)
    hi = max(2.0 * e_hi, 1.0)
    grid = np.linspace(0.0, hi, FRACTION_TABLE_SIZE)
    vals = np.broadcast_to(np.asarray(deposition_model(grid), dtype=np.float64), grid.shape)
    if np.all(vals == vals[0]):
        return 0, float(vals[0]), np.zeros(2), 0.0, 1.0
    return 1, 0.0, np.ascontiguousarray(vals, dtype=np.float64), 0.0, float(grid[1] - grid[0])


def run_simulation_em_gpu(scene_mesh, face_offsets, face_counts, particle_sources_list,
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
                          em_fine_step_length_m=None):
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
        # The standard EM engine, unchanged, runs instead (never the fast engine:
        # a fallback must land on the reference implementation).
        print(f"  - WARNING: GPU EM engine not used: {why}. Running the standard EM engine instead.")
        return std_engine.run_simulation_em_track_then_bvh(
            scene_mesh, face_offsets, face_counts, particle_sources_list, deposition_model, **args)

    num_objects = len(face_counts)
    ok, desc = engine_gpu.gpu_status()
    if not ok:
        return fallback(desc)
    if save_impact_flags and any(save_impact_flags):
        return fallback("impact records are requested")
    if num_objects == 0 or not particle_sources_list:
        return fallback("no geometry or no particles")
    if not all(type(s) is GaussianTwissBeam for s in particle_sources_list):
        return fallback("sources other than GaussianTwissBeam")
    try:
        F = field_tables(external_field_cfg)
        R = reaction_tables(reaction_model_cfg, particle_sources_list)
    except NotImplementedError as exc:
        return fallback(f"no table form ({exc})")

    try:
        return _run_gpu(scene_mesh, face_offsets, face_counts, particle_sources_list,
                        deposition_model, desc, F, R, args)
    except Exception as exc:   # compile error, out of GPU memory, driver reset (TDR), ...
        return fallback(f"the GPU run failed ({exc.__class__.__name__}: {exc})")


def _run_gpu(scene_mesh, face_offsets, face_counts, particle_sources_list, deposition_model,
             desc, F, R, args):
    em_step_length_m = args["em_step_length_m"]
    em_max_steps = args["em_max_steps"]
    em_max_distance_m = args["em_max_distance_m"]
    em_min_energy_ev = args["em_min_energy_ev"]
    em_min_steps_per_gyro_orbit = args["em_min_steps_per_gyro_orbit"]
    em_max_deflection_per_step_deg = args["em_max_deflection_per_step_deg"]
    em_max_reaction_prob_per_step = args["em_max_reaction_prob_per_step"]
    bounding_box_min_corner_m = args["bounding_box_min_corner_m"]
    bounding_box_max_corner_m = args["bounding_box_max_corner_m"]
    num_objects = len(face_counts)
    wp = engine_gpu._wp
    kern = _build_kernel()
    print("\nInitializing GPU EM engine...")
    print(f"  - Device: {desc}")
    t0 = time.perf_counter()
    scene = engine_gpu.GpuScene(scene_mesh)
    dev = scene.device
    prm = engine_gpu._twiss_parameters(particle_sources_list)
    frac_mode, frac_const, frac_table, frac_e0, frac_de = em_fraction_model(
        deposition_model, particle_sources_list)
    max_gyro = (2.0 * np.pi / float(em_min_steps_per_gyro_orbit)) if em_min_steps_per_gyro_orbit else -1.0
    max_defl = np.deg2rad(float(em_max_deflection_per_step_deg)) if em_max_deflection_per_step_deg else -1.0
    p_max = float(em_max_reaction_prob_per_step) if em_max_reaction_prob_per_step else -1.0
    log_keep = -math.log1p(-p_max) if 0.0 < p_max < 1.0 else -1.0
    from beamontarget.engine.em_tables import pusher_options
    dkd, fine = pusher_options(args["em_pusher"], args["em_fine_region_min_m"],
                               args["em_fine_region_max_m"], args["em_fine_step_length_m"])
    use_bb = bounding_box_min_corner_m is not None and bounding_box_max_corner_m is not None
    bbmin = np.minimum(bounding_box_min_corner_m, bounding_box_max_corner_m) if use_bb else np.zeros(3)
    bbmax = np.maximum(bounding_box_min_corner_m, bounding_box_max_corner_m) if use_bb else np.zeros(3)

    def a(x, dtype):
        np_t = {wp.float64: np.float64, wp.int32: np.int32, wp.int64: np.int64, wp.float32: np.float32}
        if dtype in np_t:
            return wp.array(np.ascontiguousarray(x, dtype=np_t[dtype]).reshape(-1), dtype=dtype, device=dev)
        return wp.array(np.ascontiguousarray(x, dtype=np.float32), dtype=dtype, device=dev)

    cur_pp = [s.total_current / s.num_particles if s.num_particles > 0 else 0.0 for s in particle_sources_list]
    src_mass = [float(s.mass) for s in particle_sources_list]
    src_charge = [int(s.charge_state) for s in particle_sources_list]
    nf = scene.num_faces
    acc = wp.zeros(3 * nf, dtype=wp.float64, device=dev)
    counters = wp.zeros(3, dtype=wp.int64, device=dev)   # hits, out of steps, outside fraction table
    static = [
        wp.array(prm["offsets"], dtype=wp.int64, device=dev), len(particle_sources_list),
        a(prm["center"], wp.vec3), a(prm["uvec"], wp.vec3), a(prm["vvec"], wp.vec3), a(prm["mdir"], wp.vec3),
        a(prm["pos_scale"], wp.vec2), a(prm["ang_scale"], wp.vec2), a(prm["alpha"], wp.vec2),
        a(prm["erange"], wp.vec2), a(cur_pp, wp.float64), a(src_mass, wp.float64), a(src_charge, wp.int32)]
    physics = [
        float(em_step_length_m), int(em_max_steps), float(max_gyro), float(max_defl), float(log_keep),
        a(F.modes, wp.int32), a(F.values, wp.float64), a(F.scales, wp.float64), a(F.line_x, wp.float64),
        a(F.line_y, wp.float64), a(F.line_off, wp.int32), a(F.line_len, wp.int32), a(F.rid, wp.float64),
        int(R.enabled), int(R.xs_mode), float(R.xs_log10_e0), float(R.xs_dlog10),
        a(R.xs_table, wp.float64), int(R.xs_table.shape[1]), a(R.xs_const, wp.float64),
        int(R.dens_mode), float(R.dens_background), a(R.dens_s, wp.float64), a(R.dens_v, wp.float64),
        wp.vec3d(*[float(x) for x in R.dens_dir]),
        int(use_bb), wp.vec3d(*[float(x) for x in bbmin]), wp.vec3d(*[float(x) for x in bbmax]),
        float(em_max_distance_m) if em_max_distance_m is not None else float("inf"),
        float(em_min_energy_ev) if em_min_energy_ev is not None else -1.0,
        int(dkd), int(fine[0] > 0 and fine[7] < float(em_step_length_m)),
        wp.vec3d(*[float(x) for x in fine[1:4]]), wp.vec3d(*[float(x) for x in fine[4:7]]), float(fine[7]),
        int(frac_mode), wp.float64(frac_const), a(frac_table, wp.float64),
        wp.float64(frac_e0), wp.float64(frac_de), int(nf), acc, counters]
    wp.synchronize()
    print(f"  - Mesh BVH and tables on the GPU in {time.perf_counter() - t0:.1f} s; "
          f"reactions {'on' if R.enabled else 'off'}"
          + (f"; deflection <= {em_max_deflection_per_step_deg} deg/step" if max_defl > 0 else "")
          + (f"; reaction probability <= {p_max:g}/step" if log_keep > 0 else ""))
    print(f"  - Pusher: {'drift-kick-drift' if dkd else 'kick-drift'}"
          + (f"; fine-step region {fine[1:4].tolist()} .. {fine[4:7].tolist()} m, step {fine[7]:g} m"
             if fine[0] > 0 else ""))

    total = int(prm["offsets"][-1])
    t1 = time.perf_counter()
    seed = engine_gpu.run_seed()                 # one 64-bit seed per run (np.random.seed works)
    start, chunk = 0, MIN_CHUNK
    with tqdm(total=total, desc="GPU EM particles", unit="p", unit_scale=True) as pbar:
        while start < total:
            count = min(chunk, total - start)
            tl = time.perf_counter()
            wp.launch(kern, dim=count, device=dev,
                      inputs=[scene.mesh.id, *static, wp.int64(start), count, wp.uint64(seed), *physics])
            wp.synchronize_device(dev)
            dt_l = time.perf_counter() - tl
            start += count
            pbar.update(count)
            # Size the next launch for ~TARGET_LAUNCH_S: grow by at most 2x, shrink at once.
            # Launch time per particle varies along the source list (slow sources,
            # e.g. ones aimed into the RID), so growth stays cautious.
            scale = TARGET_LAUNCH_S / max(dt_l, 1e-3)
            chunk = int(min(MAX_CHUNK, max(MIN_CHUNK, count * min(scale, 2.0))))
    elapsed = time.perf_counter() - t1
    hits, lost, off_table = (int(x) for x in counters.numpy())
    print(f"  - Traced {total:,} particles in {elapsed:.1f} s ({total / max(elapsed, 1e-9) / 1e6:.2f} M particles/s); "
          f"{hits:,} hit the geometry")
    if lost:
        print(f"  WARNING: {lost:,} of {total:,} particles were still in flight when EM_MAX_STEPS "
              f"({int(em_max_steps)}) ran out and deposited nothing.")

    if off_table:
        print(f"  WARNING: {off_table:,} hits had an energy outside the deposition-fraction table "
              f"({frac_e0:.4g} .. {frac_e0 + frac_de * (len(frac_table) - 1):.4g} eV) and used its edge value.")

    acc_np = acc.numpy().reshape(3, nf)

    def split(x):
        return [x[int(o):int(o) + int(c)].astype(np.float32) for o, c in zip(face_offsets, face_counts)]

    per_species = {q: split(acc_np[q + 1]) for q in (-1, 0, 1) if acc_np[q + 1].any()}
    total_acc = acc_np.sum(axis=0)
    final_power = split(total_acc)
    total_dep = float(total_acc.sum())
    print(f"Total power deposited: {total_dep:.2f} W")
    for q in sorted(per_species):
        sp = float(acc_np[q + 1].sum())
        print(f"  Species {({-1: 'H-', 0: 'H0', 1: 'H+'})[q]}: {sp:.2f} W ({100 * sp / total_dep if total_dep else 0:.1f}%)")

    if args["trajectory_export_enabled"]:
        _export_trajectories(scene_mesh, face_offsets, face_counts, particle_sources_list,
                             deposition_model, args)
    engine_used.record("em-gpu")
    return final_power, std_engine._empty_impact_data(num_objects), per_species


def _export_trajectories(scene_mesh, face_offsets, face_counts, sources, deposition_model, args):
    """~TRAJECTORY_EXPORT_MAX_PARTICLES tracks from a small separate sample.

    The kernel keeps no per-particle data, so the particles the standard engine
    would record (the first ones of each beam origin, in source order;
    engine_gpu.trajectory_sample_plan) are traced again by the standard EM
    engine itself, which writes trajectories.vtp. Their power is not added.
    """
    try:
        t0 = time.perf_counter()
        small = []
        for pos, n in engine_gpu.trajectory_sample_plan(sources, args["trajectory_export_max_particles"]):
            c = copy.copy(sources[pos])
            c.num_particles = n
            small.append(c)
        if not small:
            return
        kw = dict(args)
        kw["num_cpu_cores"] = 1
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            std_engine.run_simulation_em_track_then_bvh(scene_mesh, face_offsets, face_counts, small,
                                                        deposition_model, **kw)
        print(f"  - Trajectory export: tracks of {sum(c.num_particles for c in small):,} particles selected "
              f"as in the standard engine, traced by it ({time.perf_counter() - t0:.1f} s; "
              "not added to the deposited power)")
    except Exception as exc:  # never lose a finished run over the trajectory sample
        print(f"  - WARNING: trajectory export failed: {exc}")
