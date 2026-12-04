# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""
Benchmark the ray-mode engines on one of your scenarios: speed, agreement and noise.

Runs one beam file of a ray-mode configuration with:
  * the GPU engine                      ("GPU_RAY_TRACING": true)
  * the CPU engine on NUM_CPU_CORES     (multi-core)
  * optionally the CPU engine on 1 core (--single-core: how the official
    engine behaves, since it ignores NUM_CPU_CORES in ray mode)
at the configuration's particle count, plus any extra GPU particle counts
given with --gpu-particles. Every run writes into its own folder; your
configuration and results are never modified.

It reports, per run, the time of each phase (geometry, preparation, engine,
output) and the engine throughput; the speed-up of the GPU; the agreement
GPU vs CPU next to the noise between two GPU runs; and how the noise falls
when the GPU traces more particles.

Usage (from the BeamOnTarget folder, in its environment):
    python tools/gpu_validation/benchmark.py CONFIGURATION/ES_TEST_RUN.json
    python tools/gpu_validation/benchmark.py CONFIGURATION/ES_TEST_RUN.json --beam div5_tilt0_oribend0 \\
        --single-core --gpu-particles 4000000,10000000

Options:
    --beam TEXT            beam file whose name contains TEXT (default: the first one)
    --gpu-repeats N        GPU runs per particle count (default 2: gives the noise level)
    --cpu-repeats N        CPU runs (default 1)
    --single-core          also run the CPU engine on 1 core (slow: as long as an official-engine run)
    --gpu-particles LIST   extra particles-per-beamlet values for the GPU, comma separated
    --out DIR              output folder (default BENCHMARK_<date>)
"""
import argparse
import csv
import datetime as _dt
import glob
import json
import os
import platform
import re
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate_gpu import _resolved_config, _read_summary, _read_cells  # noqa: E402

HOT_FRACTION = 0.10


def _write_cfg(raw, res, beam_dir, out_dir, gpu, cores, particles, path):
    cfg = dict(raw)
    cfg["PROJECT_FOLDER"] = res["PROJECT_FOLDER"]
    cfg["PARTICLE_SOURCE_DIR"] = beam_dir
    cfg["DETAILED_OUTPUT_DIR"] = out_dir
    cfg["GPU_RAY_TRACING"] = bool(gpu)
    cfg["NUM_CPU_CORES"] = int(cores)
    cfg["NUM_PARTICLES_PER_BEAMLET"] = int(particles)
    cfg["RUN_VISUALIZATION_AFTER_SIM"] = False
    cfg["RUN_SMOOTHER_AFTER_SIM"] = False          # same work for every engine; not what is measured
    cfg["TRAJECTORY_EXPORT_ENABLED"] = False
    folders = {}
    for folder, settings in (cfg.get("GEOMETRY_FOLDERS") or {}).items():
        settings = dict(settings or {})
        settings["save_impact_data"] = False
        folders[folder] = settings
    if folders:
        cfg["GEOMETRY_FOLDERS"] = folders
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def _run(cfg_path, log_path):
    cmd = [sys.executable, "-m", "beamontarget.workflows.run_simulation", "-i", cfg_path]
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                              env=dict(os.environ, PYTHONUNBUFFERED="1"))
    return proc.returncode, time.perf_counter() - t0


def _timing(log_path):
    text = open(log_path, encoding="utf-8", errors="replace").read()
    out = {}
    m = re.search(r"TIMING geometry_load_s=([\d.]+)", text)
    if m:
        out["geometry_s"] = float(m.group(1))
    m = re.search(r"TIMING beam=\S+ (.*)", text)
    if m:
        for key, val in re.findall(r"(\w+)=([\w.\-]+)", m.group(1)):
            key = "engine_label" if key == "engine" else key   # keep the benchmark's own label
            try:
                out[key] = float(val)
            except ValueError:
                out[key] = val
    out["hybrid"] = "Hybrid path" in text
    out["gpu_fallback"] = "GPU ray tracing unavailable" in text
    return out


def _gpu_name():
    try:
        from beamontarget.engine import engine_gpu
        ok, desc = engine_gpu.gpu_status()
        return desc if ok else f"not usable ({desc})"
    except Exception as exc:
        return f"not usable ({exc})"


def _cpu_name():
    name = platform.processor() or platform.machine()
    return f"{name}, {os.cpu_count()} logical cores"


def _scatter(a, b):
    """Hot-cell RMS difference (%) and total difference (%) between two runs."""
    if a is None or b is None or len(a) != len(b):
        return None, None
    mean = 0.5 * (a + b)
    if mean.max() <= 0:
        return None, None
    hot = mean > HOT_FRACTION * mean.max()
    rms = float(100 * np.sqrt(np.mean(((a[hot] - b[hot]) / mean[hot]) ** 2)))
    tot = float(100 * (a.sum() / b.sum() - 1)) if b.sum() > 0 else None
    return rms, tot


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--beam", default="")
    ap.add_argument("--gpu-repeats", type=int, default=2)
    ap.add_argument("--cpu-repeats", type=int, default=1)
    ap.add_argument("--single-core", action="store_true")
    ap.add_argument("--gpu-particles", default="")
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    cfg_path = os.path.abspath(args.config)
    raw, res = _resolved_config(cfg_path)
    if res["TRACKING_MODE"] != "ray":
        print("This benchmark covers ray mode; the configuration is in "
              f"'{res['TRACKING_MODE']}' mode.")
        return 2
    beams = sorted(glob.glob(os.path.join(res["PARTICLE_SOURCE_DIR"], "*.bl")))
    beams = [b for b in beams if args.beam in os.path.basename(b)]
    if not beams:
        print(f"No beam file matching '{args.beam}' in {res['PARTICLE_SOURCE_DIR']}")
        return 2
    beam = beams[0]
    stem = os.path.splitext(os.path.basename(beam))[0]
    base_particles = int(res["NUM_PARTICLES_PER_BEAMLET"])
    cfg_cores = int(raw.get("NUM_CPU_CORES", -1))
    cpu_cores = os.cpu_count() if cfg_cores == -1 else max(1, cfg_cores)
    extra = [int(float(x)) for x in args.gpu_particles.split(",") if x.strip()]

    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = os.path.abspath(args.out or f"BENCHMARK_{stamp}")
    beam_dir = os.path.join(out_root, "_beam")
    os.makedirs(beam_dir, exist_ok=True)
    with open(beam, "rb") as s, open(os.path.join(beam_dir, os.path.basename(beam)), "wb") as d:
        d.write(s.read())

    plan = []
    for p in [base_particles] + [x for x in extra if x != base_particles]:
        for r in range(1, max(1, args.gpu_repeats) + 1):
            plan.append(("GPU", True, 0, p, r))
    for r in range(1, max(1, args.cpu_repeats) + 1):
        plan.append((f"CPU {cpu_cores} cores", False, cpu_cores, base_particles, r))
    if args.single_core and cpu_cores != 1:
        plan.append(("CPU 1 core", False, 1, base_particles, 1))

    gpu_desc, cpu_desc = _gpu_name(), _cpu_name()
    print(f"Benchmark of '{stem}' from {os.path.basename(cfg_path)}")
    print(f"  GPU: {gpu_desc}\n  CPU: {cpu_desc}\n  {len(plan)} runs -> {out_root}\n")

    rows = []
    for engine, gpu, cores, particles, rep in plan:
        tag = f"{'gpu' if gpu else f'cpu{cores}'}_{particles}_r{rep}"
        out_dir = os.path.join(out_root, tag)
        cfg_tmp = os.path.join(out_root, f"config_{tag}.json")
        log = os.path.join(out_root, f"log_{tag}.txt")
        _write_cfg(raw, res, beam_dir, out_dir, gpu, cores if not gpu else cpu_cores, particles, cfg_tmp)
        print(f"  {engine:>14s}, {particles:>10,} particles/beamlet, run {rep} ...", end="", flush=True)
        code, wall = _run(cfg_tmp, log)
        t = _timing(log)
        row = {"engine": engine, "gpu": gpu, "cores": cores if not gpu else 0, "particles_per_beamlet": particles,
               "repeat": rep, "wall_s": wall, "ok": code == 0, "run_dir": os.path.join(out_dir, stem), **t}
        rows.append(row)
        note = " (GPU NOT USED)" if t.get("gpu_fallback") else (" (hybrid path)" if t.get("hybrid") else "")
        print(f" engine {t.get('engine_s', float('nan')):.1f} s, whole run {wall:.0f} s{note}"
              if code == 0 else f" FAILED, see {log}")

    _report(out_root, rows, stem, os.path.basename(cfg_path), gpu_desc, cpu_desc, base_particles)
    print(f"\nReport: {os.path.join(out_root, 'benchmark.md')}")
    return 0


def _report(out_root, rows, stem, cfg_name, gpu_desc, cpu_desc, base_particles):
    ok = [r for r in rows if r["ok"]]
    keys = ["engine", "cores", "particles_per_beamlet", "repeat", "particles", "geometry_s", "prepare_s",
            "engine_s", "output_s", "total_s", "wall_s", "engine_Mparticles_per_s", "hybrid", "gpu_fallback"]
    with open(os.path.join(out_root, "benchmark_runs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def avg(sel, key):
        vals = [r[key] for r in sel if isinstance(r.get(key), (int, float))]
        return float(np.mean(vals)) if vals else None

    groups = {}
    for r in ok:
        groups.setdefault((r["engine"], r["particles_per_beamlet"]), []).append(r)

    L = [f"# BeamOnTarget engine benchmark\n",
         f"- Date: {_dt.datetime.now():%Y-%m-%d %H:%M}",
         f"- Case: `{cfg_name}`, beam file `{stem}`",
         f"- GPU: {gpu_desc}",
         f"- CPU: {cpu_desc}",
         "- Trajectory export, impact records and smoothing switched off in every run (same work for all engines).",
         "- Times are means over repeats. Whole run = from Python start to the last file written.\n",
         "## Speed\n",
         "| Engine | Particles / beamlet | Particles | Geometry load | Preparation | Engine | Output files | Whole run | Engine speed |",
         "|---|---|---|---|---|---|---|---|---|"]

    def fmt(v, unit=" s", spec=".1f"):
        return "n/a" if v is None else f"{v:{spec}}{unit}"

    for (eng, ppb), sel in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        L.append(f"| {eng} | {ppb:,} | {int(avg(sel, 'particles') or 0):,} | {fmt(avg(sel, 'geometry_s'))} | "
                 f"{fmt(avg(sel, 'prepare_s'))} | {fmt(avg(sel, 'engine_s'))} | {fmt(avg(sel, 'output_s'))} | "
                 f"{fmt(avg(sel, 'wall_s'))} | {fmt(avg(sel, 'engine_Mparticles_per_s'), ' M/s', '.2f')} |")

    base = {eng: sel for (eng, ppb), sel in groups.items() if ppb == base_particles}
    gpu = base.get("GPU")
    L.append("\n## Speed-up of the GPU (same particle count)\n")
    L.append("| Compared with | Engine time | Whole run |")
    L.append("|---|---|---|")
    for eng, sel in base.items():
        if eng == "GPU" or not gpu:
            continue
        e = (avg(sel, "engine_s") or 0) / max(avg(gpu, "engine_s") or 1e-9, 1e-9)
        w = (avg(sel, "wall_s") or 0) / max(avg(gpu, "wall_s") or 1e-9, 1e-9)
        def fx(r):
            return f"{r:,.1f}x faster" if r >= 1 else f"{1 / r:,.1f}x slower"
        L.append(f"| {eng} | {fx(e)} | {fx(w)} |")

    # Agreement and noise
    if gpu:
        objs = None
        ref_summary = _read_summary(gpu[0]["run_dir"], stem)
        if ref_summary:
            total = sum(v[0] for v in ref_summary.values())
            objs = sorted(ref_summary, key=lambda o: -ref_summary[o][0])
            objs = [o for o in objs if ref_summary[o][0] >= 1e-3 * total]
        if objs:
            L.append("\n## Agreement GPU vs CPU, next to the noise between two GPU runs\n")
            L.append("Hot cells = cells above 10 % of the object's peak. If both engines compute the same physics, "
                     "the GPU–CPU column matches the GPU–GPU column.\n")
            L.append("| Object | Share | Total GPU–GPU | Total GPU–CPU | Hot-cell scatter GPU–GPU | Hot-cell scatter GPU–CPU |")
            L.append("|---|---|---|---|---|---|")
            cpu_sel = next((sel for eng, sel in base.items() if eng != "GPU"), None)
            for o in objs:
                share = ref_summary[o][0] / total
                g1 = _read_cells(gpu[0]["run_dir"], o)
                g2 = _read_cells(gpu[1]["run_dir"], o) if len(gpu) > 1 else None
                c1 = _read_cells(cpu_sel[0]["run_dir"], o) if cpu_sel else None
                s_gg, t_gg = _scatter(g1, g2)
                s_gc, t_gc = _scatter(g1, c1)
                if t_gg is None:
                    sg2 = _read_summary(gpu[1]["run_dir"], stem) if len(gpu) > 1 else None
                    t_gg = 100 * (ref_summary[o][0] / sg2[o][0] - 1) if sg2 and o in sg2 and sg2[o][0] else None
                if t_gc is None and cpu_sel:
                    sc = _read_summary(cpu_sel[0]["run_dir"], stem)
                    t_gc = 100 * (ref_summary[o][0] / sc[o][0] - 1) if sc and o in sc and sc[o][0] else None
                L.append(f"| {o} | {share:.2%} | {fmt(t_gg, ' %', '+.3f')} | {fmt(t_gc, ' %', '+.3f')} | "
                         f"{fmt(s_gg, ' %', '.2f')} | {fmt(s_gc, ' %', '.2f')} |")

            # Noise vs particle count (GPU)
            counts = sorted({ppb for (eng, ppb) in groups if eng == "GPU"})
            if len(counts) > 1:
                L.append("\n## Noise against particle count (GPU)\n")
                L.append("Hot-cell scatter between two GPU runs, per object: the statistical noise on the "
                         "power-density map. It should fall as 1/sqrt(particles).\n")
                L.append("| Particles / beamlet | Engine time | " + " | ".join(objs) + " |")
                L.append("|---|---|" + "---|" * len(objs))
                for ppb in counts:
                    sel = groups[("GPU", ppb)]
                    cells = []
                    for o in objs:
                        a = _read_cells(sel[0]["run_dir"], o)
                        b = _read_cells(sel[1]["run_dir"], o) if len(sel) > 1 else None
                        cells.append(fmt(_scatter(a, b)[0], " %", ".2f"))
                    L.append(f"| {ppb:,} | {fmt(avg(sel, 'engine_s'))} | " + " | ".join(cells) + " |")

    cpu_base = [sel for eng, sel in base.items() if eng != "GPU"]
    if gpu and cpu_base:
        slow = max(cpu_base, key=lambda sel: avg(sel, "engine_s") or 0)
        t_cpu, r_gpu = avg(slow, "engine_s"), avg(gpu, "engine_Mparticles_per_s")
        if t_cpu and r_gpu:
            n_equal = t_cpu * r_gpu * 1e6
            n_base = avg(gpu, "particles") or 1
            L.append("\n## Same time, more particles\n")
            if n_equal > 1.5 * n_base:
                L.append(f"In the {t_cpu:.0f} s the {slow[0]['engine']} engine needs for {int(n_base):,} particles, "
                         f"the GPU traces about {n_equal:,.0f}: {n_equal / n_base:,.0f}x more, for about "
                         f"{np.sqrt(n_equal / n_base):,.1f}x less statistical noise "
                         "(the noise falls as 1/sqrt(particles); see the table above).")
            else:
                L.append(f"The GPU is not faster than the {slow[0]['engine']} engine here; check the GPU line above "
                         "and the logs for 'Hybrid path' or 'GPU ray tracing unavailable'.")
    with open(os.path.join(out_root, "benchmark.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
