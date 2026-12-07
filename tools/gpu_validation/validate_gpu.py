# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""
Validate the new engines against results you already have.

Ray-mode configurations are rerun on the GPU engine ("GPU_RAY_TRACING").
EM-mode configurations are rerun on an optional EM engine when this version
has one: the GPU EM engine ("EM_GPU_ENGINE") if present and a GPU is usable,
otherwise the fast CPU EM engine ("EM_FAST_ENGINE"); --em-engine picks one.
For every configuration given, the beam files in its PARTICLE_SOURCE_DIR are
run again with the new engine (by default twice, A and B) with exactly the
same settings otherwise, into a separate validation folder. Your existing
results in DETAILED_OUTPUT_DIR are the reference and are never modified.

Two runs of the new engine give the Monte Carlo noise of the case itself: if
the new and the standard engine compute the same physics, new-vs-reference
differences are the same size as A-vs-B differences.

Usage (from the BeamOnTarget folder, in its Python environment):

    python tools/gpu_validation/validate_gpu.py CONFIGURATION/case1.json CONFIGURATION/case2.json
    python tools/gpu_validation/validate_gpu.py --configs-dir CONFIGURATION
    python tools/gpu_validation/validate_gpu.py CONFIGURATION/case1.json --cpu   # also re-time the CPU

Options:
    --runs N        new-engine runs per case (default 2; 1 skips the noise baseline)
    --cpu           also run the standard engine once (for a timing comparison; slow)
    --only NAME     only beam files whose name contains NAME (repeatable)
    --out DIR       where to write runs and the report (default GPU_VALIDATION_<date>)
    --dry-run       list what would run, run nothing
    --em-engine E   EM-mode configurations: gpu or fast (default: gpu if available, else fast)
    --em-gpu        same as --em-engine gpu
    --ref-dir DIR   reference results folder (default: the configuration's DETAILED_OUTPUT_DIR)

Report: <out>/report.md (readable) and <out>/report_objects.csv (every number).
"""
import argparse
import csv
import datetime as _dt
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HOT_FRACTION = 0.10       # cells above 10 % of the peak count as "hot"
MIN_SHARE = 1e-3          # judge only objects carrying >= 0.1 % of the beam power
# Allowed gap between an object's total and the reference, in %:
#   min( TOTAL_SIGMAS x sigma_cells ,  max(TOTAL_TOL, TOTAL_SIGMAS x |A - B|) ),  at least TOTAL_FLOOR.
# sigma_cells (from the A-B cell differences) is an upper bound on the run-to-run
# noise of the total: it is tight for sparsely hit objects and loose for objects
# that most particles of a beamlet hit, where the second term (1 %, or the actual
# A-B gap when that is larger) takes over.
TOTAL_SIGMAS = 4.0
TOTAL_TOL = 1.0
TOTAL_FLOOR = 0.05
RMS_RATIO_TOL = 1.3       # GPU-vs-ref cell scatter at most 1.3x the GPU-vs-GPU scatter
RMS_ABS_SLACK = 0.5       # ... plus 0.5 percentage point


# ---------------------------------------------------------------------------
# Config handling
# ---------------------------------------------------------------------------

def _resolved_config(config_path):
    """Load a config the way run_simulation does; return (raw dict, resolved values)."""
    with open(config_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    from beamontarget import config
    from beamontarget.workflows import run_simulation as rs
    config.apply_config(path=config_path)
    rs._resolve_config_relative_paths(config_path)
    return raw, {
        "PROJECT_FOLDER": config.PROJECT_FOLDER,
        "PARTICLE_SOURCE_DIR": config.PARTICLE_SOURCE_DIR,
        "DETAILED_OUTPUT_DIR": config.DETAILED_OUTPUT_DIR,
        "TRACKING_MODE": str(config.TRACKING_MODE).strip().lower(),
        "NUM_PARTICLES_PER_BEAMLET": config.NUM_PARTICLES_PER_BEAMLET,
    }


EM_ENGINE = None     # "gpu" or "fast": the optional EM engine under test (set in main)


def _write_variant(raw, resolved, out_dir, beam_dir, new_engine, path, overrides=None):
    cfg = dict(raw)
    cfg["PROJECT_FOLDER"] = resolved["PROJECT_FOLDER"]       # keep relative paths valid
    cfg["PARTICLE_SOURCE_DIR"] = beam_dir
    cfg["DETAILED_OUTPUT_DIR"] = out_dir
    cfg["GPU_RAY_TRACING"] = bool(new_engine)                 # used in ray mode
    cfg["EM_FAST_ENGINE"] = bool(new_engine) and EM_ENGINE == "fast"   # used in EM mode
    cfg["EM_GPU_ENGINE"] = bool(new_engine) and EM_ENGINE == "gpu"     # used in EM mode
    cfg["RUN_VISUALIZATION_AFTER_SIM"] = False              # no windows during validation
    # Not compared by this script, and the GPU engine does not record impacts
    # (it would run the CPU engine instead): switch both off, for every run.
    cfg["TRAJECTORY_EXPORT_ENABLED"] = False
    folders = {}
    for folder, settings in (cfg.get("GEOMETRY_FOLDERS") or {}).items():
        settings = dict(settings or {})
        settings["save_impact_data"] = False
        folders[folder] = settings
    if folders:
        cfg["GEOMETRY_FOLDERS"] = folders
    cfg.update(overrides or {})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def _run(config_path, log_path):
    cmd = [sys.executable, "-m", "beamontarget.workflows.run_simulation", "-i", config_path]
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                              env=dict(os.environ, PYTHONUNBUFFERED="1"))
    return proc.returncode, time.perf_counter() - t0


_ENGINE_NAMES = {"ray-gpu": "GPU", "ray-cpu": "CPU", "em-gpu": "GPU EM",
                 "em-fast": "fast EM (CPU)", "em-standard": "standard EM (CPU)"}


def _log_facts(log_path):
    """Engine that actually ran (from the TIMING line), fallback warnings, tracing time."""
    facts = {"path": "", "engine_s": None, "fallback": ""}
    try:
        text = open(log_path, encoding="utf-8", errors="replace").read()
    except OSError:
        return facts
    m = re.search(r"TIMING beam=\S+ engine=(\S+)", text)
    if m:
        facts["path"] = _ENGINE_NAMES.get(m.group(1), m.group(1))
    warnings = re.findall(r"WARNING: (.*)", text)
    if warnings:
        facts["fallback"] = "; ".join(w.strip() for w in warnings)
    m = re.findall(r"Traced [\d,]+ particles in ([\d.]+) s", text)
    if m:
        facts["engine_s"] = sum(float(x) for x in m)
    return facts


# ---------------------------------------------------------------------------
# Reading results
# ---------------------------------------------------------------------------

def _read_summary(run_dir, stem):
    path = os.path.join(run_dir, f"summary_{stem}.csv")
    if not os.path.isfile(path):
        return None
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["object_name"]] = (float(row["total_deposited_power_W"]),
                                       float(row["peak_power_density_W_m2"]))
    return out


def _read_cells(run_dir, object_name):
    """Per-triangle deposited power, from powerload_*.npy or results_*.vtp."""
    base = os.path.splitext(object_name)[0]
    npy = os.path.join(run_dir, f"powerload_{base}.npy")
    if os.path.isfile(npy):
        return np.load(npy).astype(np.float64)
    vtp = os.path.join(run_dir, f"results_{base}.vtp")
    if os.path.isfile(vtp):
        try:
            import pyvista as pv
            mesh = pv.read(vtp)
            if "Deposited_Power_W" in mesh.cell_data:
                return np.asarray(mesh.cell_data["Deposited_Power_W"], dtype=np.float64)
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def _rel(a, b):
    return (a / b - 1.0) if b else (0.0 if a == 0 else float("inf"))


def _cell_stats(cells):
    """cells: dict label -> array (same length). Returns hot-cell metrics in %."""
    arrays = [v for v in cells.values() if v is not None]
    if len(arrays) < 2 or len({len(a) for a in arrays}) != 1:
        return None
    mean = np.mean(arrays, axis=0)
    if mean.max() <= 0:
        return None
    hot = mean > HOT_FRACTION * mean.max()
    ref_mean = mean[hot]

    def rms(x, y):
        if cells.get(x) is None or cells.get(y) is None:
            return None
        return float(100 * np.sqrt(np.mean(((cells[x][hot] - cells[y][hot]) / ref_mean) ** 2)))

    def bias(x, y):
        if cells.get(x) is None or cells.get(y) is None:
            return None
        return float(100 * (cells[x][hot].sum() / cells[y][hot].sum() - 1))

    # Monte Carlo uncertainty of a difference between two runs' totals: each cell
    # is (close to) independent, so Var(A_tot - B_tot) = sum over cells of (A_c - B_c)^2.
    sigma_diff = None
    if cells.get("A") is not None and cells.get("B") is not None:
        tot = float(np.sum(mean))
        if tot > 0:
            sigma_diff = float(100 * np.sqrt(np.sum((cells["A"] - cells["B"]) ** 2)) / tot)
    return {"n_hot": int(hot.sum()), "sigma_diff": sigma_diff,
            "rms_A_ref": rms("A", "ref"), "rms_B_ref": rms("B", "ref"), "rms_A_B": rms("A", "B"),
            "rms_cpu_ref": rms("cpu", "ref"),
            "bias_A_ref": bias("A", "ref"), "bias_B_ref": bias("B", "ref"), "bias_A_B": bias("A", "B")}


def _verdict(row):
    if row["share"] < MIN_SHARE:
        return "-"
    notes = []
    ok = True
    cs = row.get("cells")
    sig = cs.get("sigma_diff") if cs else None
    ab = row.get("dtot_A_B")
    second = max(TOTAL_TOL, TOTAL_SIGMAS * abs(ab)) if ab is not None else TOTAL_TOL
    tol = min(TOTAL_SIGMAS * sig, second) if sig is not None else second
    tol = max(tol, TOTAL_FLOOR)
    row["total_tol_pct"] = tol
    for k in ("dtot_A_ref", "dtot_B_ref"):
        v = row.get(k)
        if v is not None and abs(v) > tol:
            ok = False
            notes.append(f"{k}={v:+.2f}% > {tol:.2f}%")
    if cs and cs.get("rms_A_B") is not None:
        limit = RMS_RATIO_TOL * cs["rms_A_B"] + RMS_ABS_SLACK
        for k in ("rms_A_ref", "rms_B_ref"):
            v = cs.get(k)
            if v is not None and v > limit:
                ok = False
                notes.append(f"{k}={v:.1f}% > {limit:.1f}%")
    return "PASS" if ok else "CHECK: " + "; ".join(notes)


def _fmt(v, spec="+.3f", unit=""):
    return "n/a" if v is None else f"{v:{spec}}{unit}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="*", help="configuration .json files whose results are the reference")
    ap.add_argument("--configs-dir", help="use every .json file in this folder")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reuse", action="store_true",
                    help="keep runs already in --out (only rerun missing ones) and rewrite the report")
    ap.add_argument("--ref-dir", help="folder holding the reference results (one sub-folder per beam file); "
                                      "default: the configuration's DETAILED_OUTPUT_DIR")
    ap.add_argument("--only-with-ref", action="store_true",
                    help="skip beam files that have no result folder in the reference folder")
    ap.add_argument("--em-gpu", action="store_true",
                    help="same as --em-engine gpu")
    ap.add_argument("--em-engine", choices=["gpu", "fast"], default=None,
                    help="EM-mode configurations: optional engine to validate")
    args = ap.parse_args(argv)
    global EM_ENGINE

    configs = list(args.configs)
    if args.configs_dir:
        configs += sorted(glob.glob(os.path.join(args.configs_dir, "*.json")))
    configs = [os.path.abspath(c) for c in configs]
    if not configs:
        ap.error("give at least one configuration file (or --configs-dir)")

    from beamontarget.engine import engine_gpu
    gpu_ok, gpu_desc = engine_gpu.gpu_status()
    try:
        from beamontarget.engine import em_fast
        fast_ok, fast_desc = em_fast.status()
    except ImportError:
        fast_ok, fast_desc = False, "no fast EM engine in this version"
    try:
        from beamontarget.engine import em_gpu  # noqa: F401
        gpu_em_ok, gpu_em_desc = gpu_ok, gpu_desc
    except ImportError:
        gpu_em_ok, gpu_em_desc = False, "no GPU EM engine in this version"
    EM_ENGINE = args.em_engine or ("gpu" if args.em_gpu else None)
    if EM_ENGINE is None:
        EM_ENGINE = "gpu" if gpu_em_ok else ("fast" if fast_ok else None)
    em_ok, em_desc = {"gpu": (gpu_em_ok, f"GPU EM engine ({gpu_em_desc})"),
                      "fast": (fast_ok, f"fast EM engine ({fast_desc})"),
                      None: (False, "no optional EM engine in this version")}[EM_ENGINE]
    print(f"GPU (ray mode): {gpu_desc}")
    print(f"EM mode: {em_desc}")
    desc = f"ray mode: {gpu_desc}; EM mode: {em_desc}"

    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = os.path.abspath(args.out or f"GPU_VALIDATION_{stamp}")
    labels = ["A", "B", "C", "D"][:max(1, min(args.runs, 4))]
    rows, case_rows = [], []

    for cfg_path in configs:
        case = os.path.splitext(os.path.basename(cfg_path))[0]
        try:
            raw, res = _resolved_config(cfg_path)
        except Exception as exc:
            print(f"\n[{case}] cannot read config: {exc}")
            case_rows.append({"case": case, "beam": "", "status": f"config error: {exc}"})
            continue
        mode = res["TRACKING_MODE"]
        if mode == "ray" and not gpu_ok:
            print(f"\n[{case}] skipped: ray mode needs the GPU engine ({gpu_desc})")
            case_rows.append({"case": case, "beam": "", "status": "skipped (GPU not usable)"})
            continue
        if mode != "ray" and not em_ok:
            print(f"\n[{case}] skipped: {em_desc} is not usable")
            case_rows.append({"case": case, "beam": "", "status": "skipped (EM engine not usable)"})
            continue
        new_label = "GPU" if mode == "ray" else ("GPU EM" if EM_ENGINE == "gpu" else "fast EM")
        beams = sorted(glob.glob(os.path.join(res["PARTICLE_SOURCE_DIR"], "*.bl")))
        beams = [b for b in beams if not args.only or any(s in os.path.basename(b) for s in args.only)]
        ref_root = os.path.abspath(args.ref_dir) if args.ref_dir else res["DETAILED_OUTPUT_DIR"]
        if args.only_with_ref:
            skipped = [b for b in beams if not os.path.isdir(os.path.join(ref_root, os.path.splitext(os.path.basename(b))[0]))]
            beams = [b for b in beams if b not in skipped]
            for b in skipped:
                print(f"   {os.path.splitext(os.path.basename(b))[0]}: no reference result, skipped")
            if not beams:
                print(f"   No beam file of this configuration has a result folder in {ref_root}: MISSING")
        print(f"\n[{case}] {len(beams)} beam file(s); reference results: {ref_root}")
        if args.dry_run:
            for b in beams:
                stem = os.path.splitext(os.path.basename(b))[0]
                have = os.path.isdir(os.path.join(ref_root, stem))
                print(f"   {stem}: reference {'found' if have else 'MISSING'}")
            continue

        case_dir = os.path.join(out_root, case)
        os.makedirs(case_dir, exist_ok=True)
        for beam in beams:
            stem = os.path.splitext(os.path.basename(beam))[0]
            ref_dir = os.path.join(ref_root, stem)
            # One beam file per run, so each run's time belongs to one beam.
            beam_dir = os.path.join(case_dir, "_beam_" + stem)
            os.makedirs(beam_dir, exist_ok=True)
            link = os.path.join(beam_dir, os.path.basename(beam))
            if not os.path.isfile(link):
                with open(beam, "rb") as src, open(link, "wb") as dst:
                    dst.write(src.read())

            run_dirs, times, facts = {}, {}, {}
            plan = [(lab, True) for lab in labels] + ([("cpu", False)] if args.cpu else [])
            for lab, gpu in plan:
                out_dir = os.path.join(case_dir, f"run_{lab}")
                cfg_tmp = os.path.join(case_dir, f"config_{lab}_{stem}.json")
                _write_variant(raw, res, out_dir, beam_dir, gpu, cfg_tmp)
                log = os.path.join(case_dir, f"log_{lab}_{stem}.txt")
                done_dir = os.path.join(out_dir, stem)
                if args.reuse and os.path.isfile(os.path.join(done_dir, f"summary_{stem}.csv")):
                    facts[lab] = _log_facts(log)
                    run_dirs[lab] = done_dir
                    tm = re.search(r"WALL_TIME_S=([\d.]+)", open(log, encoding="utf-8", errors="replace").read()) \
                        if os.path.isfile(log) else None
                    if tm:
                        times[lab] = float(tm.group(1))
                    print(f"   {stem}: run {lab} reused")
                    continue
                print(f"   {stem}: run {lab} ({new_label if gpu else 'standard engine'}) ...", end="", flush=True)
                code, secs = _run(cfg_tmp, log)
                with open(log, "a", encoding="utf-8") as lf:
                    lf.write(f"\nWALL_TIME_S={secs:.1f}\n")
                facts[lab] = _log_facts(log)
                status = "ok" if code == 0 else f"FAILED (exit {code}, see {log})"
                print(f" {secs / 60:.1f} min, {status}")
                if code == 0:
                    run_dirs[lab] = os.path.join(out_dir, stem)
                    times[lab] = secs

            ref_sum = _read_summary(ref_dir, stem)
            sums = {lab: _read_summary(d, stem) for lab, d in run_dirs.items()}
            gpu_labs = [l for l in labels if l in run_dirs]
            crow = {"case": case, "beam": stem,
                    "gpu_path": facts.get(labels[0], {}).get("path", ""),
                    "gpu_min": (np.mean([times[l] for l in gpu_labs if l in times]) / 60
                                if any(l in times for l in gpu_labs) else None),
                    "gpu_engine_s": facts.get(labels[0], {}).get("engine_s"),
                    "cpu_min": times["cpu"] / 60 if "cpu" in times else None}
            if ref_sum is None:
                crow["status"] = f"no reference summary in {ref_dir}"
                case_rows.append(crow)
                continue
            total_ref = sum(v[0] for v in ref_sum.values())
            worst, verdicts = 0.0, []
            for obj, (p_ref, peak_ref) in ref_sum.items():
                row = {"case": case, "beam": stem, "object": obj, "ref_W": p_ref,
                       "share": p_ref / total_ref if total_ref else 0.0, "peak_ref": peak_ref}
                for lab in labels + ["cpu"]:
                    s = sums.get(lab)
                    if s and obj in s:
                        row[f"{lab}_W"] = s[obj][0]
                        row[f"dtot_{lab}_ref"] = 100 * _rel(s[obj][0], p_ref)
                        row[f"dpeak_{lab}_ref"] = 100 * _rel(s[obj][1], peak_ref)
                if "A_W" in row and "B_W" in row:
                    row["dtot_A_B"] = 100 * _rel(row["A_W"], row["B_W"])
                cells = {"ref": _read_cells(ref_dir, obj)}
                for lab in labels + ["cpu"]:
                    if lab in run_dirs:
                        cells[lab] = _read_cells(run_dirs[lab], obj)
                row["cells"] = _cell_stats(cells)
                row["verdict"] = _verdict(row)
                if row["share"] >= MIN_SHARE and row.get("dtot_A_ref") is not None:
                    worst = max(worst, abs(row["dtot_A_ref"]))
                verdicts.append(row["verdict"])
                rows.append(row)
            judged = [v for v in verdicts if v != "-"]
            crow["total_ref_W"] = total_ref
            if "A" in sums and sums["A"]:
                crow["total_A_W"] = sum(v[0] for v in sums["A"].values())
            crow["worst_obj_pct"] = worst
            crow["status"] = ("PASS" if judged and all(v == "PASS" for v in judged)
                              else "CHECK" if judged else "no comparable objects")
            case_rows.append(crow)

    if args.dry_run:
        return 0
    os.makedirs(out_root, exist_ok=True)
    _write_reports(out_root, rows, case_rows, labels, args, desc)
    print(f"\nReport: {os.path.join(out_root, 'report.md')}")
    return 0


def _write_reports(out_root, rows, case_rows, labels, args, gpu_desc):
    keys = ["case", "beam", "object", "share", "ref_W"] + \
           [f"{l}_W" for l in labels + ["cpu"]] + \
           [f"dtot_{l}_ref" for l in labels + ["cpu"]] + ["dtot_A_B"] + \
           [f"dpeak_{l}_ref" for l in labels + ["cpu"]] + \
           ["total_tol_pct", "sigma_diff", "n_hot", "rms_A_ref", "rms_B_ref", "rms_A_B", "rms_cpu_ref",
            "bias_A_ref", "bias_B_ref", "bias_A_B", "verdict"]
    with open(os.path.join(out_root, "report_objects.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            flat = dict(r)
            flat.update(r.get("cells") or {})
            w.writerow(flat)

    L = []
    L.append("# New-engine validation report\n")
    L.append(f"- Date: {_dt.datetime.now():%Y-%m-%d %H:%M}")
    L.append(f"- Engines: {gpu_desc}")
    L.append(f"- New-engine runs per beam: {len(labels)} ({', '.join(labels)})" + ("; plus one standard-engine run" if args.cpu else ""))
    L.append(f"- Pass rule, for objects carrying >= {100 * MIN_SHARE:g} % of the beam power: total power within "
             f"the 'Allowed' gap = min({TOTAL_SIGMAS:g} x noise estimated from the A-vs-B cell differences, "
             f"max({TOTAL_TOL:g} %, {TOTAL_SIGMAS:g} x the A-vs-B gap of the total)), at least {TOTAL_FLOOR} %; "
             f"and cell-by-cell "
             f"scatter against the reference at most "
             f"{RMS_RATIO_TOL}x the scatter between two new-engine runs (+{RMS_ABS_SLACK} pt).")
    L.append("- The reference must come from the same configuration (same particles per beamlet, geometry, "
             "beam files). If the configuration was edited after the reference run, differences are expected.\n")
    L.append("## Summary\n")
    L.append("| Case | Beam | Engine used | New-engine time | Standard time | Total power ref | Total power new | Worst object | Result |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for c in case_rows:
        L.append("| {case} | {beam} | {path} | {g} | {cpu} | {tr} | {ta} | {w} | {st} |".format(
            case=c.get("case", ""), beam=c.get("beam", ""), path=c.get("gpu_path", ""),
            g=_fmt(c.get("gpu_min"), ".1f", " min"), cpu=_fmt(c.get("cpu_min"), ".1f", " min"),
            tr=_fmt(c.get("total_ref_W"), ".5e", " W"), ta=_fmt(c.get("total_A_W"), ".5e", " W"),
            w=_fmt(c.get("worst_obj_pct"), ".3f", " %"), st=c.get("status", "")))
    L.append("\nTimes are whole runs (geometry loading and file writing included). "
             "The pure tracing time is in each log ('Traced ... particles in ... s'). "
             "Standard time is only measured with --cpu.\n")
    by_beam = {}
    for r in rows:
        by_beam.setdefault((r["case"], r["beam"]), []).append(r)
    for (case, beam), rs in by_beam.items():
        L.append(f"## {case} / {beam}\n")
        L.append("| Object | Share | Total A vs ref | Total B vs ref | A vs B | Allowed | Hot-cell scatter A–ref | B–ref | A–B | Peak A vs ref | Result |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in sorted(rs, key=lambda x: -x["share"]):
            cs = r.get("cells") or {}
            L.append("| {o} | {s:.2%} | {a} | {b} | {ab} | {tol} | {ra} | {rb} | {rab} | {pk} | {v} |".format(
                o=r["object"], s=r["share"],
                a=_fmt(r.get("dtot_A_ref"), "+.3f", " %"), b=_fmt(r.get("dtot_B_ref"), "+.3f", " %"),
                ab=_fmt(r.get("dtot_A_B"), "+.3f", " %"),
                tol=("±" + _fmt(r.get("total_tol_pct"), ".2f", " %")) if r.get("total_tol_pct") is not None else "",
                ra=_fmt(cs.get("rms_A_ref"), ".1f", " %"), rb=_fmt(cs.get("rms_B_ref"), ".1f", " %"),
                rab=_fmt(cs.get("rms_A_B"), ".1f", " %"),
                pk=_fmt(r.get("dpeak_A_ref"), "+.1f", " %"), v=r["verdict"]))
        L.append("")
    L.append("Peak values are single cells and noisy; they are shown, not judged.\n")
    with open(os.path.join(out_root, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
