# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""
Step-length study for one EM-mode case: how far are the results from a
converged answer, and how fast can a run be while staying close to it?

One beam file of the configuration is run several times with different
integrator settings, into a separate study folder. Nothing in your existing
results is touched.

    ref A, ref B   drift-kick-drift pusher, small fixed step (default: the
                   configured step / 4, at most 0.025 m). Two runs: their
                   difference is the Monte Carlo noise.
    current        your configuration as it is.
    dkd            your step length, drift-kick-drift pusher.
    dkd+fine       drift-kick-drift, coarse step (default 0.5 m) everywhere,
                   fine step (default 0.05 m) in a box around the RID field
                   (taken from the rid_ey field; give --fine-min/--fine-max
                   for another region).

Usage (from the BeamOnTarget folder, in its Python environment):

    python tools/gpu_validation/em_step_study.py CONFIGURATION/case.json
    python tools/gpu_validation/em_step_study.py CONFIGURATION/case.json --beam BL_A --engine standard

Options:
    --beam TEXT        beam file whose name contains TEXT (default: the first one)
    --engine E         gpu (default when usable), fast (if this version has it) or standard
    --particles N      override NUM_PARTICLES_PER_BEAMLET for every run
    --ref-step S       reference step [m]
    --coarse-step S    coarse step for dkd+fine [m] (default 0.5)
    --fine-step S      fine step for dkd+fine [m] (default 0.05)
    --fine-min X Y Z / --fine-max X Y Z   fine-step box [m]
    --out DIR          study folder (default EM_STEP_STUDY_<date>)
    --reuse            keep finished runs in --out, rerun only missing ones

Report: <out>/report.md and <out>/report_objects.csv.
"""
import argparse
import csv
import datetime as _dt
import glob
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validate_gpu as vg  # noqa: E402  (same folder)

MIN_SHARE = 0.01          # objects carrying >= 1 % of the power are listed as "main objects"


def _fine_box_from_field(external_field_cfg, bb_min, bb_max, margin=0.2):
    """Box around every rid_ey component: x range +- margin, y/z of the EM bounding box."""
    from beamontarget.engine.em_tables import field_tables
    try:
        F = field_tables(external_field_cfg)
    except Exception:
        return None
    xs = [(F.rid[c, 1], F.rid[c, 2]) for c in range(6) if int(F.modes[c]) == 3]
    if not xs:
        return None
    x0 = min(a for a, _ in xs) - margin
    x1 = max(b for _, b in xs) + margin
    lo = [x0, -1e3, -1e3]
    hi = [x1, 1e3, 1e3]
    if bb_min is not None and bb_max is not None:
        lo[1:] = [float(min(bb_min[i], bb_max[i])) for i in (1, 2)]
        hi[1:] = [float(max(bb_min[i], bb_max[i])) for i in (1, 2)]
    return lo, hi


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--beam", default="")
    ap.add_argument("--engine", choices=["gpu", "fast", "standard"], default=None)
    ap.add_argument("--particles", type=int, default=None)
    ap.add_argument("--ref-step", type=float, default=None)
    ap.add_argument("--coarse-step", type=float, default=0.5)
    ap.add_argument("--fine-step", type=float, default=0.05)
    ap.add_argument("--fine-min", type=float, nargs=3, default=None)
    ap.add_argument("--fine-max", type=float, nargs=3, default=None)
    ap.add_argument("--out")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args(argv)

    cfg_path = os.path.abspath(args.config)
    raw, res = vg._resolved_config(cfg_path)
    from beamontarget import config
    if res["TRACKING_MODE"] == "ray":
        sys.exit("This study is for EM-mode configurations (TRACKING_MODE em_track_then_bvh).")
    from beamontarget.engine import engine_gpu
    try:
        from beamontarget.engine import em_gpu  # noqa: F401
        gpu_ok, gpu_desc = engine_gpu.gpu_status()
    except ImportError:
        gpu_ok, gpu_desc = False, "no GPU EM engine in this version"
    try:
        from beamontarget.engine import em_fast
        fast_ok, fast_desc = em_fast.status()
    except ImportError:
        fast_ok, fast_desc = False, "no fast EM engine in this version"
    engine = args.engine or ("gpu" if gpu_ok else "standard")
    if engine == "gpu" and not gpu_ok:
        sys.exit(f"--engine gpu: {gpu_desc}")
    if engine == "fast" and not fast_ok:
        sys.exit(f"--engine fast: {fast_desc}")
    print(f"Engine: {engine}" + {"gpu": f" ({gpu_desc})", "fast": f" ({fast_desc})"}.get(engine, ""))

    step = float(config.EM_STEP_LENGTH_M)
    max_steps = int(config.EM_MAX_STEPS)
    ref_step = args.ref_step or min(step / 4.0, 0.025)
    if args.fine_min and args.fine_max:
        fine_box = (list(args.fine_min), list(args.fine_max))
    else:
        fine_box = _fine_box_from_field(config.EXTERNAL_FIELD, config.EM_BOUNDING_BOX_MIN_CORNER_M,
                                        config.EM_BOUNDING_BOX_MAX_CORNER_M)

    beams = sorted(glob.glob(os.path.join(res["PARTICLE_SOURCE_DIR"], "*.bl")))
    beams = [b for b in beams if args.beam in os.path.basename(b)]
    if not beams:
        sys.exit(f"No beam file matching '{args.beam}' in {res['PARTICLE_SOURCE_DIR']}")
    beam = beams[0]
    stem = os.path.splitext(os.path.basename(beam))[0]

    common = {"EM_FAST_ENGINE": engine == "fast", "EM_GPU_ENGINE": engine == "gpu",
              "EM_MAX_DEFLECTION_PER_STEP_DEG": 0, "EM_MAX_REACTION_PROB_PER_STEP": 0}
    if args.particles:
        common["NUM_PARTICLES_PER_BEAMLET"] = int(args.particles)

    def steps_for(s):
        return int(math.ceil(max_steps * step / s * 1.05))

    variants = [
        ("ref A", dict(EM_PUSHER="dkd", EM_STEP_LENGTH_M=ref_step, EM_MAX_STEPS=steps_for(ref_step),
                       EM_FINE_STEP_LENGTH_M=0)),
        ("ref B", dict(EM_PUSHER="dkd", EM_STEP_LENGTH_M=ref_step, EM_MAX_STEPS=steps_for(ref_step),
                       EM_FINE_STEP_LENGTH_M=0)),
        ("current", {}),
        ("dkd", dict(EM_PUSHER="dkd")),
    ]
    if fine_box:
        variants.append(("dkd+fine", dict(EM_PUSHER="dkd", EM_STEP_LENGTH_M=args.coarse_step,
                                          EM_MAX_STEPS=max(max_steps, steps_for(args.fine_step) // 4),
                                          EM_FINE_REGION_MIN_CORNER_M=fine_box[0],
                                          EM_FINE_REGION_MAX_CORNER_M=fine_box[1],
                                          EM_FINE_STEP_LENGTH_M=args.fine_step)))
    else:
        print("No rid_ey field found and no --fine-min/--fine-max: the dkd+fine variant is skipped.")

    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = os.path.abspath(args.out or f"EM_STEP_STUDY_{stamp}")
    os.makedirs(out_root, exist_ok=True)
    beam_dir = os.path.join(out_root, "_beam")
    os.makedirs(beam_dir, exist_ok=True)
    with open(beam, "rb") as src, open(os.path.join(beam_dir, os.path.basename(beam)), "wb") as dst:
        dst.write(src.read())

    results = {}
    for name, over in variants:
        tag = name.replace(" ", "_").replace("+", "_")
        out_dir = os.path.join(out_root, f"run_{tag}")
        cfg_tmp = os.path.join(out_root, f"config_{tag}.json")
        log = os.path.join(out_root, f"log_{tag}.txt")
        settings = dict(common)
        if name == "current":
            settings = {k: v for k, v in common.items()
                        if k not in ("EM_MAX_DEFLECTION_PER_STEP_DEG", "EM_MAX_REACTION_PROB_PER_STEP")}
        settings.update(over)
        vg._write_variant(raw, res, out_dir, beam_dir, True, cfg_tmp, overrides=settings)
        run_dir = os.path.join(out_dir, stem)
        secs = None
        if args.reuse and os.path.isfile(os.path.join(run_dir, f"summary_{stem}.csv")) and os.path.isfile(log):
            m = re.search(r"WALL_TIME_S=([\d.]+)", open(log, encoding="utf-8", errors="replace").read())
            secs = float(m.group(1)) if m else None
            print(f"{name}: reused")
        else:
            print(f"{name}: running ...", end="", flush=True)
            code, secs = vg._run(cfg_tmp, log)
            with open(log, "a", encoding="utf-8") as lf:
                lf.write(f"\nWALL_TIME_S={secs:.1f}\n")
            print(f" {secs / 60:.1f} min" + ("" if code == 0 else f", FAILED (see {log})"))
            if code != 0:
                continue
        summ = vg._read_summary(run_dir, stem)
        if summ:
            results[name] = {"sum": summ, "secs": secs, "facts": vg._log_facts(log), "settings": over}

    if "ref A" not in results:
        sys.exit("The reference run failed; nothing to compare.")
    objs = list(results["ref A"]["sum"])
    ref_runs = [results[r]["sum"] for r in ("ref A", "ref B") if r in results]
    ref = {o: float(np.mean([s[o][0] for s in ref_runs if o in s])) for o in objs}
    total_ref = sum(ref.values())
    main_objs = [o for o in objs if total_ref and ref[o] >= MIN_SHARE * total_ref]

    def compare(summ):
        p = np.array([summ.get(o, (0.0, 0.0))[0] for o in objs])
        r = np.array([ref[o] for o in objs])
        rms = 100 * math.sqrt(float(np.sum((p - r) ** 2)) / max(float(np.sum(r ** 2)), 1e-300))
        dev = {o: 100 * vg._rel(summ.get(o, (0.0, 0.0))[0], ref[o]) for o in objs}
        worst = max((abs(dev[o]) for o in main_objs), default=0.0)
        return rms, worst, dev

    noise = None
    if "ref B" in results:
        a = results["ref A"]["sum"]; b = results["ref B"]["sum"]
        pa = np.array([a[o][0] for o in objs]); pb = np.array([b.get(o, (0, 0))[0] for o in objs])
        # each ref run vs their mean: half the A-B gap; a single run vs the mean of two
        # carries about 1.2x the noise of one run.
        noise = 100 * math.sqrt(float(np.sum((pa - pb) ** 2)) / max(float(np.sum(((pa + pb) / 2) ** 2)), 1e-300))

    lines = [f"# EM step-length study: {os.path.basename(cfg_path)}, beam {stem}", "",
             f"- Engine: {engine}; reference: drift-kick-drift, fixed step {ref_step:g} m (mean of ref A and B)",
             f"- Configured: EM_STEP_LENGTH_M {step:g} m, EM_PUSHER {getattr(config, 'EM_PUSHER', 'kd')}",
             f"- Fine-step box: {fine_box[0]} .. {fine_box[1]} m" if fine_box else "- Fine-step box: none",
             f"- Noise: ref A vs ref B differ by {noise:.2f} % (power-weighted RMS over objects)"
             if noise is not None else "- Noise: unknown (ref B missing)",
             "", "Deviation from the reference. RMS: power-weighted over all objects. "
             f"Worst: largest |deviation| among objects with at least {100 * MIN_SHARE:g} % of the power.",
             "A variant is as good as the reference when its RMS is close to the noise line.", "",
             "| run | settings | wall time | RMS dev | worst main object |", "|---|---|---|---|---|"]
    csv_rows = []
    for name, r in results.items():
        rms, worst, dev = compare(r["sum"])
        st = ", ".join(f"{k.replace('EM_', '').lower()}={v}" for k, v in r["settings"].items()
                       if k not in ("EM_MAX_STEPS", "EM_FINE_REGION_MIN_CORNER_M", "EM_FINE_REGION_MAX_CORNER_M"))
        lines.append(f"| {name} | {st or 'as configured'} | "
                     f"{(r['secs'] or 0) / 60:.1f} min | {rms:.2f} % | {worst:.2f} % |")
        for o in objs:
            csv_rows.append({"run": name, "object": o, "power_W": r["sum"][o][0] if o in r["sum"] else "",
                             "ref_W": ref[o], "dev_pct": dev[o]})
    lines += ["", "## Main objects, deviation from the reference [%]", "",
              "| object | ref [W] | " + " | ".join(results) + " |",
              "|---|---|" + "---|" * len(results)]
    for o in main_objs:
        cells = []
        for name, r in results.items():
            cells.append(f"{compare(r['sum'])[2][o]:+.2f}")
        lines.append(f"| {o} | {ref[o]:.4g} | " + " | ".join(cells) + " |")
    with open(os.path.join(out_root, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out_root, "report_objects.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "object", "power_W", "ref_W", "dev_pct"])
        w.writeheader()
        w.writerows(csv_rows)
    print("\n".join(lines))
    print(f"\nReport: {os.path.join(out_root, 'report.md')}")


if __name__ == "__main__":
    main()
