# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
# config.py
"""
Configuration loader for the particle simulation.

Reads parameters from config.json and exposes them as module-level variables
so that all existing code (engine.py, run_simulation.py, output.py, etc.)
continues to work with ``from beamontarget import config; config.NUM_CPU_CORES``.

The JSON file can be edited by hand or via the GUI (sim_gui.py).
"""
import json
import math
import os
import sys
import numpy as np
from beamontarget.paths import get_project_root

# ---------------------------------------------------------------------------
# Path to the JSON configuration file (kept at repository root)
# ---------------------------------------------------------------------------
_CONFIG_DIR = str(get_project_root())
_CONFIG_FILE = os.path.join(_CONFIG_DIR, "config.json")

# ---------------------------------------------------------------------------
# Load / Save helpers
# ---------------------------------------------------------------------------

def _load_json(path=None):
    """Read the JSON config and return a plain dict."""
    path = path or _CONFIG_FILE
    with open(path, "r") as f:
        return json.load(f)


def load_config(path=None):
    """Read the JSON config and return a plain dict (public alias for _load_json)."""
    return _load_json(path)


def apply_config(path=None, data=None):
    """Apply config values to module-level globals from a path or dict."""
    if data is None:
        data = _load_json(path)
    _apply(data)


def save_config(data=None, path=None):
    """Write the current (or given) config dict back to JSON."""
    path = path or _CONFIG_FILE
    if data is None:
        data = _build_dict()
    with open(path, "w") as f:
        json.dump(data, f, indent=4)
    # After saving, reload so module-level vars reflect the change
    _apply(data)


def _build_dict():
    """Snapshot the current module-level variables into a dict."""
    return {
        "PROJECT_FOLDER": PROJECT_FOLDER,
        "NUM_CPU_CORES": NUM_CPU_CORES,
        "ENABLE_DIAGNOSTIC_SURFACES": ENABLE_DIAGNOSTIC_SURFACES,
        "GEOMETRY_CACHE_DIR": GEOMETRY_CACHE_DIR,
        "GEOMETRY_FOLDERS": GEOMETRY_FOLDERS,
        "PARTICLE_SOURCE_DIR": PARTICLE_SOURCE_DIR,
        "NUM_PARTICLES_PER_BEAMLET": NUM_PARTICLES_PER_BEAMLET,
        "BEAMLET_RADIUS_M": _BEAMLET_RADIUS_M,
        "PARTICLE_BATCH_SIZE": PARTICLE_BATCH_SIZE,
        "TRACKING_MODE": TRACKING_MODE,
        "GPU_RAY_TRACING": GPU_RAY_TRACING,
        "EM_FAST_ENGINE": EM_FAST_ENGINE,
        "EM_GPU_ENGINE": EM_GPU_ENGINE,
        "EM_STEP_LENGTH_M": EM_STEP_LENGTH_M,
        "EM_MAX_STEPS": EM_MAX_STEPS,
        "EM_MAX_DISTANCE_M": EM_MAX_DISTANCE_M,
        "EM_MIN_ENERGY_EV": EM_MIN_ENERGY_EV,
        "EM_BOUNDING_BOX_MIN_CORNER_M": EM_BOUNDING_BOX_MIN_CORNER_M,
        "EM_BOUNDING_BOX_MAX_CORNER_M": EM_BOUNDING_BOX_MAX_CORNER_M,
        "EM_BVH_CHECKPOINT_DISTANCE_M": EM_BVH_CHECKPOINT_DISTANCE_M,
        "EM_MIN_STEPS_PER_GYRO_ORBIT": EM_MIN_STEPS_PER_GYRO_ORBIT,
        "EM_MAX_DEFLECTION_PER_STEP_DEG": EM_MAX_DEFLECTION_PER_STEP_DEG,
        "EM_MAX_REACTION_PROB_PER_STEP": EM_MAX_REACTION_PROB_PER_STEP,
        "EM_PUSHER": EM_PUSHER,
        "EM_FINE_REGION_MIN_CORNER_M": EM_FINE_REGION_MIN_CORNER_M,
        "EM_FINE_REGION_MAX_CORNER_M": EM_FINE_REGION_MAX_CORNER_M,
        "EM_FINE_STEP_LENGTH_M": EM_FINE_STEP_LENGTH_M,
        "V_RID_V": V_RID_V,
        "DENSITY_DIRECTION": DENSITY_DIRECTION,
        "EXTERNAL_FIELD": EXTERNAL_FIELD,
        "REACTION_MODEL": REACTION_MODEL,
        "DEPOSITION_FRACTION": _DEPOSITION_FRACTION,
        "SAVE_PARAVIEW_FILES": SAVE_PARAVIEW_FILES,
        "DETAILED_OUTPUT_DIR": DETAILED_OUTPUT_DIR,
        "ENABLE_VISUALIZATION": ENABLE_VISUALIZATION,
        "SAVE_BINARY_POWERLOADS": SAVE_BINARY_POWERLOADS,
        "SAVE_CSV_REPORTS": SAVE_CSV_REPORTS,
        "RUN_VISUALIZATION_AFTER_SIM": RUN_VISUALIZATION_AFTER_SIM,
        "VISUALIZE_ALL_RAYS": VISUALIZE_ALL_RAYS,
        "SUMMARY_CSV_FILENAME": SUMMARY_CSV_FILENAME,
        "NUM_RAYS_TO_SHOW_IN_PLOT": NUM_RAYS_TO_SHOW_IN_PLOT,
        "RUN_SMOOTHER_AFTER_SIM": RUN_SMOOTHER_AFTER_SIM,
        "SMOOTHING_RADIUS": SMOOTHING_RADIUS,
        "SMOOTHING_MAX_CELL_AREA": SMOOTHING_MAX_CELL_AREA,
        "SMOOTHING_NORMAL_THRESHOLD_DEG": SMOOTHING_NORMAL_THRESHOLD_DEG,
        "SMOOTHING_METHOD": SMOOTHING_METHOD,
        "SMOOTHING_TARGET_REL_ERROR": SMOOTHING_TARGET_REL_ERROR,
        "SMOOTHING_MAX_BANDWIDTH_M": SMOOTHING_MAX_BANDWIDTH_M,
        "TRAJECTORY_EXPORT_ENABLED": TRAJECTORY_EXPORT_ENABLED,
        "TRAJECTORY_EXPORT_MAX_PARTICLES": TRAJECTORY_EXPORT_MAX_PARTICLES,
        "TRAJECTORY_EXPORT_DIR": TRAJECTORY_EXPORT_DIR,
        "PARAVIEW_PATH": PARAVIEW_PATH,
    }

# ---------------------------------------------------------------------------
# Apply a dict to module-level variables
# ---------------------------------------------------------------------------

def _apply(d):
    """Set module globals from a config dict."""
    g = globals()

    g["PROJECT_FOLDER"]            = d.get("PROJECT_FOLDER", _CONFIG_DIR)
    g["NUM_CPU_CORES"]              = d.get("NUM_CPU_CORES", 1)
    g["ENABLE_DIAGNOSTIC_SURFACES"] = d.get("ENABLE_DIAGNOSTIC_SURFACES", False)
    g["GEOMETRY_CACHE_DIR"]         = d.get("GEOMETRY_CACHE_DIR", "geometry_cache")
    g["GEOMETRY_FOLDERS"]           = d.get("GEOMETRY_FOLDERS", {})

    g["PARTICLE_SOURCE_DIR"]        = d.get("PARTICLE_SOURCE_DIR", "BEAM_CONFIG_EXAMPLE")
    g["NUM_PARTICLES_PER_BEAMLET"]  = d.get("NUM_PARTICLES_PER_BEAMLET", 10_001)

    radius = d.get("BEAMLET_RADIUS_M", 0.007)
    g["_BEAMLET_RADIUS_M"]         = radius
    g["BEAMLET_AREA_FOR_CURRENT"]  = math.pi * (radius ** 2)

    npb = g["NUM_PARTICLES_PER_BEAMLET"]
    batch = d.get("PARTICLE_BATCH_SIZE", 2_500_000)
    g["PARTICLE_BATCH_SIZE"]        = batch

    g["TRACKING_MODE"]              = d.get("TRACKING_MODE", "ray")
    # Optional: ray mode on an NVIDIA GPU via Warp (engine/engine_gpu.py). Off by
    # default; when the GPU engine cannot run, the CPU engine runs instead.
    g["GPU_RAY_TRACING"]            = bool(d.get("GPU_RAY_TRACING", False))
    # Optional EM engines, off by default (the standard EM engine runs; it is
    # also what runs, with a WARNING, whenever an optional engine cannot):
    # compiled CPU engine (engine/em_fast.py, needs numba) and GPU engine
    # (engine/em_gpu.py, needs warp-lang). EM_GPU_ENGINE wins if both are on.
    g["EM_FAST_ENGINE"]             = bool(d.get("EM_FAST_ENGINE", False))
    g["EM_GPU_ENGINE"]              = bool(d.get("EM_GPU_ENGINE", False))
    g["EM_STEP_LENGTH_M"]           = d.get("EM_STEP_LENGTH_M", 0.02)
    g["EM_MAX_STEPS"]               = d.get("EM_MAX_STEPS", 500)
    g["EM_MAX_DISTANCE_M"]          = d.get("EM_MAX_DISTANCE_M", None)
    g["EM_MIN_ENERGY_EV"]           = d.get("EM_MIN_ENERGY_EV", None)
    g["EM_BOUNDING_BOX_MIN_CORNER_M"] = d.get("EM_BOUNDING_BOX_MIN_CORNER_M", None)
    g["EM_BOUNDING_BOX_MAX_CORNER_M"] = d.get("EM_BOUNDING_BOX_MAX_CORNER_M", None)
    g["EM_BVH_CHECKPOINT_DISTANCE_M"] = d.get("EM_BVH_CHECKPOINT_DISTANCE_M", 1.0)
    # Adaptive step: shorten EM_STEP_LENGTH_M where the local B would resolve a
    # gyro-orbit in fewer than this many steps (0 = off, fixed step length).
    g["EM_MIN_STEPS_PER_GYRO_ORBIT"] = d.get("EM_MIN_STEPS_PER_GYRO_ORBIT", 0)
    # Adaptive step (0 = off): max turn of the velocity per step [deg] from B and E
    # together, and max reaction probability per step. Both use the fields at the
    # step start, so a long step that starts just outside a strong-field region is
    # not shortened: cover such regions' edges with the fine-step region below.
    g["EM_MAX_DEFLECTION_PER_STEP_DEG"] = float(d.get("EM_MAX_DEFLECTION_PER_STEP_DEG", 0) or 0)
    g["EM_MAX_REACTION_PROB_PER_STEP"] = float(d.get("EM_MAX_REACTION_PROB_PER_STEP", 0) or 0)
    # Pusher: "kd" = kick-drift, field at the step start (default, the original
    # scheme); "dkd" = drift-kick-drift, field at mid-step: second order in smooth
    # fields, first order where the field jumps (e.g. the RID edges) and on steps
    # cut by a reaction.
    g["EM_PUSHER"] = str(d.get("EM_PUSHER", "kd") or "kd").lower()
    # Fine-step region (box): steps whose straight path touches it use
    # EM_FINE_STEP_LENGTH_M (0 = off).
    g["EM_FINE_REGION_MIN_CORNER_M"] = d.get("EM_FINE_REGION_MIN_CORNER_M", None)
    g["EM_FINE_REGION_MAX_CORNER_M"] = d.get("EM_FINE_REGION_MAX_CORNER_M", None)
    g["EM_FINE_STEP_LENGTH_M"] = float(d.get("EM_FINE_STEP_LENGTH_M", 0) or 0)
    g["V_RID_V"]                    = d.get("V_RID_V", 20e3)
    g["DENSITY_DIRECTION"]          = d.get(
        "DENSITY_DIRECTION",
        d.get("MAIN_BEAM_AXIS_DIRECTION", d.get("Main beam axis direction", [1.0, 0.0, 0.0])),
    )
    g["EXTERNAL_FIELD"]             = d.get(
        "EXTERNAL_FIELD",
        {
            "type": "zero",
            "electric_field_vpm": [0.0, 0.0, 0.0],
            "magnetic_field_t": [0.0, 0.0, 0.0],
        },
    )
    if str(g["EXTERNAL_FIELD"].get("type", "")).strip().lower() in ("rid_segment_y", "rid_piecewise"):
        g["EXTERNAL_FIELD"].setdefault("v_rid_v", g["V_RID_V"])
    g["REACTION_MODEL"]             = d.get("REACTION_MODEL", {"type": "none"})

    frac = d.get("DEPOSITION_FRACTION", 1.0)
    g["_DEPOSITION_FRACTION"]       = frac

    g["SAVE_PARAVIEW_FILES"]        = d.get("SAVE_PARAVIEW_FILES", True)
    g["DETAILED_OUTPUT_DIR"]        = d.get("DETAILED_OUTPUT_DIR", "OUTPUT")
    g["ENABLE_VISUALIZATION"]       = d.get("ENABLE_VISUALIZATION", True)
    g["SAVE_BINARY_POWERLOADS"]     = d.get("SAVE_BINARY_POWERLOADS", False)
    g["SAVE_CSV_REPORTS"]           = d.get("SAVE_CSV_REPORTS", False)
    g["RUN_VISUALIZATION_AFTER_SIM"]= d.get("RUN_VISUALIZATION_AFTER_SIM", False)
    g["VISUALIZE_ALL_RAYS"]         = d.get("VISUALIZE_ALL_RAYS", False)
    g["SUMMARY_CSV_FILENAME"]       = d.get("SUMMARY_CSV_FILENAME", "power_summary_by_object.csv")
    g["NUM_RAYS_TO_SHOW_IN_PLOT"]   = d.get("NUM_RAYS_TO_SHOW_IN_PLOT", 0)

    g["RUN_SMOOTHER_AFTER_SIM"]     = d.get("RUN_SMOOTHER_AFTER_SIM", False)
    g["SMOOTHING_RADIUS"]           = d.get("SMOOTHING_RADIUS", 0.02)
    g["SMOOTHING_MAX_CELL_AREA"]    = d.get("SMOOTHING_MAX_CELL_AREA", 4e-6)
    g["SMOOTHING_NORMAL_THRESHOLD_DEG"] = d.get("SMOOTHING_NORMAL_THRESHOLD_DEG", 7.0)
    # "radius": area-weighted average over a ball (SMOOTHING_RADIUS ...).
    # "physical": energy-conserving diffusion with error estimate, see
    # io/physical_smooth.py (SMOOTHING_TARGET_REL_ERROR, SMOOTHING_MAX_BANDWIDTH_M).
    g["SMOOTHING_METHOD"]           = d.get("SMOOTHING_METHOD", "radius")
    g["SMOOTHING_TARGET_REL_ERROR"] = d.get("SMOOTHING_TARGET_REL_ERROR", 0.05)
    g["SMOOTHING_MAX_BANDWIDTH_M"]  = d.get("SMOOTHING_MAX_BANDWIDTH_M", 0.04)

    # Trajectory export: a sample of particle tracks, spread evenly over the
    # beam origins, written to <run output>/<TRAJECTORY_EXPORT_DIR>/trajectories.vtp.
    g["TRAJECTORY_EXPORT_ENABLED"]  = d.get("TRAJECTORY_EXPORT_ENABLED", False)
    g["TRAJECTORY_EXPORT_MAX_PARTICLES"] = d.get("TRAJECTORY_EXPORT_MAX_PARTICLES", 200)
    g["TRAJECTORY_EXPORT_DIR"]      = d.get("TRAJECTORY_EXPORT_DIR", "TRAJECTORIES")

    g["PARAVIEW_PATH"]              = d.get("PARAVIEW_PATH", "paraview")

    g["PARTICLE_SOURCES"]           = []  # always empty; sources come from .bl files


# ---------------------------------------------------------------------------
# Physics model — kept as a Python function (not serialisable to JSON).
# The JSON stores the constant fraction; this wraps it as a callable.
# ---------------------------------------------------------------------------

def get_deposition_fraction(energy_eV):
    """Return the fraction of kinetic energy deposited on impact."""
    return _DEPOSITION_FRACTION


# ---------------------------------------------------------------------------
# Initialise on first import
# ---------------------------------------------------------------------------
_apply(_load_json())



