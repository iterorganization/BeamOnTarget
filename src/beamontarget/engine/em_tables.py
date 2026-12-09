# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""
Flat tables of the EM physics, shared by the compiled engines.

The optional compiled EM engines (em_gpu.py, Warp; em_fast.py, Numba)
cannot call the Python field and reaction models inside their compiled
loops. These helpers build the models exactly as the standard engine does
(create_field_provider, create_reaction_model) and turn them into plain
arrays:

* fields: per component (Bx, By, Bz, Ex, Ey, Ez) a mode (0 zero, 1 fixed,
  2 profile along x, 3 RID piecewise Ey), a value, a scale, and the profile
  tables;
* reactions: the four charge-changing channels' cross-sections on a
  log-energy grid (or constants for manual / fixed cross-sections), and
  the gas density profile along its direction (or a constant background).

A configuration these tables cannot express (3D grid field files, other
reaction models) raises NotImplementedError, and the engines fall back to
the standard one.
"""
from dataclasses import dataclass

import numpy as np

from beamontarget.interactions.field_provider import (
    create_field_provider, CompositeFieldProvider, UniformFieldProvider,
    ZeroFieldProvider, RIDSegmentFieldProvider)
from beamontarget.interactions import cross_sections as xs
from beamontarget.interactions.reactions import (
    create_reaction_model, NullReactionModel, BeamCrossSectionReaction)

from beamontarget.constants import ELEMENTARY_CHARGE_C, HYDROGEN_MASS_KG, DEUTERIUM_MASS_KG

# Channel order used by the compiled engines.
CHANNELS = (xs.CH_SINGLE_STRIP,     # 0: H-/D- -> H0/D0
            xs.CH_DOUBLE_STRIP,     # 1: H-/D- -> H+/D+
            xs.CH_NEUTRAL_STRIP,    # 2: H0/D0 -> H+/D+
            xs.CH_CHARGE_EXCHANGE)  # 3: H+/D+ -> H0/D0
XS_TABLE_POINTS = 8193

# Columns of a FieldTables.rid row, in the order the compiled kernels read them.
RID_COLUMNS = 6


def _rid_row(v_rid_v, x_min_m, x_max_m, geometry):
    """One FieldTables.rid row for a deflector of the given plate geometry."""
    return (float(v_rid_v), float(x_min_m), float(x_max_m),
            float(geometry["y_inner_m"]), float(geometry["y_outer_m"]),
            float(geometry["gap_m"]))


@dataclass
class FieldTables:
    modes: np.ndarray      # int64[6]
    values: np.ndarray     # float64[6]
    scales: np.ndarray     # float64[6]
    line_x: np.ndarray     # float64[*]  all profile abscissae, concatenated
    line_y: np.ndarray     # float64[*]
    line_off: np.ndarray   # int64[6]    start of each component's profile (-1: none)
    line_len: np.ndarray   # int64[6]
    # float64[6, 6] for mode 3: (v_rid_v, x_min_m, x_max_m, y_inner_m,
    # y_outer_m, gap_m); the last three come from the deflector's "device".
    rid: np.ndarray


@dataclass
class ReactionTables:
    enabled: bool
    xs_mode: int           # 0: table over log10(E); 1: constant per channel
    xs_log10_e0: float
    xs_dlog10: float
    xs_table: np.ndarray   # float64[4, XS_TABLE_POINTS]  sigma [m^2]
    xs_const: np.ndarray   # float64[4]
    dens_mode: int         # 0: constant background; 1: profile along dens_dir
    dens_background: float
    dens_s: np.ndarray     # float64[*]  profile coordinate [m] (sorted)
    dens_v: np.ndarray     # float64[*]  density [m^-3] (scale applied)
    dens_dir: np.ndarray   # float64[3]


def field_tables(external_field_cfg):
    prov = create_field_provider(external_field_cfg)
    modes = np.zeros(6, np.int64); values = np.zeros(6); scales = np.ones(6)
    rid = np.zeros((6, RID_COLUMNS))
    profiles = {}
    keys = ("Bx", "By", "Bz", "Ex", "Ey", "Ez")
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
        rid[4] = _rid_row(prov._v_rid_v, prov._x_min_m, prov._x_max_m, prov._geometry)
    elif isinstance(prov, CompositeFieldProvider):
        for i, key in enumerate(keys):
            src = prov._sources[key]
            scales[i] = prov._scales[key]
            if src[0] == "zero":
                pass
            elif src[0] == "fixed":
                modes[i], values[i] = 1, src[1]
            elif src[0] == "line":
                modes[i] = 2
                profiles[i] = (np.asarray(src[1]._interp.x, np.float64), np.asarray(src[1]._interp.y, np.float64))
            elif src[0] == "rid_ey" and key == "Ey":
                modes[i] = 3
                p = src[1]
                rid[i] = _rid_row(p["v_rid_v"], p["x_min_m"], p["x_max_m"], p["geometry"])
            else:
                raise NotImplementedError(f"field component {key} of type '{src[0]}'")
    else:
        raise NotImplementedError(f"field provider {type(prov).__name__}")

    line_off = np.full(6, -1, np.int64)
    line_len = np.zeros(6, np.int64)
    xs_, ys_, pos = [], [], 0
    for i in range(6):
        if i in profiles:
            x, y = profiles[i]
            line_off[i], line_len[i] = pos, len(x)
            xs_.append(x); ys_.append(y); pos += len(x)
    lx = np.concatenate(xs_) if xs_ else np.zeros(1)
    ly = np.concatenate(ys_) if ys_ else np.zeros(1)
    return FieldTables(modes, values, scales, lx, ly, line_off, line_len, rid)


def _isotope(sources):
    masses = [float(s.mass) for s in sources if int(s.num_particles) > 0]
    mean_mass = float(np.mean(masses)) if masses else HYDROGEN_MASS_KG
    return "D" if abs(mean_mass - DEUTERIUM_MASS_KG) < abs(mean_mass - HYDROGEN_MASS_KG) else "H"


def reaction_tables(reaction_model_cfg, sources):
    model = create_reaction_model(reaction_model_cfg)
    off = ReactionTables(False, 1, 0.0, 1.0, np.zeros((4, 2)), np.zeros(4), 0, 0.0,
                         np.zeros(2), np.zeros(2), np.array([1.0, 0.0, 0.0]))
    if isinstance(model, NullReactionModel):
        return off
    if not isinstance(model, BeamCrossSectionReaction):
        raise NotImplementedError(f"reaction model {type(model).__name__}")
    has_profile = model.density_profile_positions_m is not None
    if model.background_density_m3 <= 0.0 and not has_profile:
        return off      # the standard engine reacts nothing either

    isotope = _isotope(sources)
    weights = np.array([max(int(s.num_particles), 0) for s in sources], np.float64)
    e_lo = min(float(s.energy_range[0]) for s in sources)
    e_hi = max(float(s.energy_range[1]) for s in sources)

    xs_table = np.zeros((4, 2)); xs_const = np.zeros(4)
    log10_e0, dlog10, xs_mode = 0.0, 1.0, 1
    if model.manual_cross_sections:
        xs_const = np.array([float(model.manual_cross_sections.get(ch, 0.0)) for ch in CHANNELS])
    elif model.fixed_cs:
        # The standard engine evaluates them once, at the batch's mean energy.
        mids = np.array([0.5 * (float(s.energy_range[0]) + float(s.energy_range[1])) for s in sources])
        mean_e = float(np.average(mids, weights=weights)) if weights.sum() > 0 else float(mids.mean())
        sig = xs.channel_cross_sections(energy_ev=mean_e, isotope=isotope)
        xs_const = np.array([float(np.asarray(sig[ch])) for ch in CHANNELS])
    else:
        # Energies change only through electric fields; a decade either side
        # of the beam's range is ample. Outside it the end values are used.
        lo = np.log10(max(1.0, 0.1 * e_lo))
        hi = np.log10(max(10.0 * e_hi, 10.0 ** lo * 10.0))
        grid = np.linspace(lo, hi, XS_TABLE_POINTS)
        sig = xs.channel_cross_sections(energy_ev=10.0 ** grid, isotope=isotope)
        xs_table = np.vstack([np.asarray(sig[ch], np.float64) for ch in CHANNELS])
        log10_e0, dlog10, xs_mode = float(grid[0]), float(grid[1] - grid[0]), 0

    if has_profile:
        return ReactionTables(True, xs_mode, log10_e0, dlog10, xs_table, xs_const, 1, 0.0,
                              np.asarray(model.density_profile_positions_m, np.float64),
                              np.asarray(model.density_profile_values_m3, np.float64),
                              np.asarray(model.density_profile_direction, np.float64))
    return ReactionTables(True, xs_mode, log10_e0, dlog10, xs_table, xs_const, 0,
                          float(model.background_density_m3), np.zeros(2), np.zeros(2),
                          np.array([1.0, 0.0, 0.0]))


def pusher_options(em_pusher, em_fine_region_min_m, em_fine_region_max_m, em_fine_step_length_m):
    """(dkd flag, fine-region array [on, xmin, ymin, zmin, xmax, ymax, zmax, step])."""
    pusher = (em_pusher or "kd").lower()
    if pusher not in ("kd", "dkd"):
        raise ValueError(f"EM_PUSHER must be 'kd' or 'dkd', got {em_pusher!r}")
    fine = np.zeros(8)
    if em_fine_step_length_m and em_fine_region_min_m is not None and em_fine_region_max_m is not None:
        a = np.asarray(em_fine_region_min_m, np.float64); b = np.asarray(em_fine_region_max_m, np.float64)
        fine[0] = 1.0
        fine[1:4] = np.minimum(a, b)
        fine[4:7] = np.maximum(a, b)
        fine[7] = float(em_fine_step_length_m)
    return pusher == "dkd", fine
