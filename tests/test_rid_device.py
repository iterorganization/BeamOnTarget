# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""The deflector "device" option (HNB RID / DNB ERID).

The plate geometry must be the same in the standard provider and in the tables
the compiled engines read, so that a run gives the same field whichever engine
picks it up.
"""
import numpy as np
import pytest

from beamontarget.engine.em_tables import field_tables
from beamontarget.interactions.field_provider import (
    RID_GEOMETRY, CompositeFieldProvider, RIDSegmentFieldProvider,
    create_field_provider, rid_geometry)

V = 8.0e3
X0, X1 = 4.791, 5.791


def _cfg(device=None, v=V):
    ey = {"mode": "rid_ey", "v_rid_v": v, "x_min_m": X0, "x_max_m": X1}
    if device is not None:
        ey["device"] = device
    return {"type": "composite", "components": {"Ey": ey}}


def _scan(provider, y, x=0.5 * (X0 + X1)):
    pos = np.column_stack([np.full(y.size, x), y, np.zeros(y.size)])
    return provider.sample(pos, 0.0)[0][:, 1]


def _legacy_hnb_ey(y, v, x_inside=True):
    """The field as it was hardcoded before the device option existed."""
    mag = v / 0.108
    ey = np.zeros_like(y)
    if not x_inside:
        return ey
    ey[(y > 0.118) & (y < 0.24)] = -mag
    ey[(y > 0.0) & (y < 0.118)] = +mag
    ey[(y > -0.118) & (y < 0.0)] = -mag
    ey[(y > -0.24) & (y < -0.118)] = +mag
    return ey


# --------------------------------------------------------------------------
#  The geometry table itself
# --------------------------------------------------------------------------

def test_known_devices():
    assert set(RID_GEOMETRY) == {"HNB", "DNB"}
    assert rid_geometry(None) == RID_GEOMETRY["HNB"]        # unchanged default
    assert rid_geometry("dnb") == rid_geometry(" DNB ")     # case / blanks
    assert RID_GEOMETRY["HNB"] == {"y_inner_m": 0.118, "y_outer_m": 0.24, "gap_m": 0.108}
    assert RID_GEOMETRY["DNB"] == {"y_inner_m": 0.120, "y_outer_m": 0.24, "gap_m": 0.100}


def test_unknown_device_is_rejected():
    with pytest.raises(ValueError, match="unknown RID device"):
        rid_geometry("NBI")
    with pytest.raises(ValueError, match="unknown RID device"):
        CompositeFieldProvider(_cfg("DNB2")["components"])


# --------------------------------------------------------------------------
#  Standard provider
# --------------------------------------------------------------------------

def test_default_reproduces_the_previous_hardcoded_field():
    """No "device" key must behave exactly as before this option existed."""
    y = np.linspace(-0.35, 0.35, 70_001)
    for cfg in (_cfg(), _cfg("HNB")):
        ey = _scan(create_field_provider(cfg), y)
        np.testing.assert_array_equal(ey, _legacy_hnb_ey(y, V))


def test_dnb_uses_its_own_plates_and_gap():
    ey = _scan(create_field_provider(_cfg("DNB")), np.array([0.06, 0.119, 0.18, 0.30]))
    #        inside channel 2       inside channel 2 (still, 0.119 < 0.120)
    #                                             channel 3        beyond the outer plate
    np.testing.assert_allclose(ey, [+V / 0.100, +V / 0.100, -V / 0.100, 0.0])


def test_devices_differ_only_between_the_inner_plate_planes():
    y = np.linspace(-0.35, 0.35, 70_001)
    hnb = _scan(create_field_provider(_cfg("HNB")), y)
    dnb = _scan(create_field_provider(_cfg("DNB")), y)
    differs = np.abs(hnb - dnb) > 1.0
    assert differs.any()                        # the option really does something
    # Everywhere they differ is either the 2 mm shift of the inner plate or the
    # 8 % difference in gap; nothing leaks outside the deflector.
    assert np.abs(y[differs]).max() < RID_GEOMETRY["HNB"]["y_outer_m"]


def test_no_field_outside_the_x_span():
    y = np.linspace(-0.35, 0.35, 1001)
    for device in ("HNB", "DNB"):
        prov = create_field_provider(_cfg(device))
        for x in (X0 - 0.01, X1 + 0.01):
            np.testing.assert_array_equal(_scan(prov, y, x=x), np.zeros_like(y))


def test_scale_still_multiplies_the_result():
    cfg = _cfg("DNB")
    cfg["components"]["Ey"]["scale"] = 2.0
    y = np.array([0.06])
    plain = _scan(create_field_provider(_cfg("DNB")), y)
    np.testing.assert_allclose(_scan(create_field_provider(cfg), y), 2.0 * plain)


@pytest.mark.parametrize("device", ["HNB", "DNB"])
def test_segment_provider_matches_the_composite_one(device):
    y = np.linspace(-0.35, 0.35, 7001)
    composite = _scan(create_field_provider(_cfg(device)), y)
    segment = _scan(RIDSegmentFieldProvider(v_rid_v=V, x_min_m=X0, x_max_m=X1,
                                            device=device), y)
    np.testing.assert_array_equal(segment, composite)


def test_segment_provider_defaults_to_hnb():
    y = np.linspace(-0.35, 0.35, 7001)
    np.testing.assert_array_equal(
        _scan(RIDSegmentFieldProvider(v_rid_v=V, x_min_m=X0, x_max_m=X1), y),
        _legacy_hnb_ey(y, V))


# --------------------------------------------------------------------------
#  Tables the compiled engines read
# --------------------------------------------------------------------------

@pytest.mark.parametrize("device", ["HNB", "DNB"])
def test_field_tables_carry_the_plate_geometry(device):
    g = RID_GEOMETRY[device]
    row = field_tables(_cfg(device)).rid[4]      # index 4 is Ey
    np.testing.assert_allclose(
        row, [V, X0, X1, g["y_inner_m"], g["y_outer_m"], g["gap_m"]])


def test_field_tables_default_to_hnb():
    g = RID_GEOMETRY["HNB"]
    np.testing.assert_allclose(
        field_tables(_cfg()).rid[4],
        [V, X0, X1, g["y_inner_m"], g["y_outer_m"], g["gap_m"]])


def test_field_tables_of_the_segment_provider():
    g = RID_GEOMETRY["DNB"]
    tables = field_tables({"type": "rid_segment_y", "v_rid_v": V, "x_min_m": X0,
                           "x_max_m": X1, "device": "DNB"})
    assert tables.modes[4] == 3
    np.testing.assert_allclose(
        tables.rid[4], [V, X0, X1, g["y_inner_m"], g["y_outer_m"], g["gap_m"]])


# --------------------------------------------------------------------------
#  Compiled engines: same field as the standard provider
# --------------------------------------------------------------------------

def _kernel_ey(tables, y, x):
    """Ey from the table row, evaluated the way the compiled kernels do."""
    v, x_min, x_max, y_in, y_out, gap = tables.rid[4]
    out = np.zeros_like(y)
    for i, (xi, yi) in enumerate(zip(x, y)):
        val = 0.0
        if xi > x_min and xi < x_max:
            mag = v / gap
            if yi > y_in and yi < y_out:
                val = -mag
            elif yi > 0.0 and yi < y_in:
                val = mag
            elif yi > -y_in and yi < 0.0:
                val = -mag
            elif yi > -y_out and yi < -y_in:
                val = mag
        out[i] = val * tables.scales[4]
    return out


@pytest.mark.parametrize("device", ["HNB", "DNB"])
def test_table_evaluation_matches_the_standard_provider(device):
    """Guards the branch the Warp and Numba kernels share, without a GPU."""
    y = np.linspace(-0.35, 0.35, 7001)
    x = np.full(y.size, 0.5 * (X0 + X1))
    np.testing.assert_array_equal(
        _kernel_ey(field_tables(_cfg(device)), y, x),
        _scan(create_field_provider(_cfg(device)), y))


def _scene_field(device):
    """The shared test scene's field, with the deflector of one device in it."""
    return {"type": "composite", "components": {
        "Bz": {"mode": "fixed", "value": 0.02},
        "Ey": {"mode": "rid_ey", "device": device, "v_rid_v": 5.0e3,
               "x_min_m": 1.0, "x_max_m": 2.0}}}


# --------------------------------------------------------------------------
#  GUI round-trip (skipped where tkinter is unavailable)
# --------------------------------------------------------------------------

def test_gui_legacy_translation_keeps_the_device():
    """Saving from the Fields tab must not silently turn a DNB config into HNB."""
    pytest.importorskip("tkinter")
    from beamontarget.gui import gui_fields

    ey = gui_fields._legacy_to_components(
        {"type": "rid_segment_y", "v_rid_v": V, "x_min_m": X0,
         "x_max_m": X1, "device": "DNB"})["Ey"]
    assert ey["device"] == "DNB"
    # and without the key, the HNB default
    ey = gui_fields._legacy_to_components(
        {"type": "rid_segment_y", "v_rid_v": V})["Ey"]
    assert ey["device"] == "HNB"


def _both_devices(run_fn):
    """(HNB result, DNB result) from one engine, same seed, same everything else."""
    from test_em_engines import _run
    return (_run(run_fn, external_field_cfg=_scene_field("HNB")),
            _run(run_fn, external_field_cfg=_scene_field("DNB")))


def _assert_device_changes_the_result(run_fn, label):
    """The device must reach the engine, not just the tables.

    A compiled kernel that kept the plate geometry hardcoded would still pass
    the cross-engine comparisons below — their tolerance is the Monte Carlo
    noise, which is wider than the 8 % the two gaps differ by. Here the only
    difference between the two runs is the device, so identical results mean
    the engine ignored it.
    """
    hnb, dnb = _both_devices(run_fn)
    assert not np.allclose(hnb[0], dnb[0]), f"{label} ignores the RID device"


def test_standard_engine_sees_the_device():
    from beamontarget.engine import engine as std_engine
    _assert_device_changes_the_result(
        std_engine.run_simulation_em_track_then_bvh, "the standard engine")


def test_fast_engine_sees_the_device():
    em_fast = pytest.importorskip("beamontarget.engine.em_fast")
    if not em_fast.status()[0]:
        pytest.skip(em_fast.status()[1])
    _assert_device_changes_the_result(em_fast.run_simulation_em_fast, "the fast engine")


def test_gpu_engine_sees_the_device():
    pytest.importorskip("warp")
    from beamontarget.engine import em_gpu, engine_gpu
    ok, desc = engine_gpu.gpu_status()
    if not ok:
        pytest.skip(desc)
    _assert_device_changes_the_result(em_gpu.run_simulation_em_gpu, "the GPU engine")


@pytest.mark.parametrize("device", ["HNB", "DNB"])
def test_fast_engine_agrees_with_the_standard_engine(device):
    """End to end, on the shared test scene, with the deflector in the beam."""
    em_fast = pytest.importorskip("beamontarget.engine.em_fast")
    if not em_fast.status()[0]:
        pytest.skip(em_fast.status()[1])
    from test_em_engines import E0, N, _assert_close, _run
    from beamontarget.engine import engine as std_engine

    field = _scene_field(device)
    ref = _run(std_engine.run_simulation_em_track_then_bvh, external_field_cfg=field)
    fast = _run(em_fast.run_simulation_em_fast, external_field_cfg=field)
    _assert_close(ref[0], fast[0], E0, N)
    _assert_close(ref[1], fast[1], E0, N)


@pytest.mark.parametrize("device", ["HNB", "DNB"])
def test_gpu_engine_agrees_with_the_standard_engine(device):
    """Same, for the Warp kernel; runs on Warp's CPU device, so no GPU needed."""
    pytest.importorskip("warp")
    from beamontarget.engine import em_gpu, engine_gpu
    ok, desc = engine_gpu.gpu_status()
    if not ok:
        pytest.skip(desc)
    from test_em_engines import E0, N, _assert_close, _run
    from beamontarget.engine import engine as std_engine

    field = _scene_field(device)
    ref = _run(std_engine.run_simulation_em_track_then_bvh, external_field_cfg=field)
    gpu = _run(em_gpu.run_simulation_em_gpu, external_field_cfg=field)
    _assert_close(ref[0], gpu[0], E0, N)
    _assert_close(ref[1], gpu[1], E0, N)
