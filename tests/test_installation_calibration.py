import json

import numpy as np
import pytest

from fiber_robotics_sim import experiments, models


def test_neutral_layer_is_unobservable_even_when_the_finger_is_curved():
    positions = np.array([20, 40, 60])
    bent = models.simulate_finger(45, 80, 0, positions, 20, 0, 17)
    assert bent["centerline_xy_mm"][-1, 1] > 0
    assert np.all(bent["wavelength_shifts_nm"] > 0)
    assert bent["estimated_angle_deg"] is None


@pytest.mark.parametrize("angle", [45.0, -45.0, 0.0])
def test_installation_positions_share_the_calibration_measurements(angle):
    parameters = dict(experiments.PRESETS["噪声对照"], angle_deg=angle,
                      fiber_offset_mm=0.137, temperature_c=12.0, attachment="粘接式",
                      failed_channel="手部 FBG 1", drift_nm=0.01)
    rows = experiments.installation_readings(parameters)
    by_offset = {row["offset_mm"]: row for row in rows}
    assert set(round(tick / 20, 2) for tick in range(-40, 41)) <= by_offset.keys()
    assert parameters["fiber_offset_mm"] in by_offset
    for offset in (-2, 0, 0.137, 2):
        row = by_offset[offset]
        record = experiments.run_calibration(dict(parameters, fiber_offset_mm=offset))
        strain = np.deg2rad(angle) / 80 * offset * 0.78 * 1e6
        assert row["strain_ue"] == pytest.approx(strain)
        assert row["raw_shift_nm"] == record["results"]["raw_shifts_nm"][0] == 0.01
        assert row["estimated_angle_deg"] == record["results"]["estimated_angle_deg"]
    assert by_offset[0]["estimated_angle_deg"] is None


@pytest.mark.parametrize("actual,reference,estimate", [
    (1.0, 0.5, 90.0), (-1.0, 0.5, -90.0), (-1.0, -2.0, 22.5),
    (0.0, -0.5, 0.0), (1.0, 0.0, None), (0.0, 0.0, None),
])
def test_fixed_reference_only_changes_angle_inversion(actual, reference, estimate):
    params = dict(experiments.PRESETS["温漂对照"], fiber_offset_mm=actual, attachment="粘接式")
    live = experiments.run_calibration(params)["results"]
    fixed = experiments.run_calibration(dict(params, calibrated_offset_mm=reference))["results"]
    for key in ("raw_shifts_nm", "compensated_shifts_nm", "axial_strain_ue"):
        assert fixed[key] == live[key]
    assert fixed["reference_offset_mm"] == reference
    assert fixed["offset_error_mm"] == pytest.approx(actual - reference)
    assert fixed["bending_observable"] == (actual != 0)
    if estimate is None:
        assert fixed["estimated_angle_deg"] is fixed["uncompensated_angle_deg"] is fixed["error_deg"] is None
    else:
        assert fixed["estimated_angle_deg"] == pytest.approx(estimate)
        assert fixed["error_deg"] == pytest.approx(estimate - 45)
        assert fixed["uncompensated_angle_deg"] != pytest.approx(estimate)


def test_preview_drag_keeps_locked_reference_even_at_off_tick_offset():
    params = dict(experiments.PRESETS["理想标定"], fiber_offset_mm=0.137, calibrated_offset_mm=0.5)
    rows = {r["offset_mm"]: r for r in experiments.installation_readings(params)}
    for position, error in [(0.137, -32.67), (0.5, 0), (-1, -135), (0, -45)]:
        assert rows[position]["reference_offset_mm"] == 0.5
        assert rows[position]["offset_error_mm"] == pytest.approx(position - 0.5)
        assert rows[position]["error_deg"] == pytest.approx(error)
        assert rows[position]["bending_observable"] == (position != 0)


def test_legacy_json_and_fixed_baseline_roundtrip_and_report():
    legacy_params = experiments.PRESETS["理想标定"]
    legacy = {"parameters": legacy_params.copy(), "results": {"estimated_angle_deg": 999}}
    current, _ = experiments.import_record(json.dumps({
        "schema_version": 1, "model_version": "calibration-mean-strain-v1", "current": legacy, "baseline": None,
    }).encode())
    assert current["parameters"] == legacy_params
    assert current["results"]["reference_offset_mm"] == 1
    assert current == experiments.run_calibration(dict(legacy_params, calibrated_offset_mm=None))
    locked = experiments.run_calibration(dict(legacy_params, fiber_offset_mm=-1, calibrated_offset_mm=0.5))
    for active, baseline in ((legacy, locked), (locked, legacy)):
        b, a = experiments.import_record(experiments.export_record(active, baseline))
        assert b["parameters"] == active["parameters"] and a["parameters"] == baseline["parameters"]
        report = experiments.calibration_report(active, baseline)
        assert "跟随实际位置" in report and "0.50 mm" in report
        assert "安装位置偏差" in report and "-1.50 mm" in report
        assert "-90.00°" in report


@pytest.mark.parametrize("value", [True, "1", 3, -2.01, float("nan"), float("inf")])
def test_invalid_locked_offsets_are_rejected(value):
    with pytest.raises(ValueError, match="calibrated_offset_mm"):
        experiments.run_calibration(dict(experiments.PRESETS["理想标定"], calibrated_offset_mm=value))
