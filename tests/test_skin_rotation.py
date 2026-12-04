import json

import numpy as np
import pytest

from fiber_robotics_sim import skin_comparison


def sweep(**changes):
    from fiber_robotics_sim.skin_rotation import rotation_payload
    parameters = dict(width=80, height=60, receptive=18, force=8, separation=30, n=8)
    return rotation_payload(**{**parameters, **changes})


@pytest.mark.parametrize("n,expected_peaks,ties", [
    (4, [0, 10.871223, 0], [0, 1, 2, 3]),
    (8, [3.224482, 4.955959, 0], [2, 5]),
    (16, [2.085547, 2.614818, 1.613335], [6, 9]),
])
def test_canonical_layout_peak_magnitudes_and_all_tied_channels(n, expected_peaks, ties):
    payload = sweep(n=n)
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    frames = payload["frames"]
    assert [f["angle_deg"] for f in frames] == list(range(181))
    assert len(payload["sensors"]) == n
    assert sum(payload["single_pm"]) == pytest.approx(96)
    for angle, peak in zip((0, 45, 90), expected_peaks):
        assert frames[angle]["max_abs_pm"] == pytest.approx(peak, abs=1e-6)
        if peak == 0:
            assert frames[angle]["peak_indices"] == []
    assert frames[45]["peak_indices"] == ties
    for frame in frames:
        assert sum(frame["double_pm"]) == pytest.approx(96)
        np.testing.assert_allclose(frame["delta_pm"], np.subtract(frame["double_pm"], payload["single_pm"]), atol=1e-12)
        assert frame["max_abs_pm"] == pytest.approx(max(map(abs, frame["delta_pm"])), abs=1e-12)
    np.testing.assert_allclose(frames[0]["double_pm"], frames[180]["double_pm"], atol=1e-12)


def test_rotated_truth_geometry_and_existing_charts_match_signed_channel_differences():
    payload = sweep()
    frame = payload["frames"][45]
    np.testing.assert_allclose(frame["touches_mm"], [[29.393398, 19.393398], [50.606602, 40.606602]], atol=1e-6)
    np.testing.assert_allclose(frame["delta_pm"], [4.868035, 1.542015, -4.955959, -1.454092,
                                                  -1.454092, -4.955959, 1.542015, 4.868035], atol=1e-6)
    cases, single, double = skin_comparison.compare(80, 60, 18, 8, 30, angle_deg=45)
    case = next(c for c in cases if c["n"] == 8)
    layout, channels = skin_comparison.figures(case, single, double, 80, 60)
    np.testing.assert_allclose(np.c_[layout.data[2].x, layout.data[2].y], frame["touches_mm"])
    np.testing.assert_allclose(np.asarray(channels.data[1].y) * 1000, frame["double_pm"])
    np.testing.assert_allclose(case["single"]["true_centroid_mm"], [40, 30])
    np.testing.assert_allclose(case["double"]["true_centroid_mm"], [40, 30])
    assert [f for _, _, f in double] == [4, 4]


@pytest.mark.parametrize("change", [dict(force=0), dict(separation=0)])
def test_degenerate_sweeps_do_not_designate_a_peak(change):
    frames = sweep(**change)["frames"]
    assert all(f["peak_indices"] == [] and f["max_abs_pm"] < 1e-9 for f in frames)


@pytest.mark.parametrize("change", [
    dict(width=0), dict(height=float("nan")), dict(receptive=0), dict(force=-1),
    dict(force=float("inf")), dict(separation=-1), dict(separation=60.01), dict(n=12),
])
def test_sweep_rejects_invalid_inputs_and_spacings_that_cannot_rotate(change):
    with pytest.raises(ValueError):
        sweep(**change)


def test_full_sweep_can_touch_plate_edge_but_horizontal_comparison_can_be_wider():
    np.testing.assert_allclose(sweep(separation=60)["frames"][90]["touches_mm"], [[40, 0], [40, 60]])
    _, _, double = skin_comparison.compare(80, 60, 18, 8, 80)
    assert double == [(0, 30, 4), (80, 30, 4)]
    with pytest.raises(ValueError):
        skin_comparison.compare(80, 60, 18, 8, 80, angle_deg=90)
