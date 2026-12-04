import json

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from fiber_robotics_sim import skin_comparison as comparison


def test_same_load_centroid_and_four_corner_ambiguity():
    cases, _, _ = comparison.compare(80, 60, 18, 10, 32)
    for c in cases:
        assert (
            c["single"]["true_total_force_n"] == c["double"]["true_total_force_n"] == 10
        )
        np.testing.assert_allclose(
            c["single"]["true_centroid_mm"], c["double"]["true_centroid_mm"]
        )
        np.testing.assert_allclose(
            c["single"]["sensor_positions_mm"], c["double"]["sensor_positions_mm"]
        )
    _, single, double = comparison.compare(80, 60, 18, 10, 32)
    signals = comparison.figures(cases[0], single, double, 80, 60)[1]
    assert signals.layout.yaxis.range[0] == 0
    assert signals.layout.yaxis.range[1] > 0.03
    assert cases[0]["maximum"] < 1e-12
    assert cases[1]["maximum"] > 1e-4


def test_coincident_hypotheses_and_contact_bounds():
    cases, _, _ = comparison.compare(40, 30, 6, 6, 0)
    for c in cases:
        np.testing.assert_allclose(
            c["single"]["compensated_shift_nm"], c["double"]["compensated_shift_nm"]
        )
    _, _, contacts = comparison.compare(40, 30, 6, 6, 32)
    assert all(0 <= x <= 40 and 0 <= y <= 30 for x, y, _ in contacts)


def test_page_toggle_and_zero_load():
    app = AppTest.from_file("app.py", default_timeout=30).run()
    before = app.selectbox(key="eskin_contact_mode").value
    app.checkbox(key="skin_compare_enabled").check().run()
    assert not app.exception
    assert app.selectbox(key="eskin_contact_mode").value == before
    app.slider(key="eskin_touch1_force").set_value(0).run()
    assert not app.exception
    assert any("当前总载荷为零" in x.value for x in app.info)


def test_rotation_preset_and_committed_angle_use_the_same_comparison():
    app = AppTest.from_file("app.py", default_timeout=45).run()
    app.selectbox(key="quick_experiment").set_value("FBG 光学皮肤").run()
    app.checkbox(key="skin_compare_enabled").check().run()
    app.checkbox(key="skin_rotation_standard").check().run()
    app.slider(key="skin_compare_angle").set_value(90).run()
    assert not app.exception
    scene = next(x for x in app.get("component_instance") if "skin_rotation" in x.proto.component_name)
    args = json.loads(scene.proto.json_args)
    assert args["angle_deg"] == 90
    assert app.slider(key="eskin_touch1_force").value == 6.0
    table = next(x.value for x in app.dataframe if "最大通道差 (nm)" in x.value)
    assert table.loc[table["通道数"] == 8, "最大通道差 (nm)"].iloc[0] == pytest.approx(0, abs=1e-12)
    assert table.loc[table["通道数"] == 16, "最大通道差 (nm)"].iloc[0] * 1000 == pytest.approx(1.6133, abs=0.001)


def test_long_horizontal_pair_preserves_spacing_when_full_rotation_cannot_fit():
    app = AppTest.from_file("app.py", default_timeout=45).run()
    app.selectbox(key="quick_experiment").set_value("FBG 光学皮肤").run()
    app.checkbox(key="skin_compare_enabled").check().run()
    app.slider(key="skin_compare_angle").set_value(45).run()
    app.slider(key="skin_compare_separation").set_value(0.8).run()
    assert not app.exception
    angle = app.slider(key="skin_compare_angle")
    assert angle.disabled and angle.value == 0
    assert not any("skin_rotation" in x.proto.component_name for x in app.get("component_instance"))
    assert any("水平对照" in msg.value for msg in app.info)
