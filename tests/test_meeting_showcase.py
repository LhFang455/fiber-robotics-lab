from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from fiber_robotics_sim import experiments, meeting_showcase as meeting

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_joint_temperature_compensation_and_limb_gradient_expose_different_limits():
    clean = meeting.run_case("joint", meeting.parameters("joint", {"temperature": 0.0}))
    heated = meeting.run_case("joint", meeting.parameters("joint", {"temperature": 20.0}))
    assert heated["uncompensated_angle_deg"] > clean["uncompensated_angle_deg"]
    assert heated["estimated_angle_deg"] == pytest.approx(clean["estimated_angle_deg"])
    baseline = meeting.run_case("shape", meeting.parameters("shape"))
    gradient = meeting.run_case("shape", meeting.parameters("shape", {"gradient": 8.0}))
    assert gradient["tip_error_mm"] > baseline["tip_error_mm"] + 0.1
    assert gradient["twist_source"] == "known_prior"
    changed = meeting.parameters("joint")
    changed["length_mm"] = 100.0
    assert meeting.parameters("joint")["length_mm"] == experiments.PRESETS["理想标定"]["length_mm"]


def test_hand_force_foot_reliability_and_feedback_delay():
    low = meeting.run_case("hand", meeting.parameters("hand", {"force": 2.0}))
    high = meeting.run_case("hand", meeting.parameters("hand", {"force": 4.0}))
    assert sum(high["estimated_touch_n"]) == pytest.approx(2 * sum(low["estimated_touch_n"]))
    assert meeting.run_case("foot", meeting.parameters("foot"))["reliable_cop"]
    for case in ("摆动期", "通道失效"):
        assert not meeting.run_case("foot", meeting.parameters("foot", {"foot_case": case}))["reliable_cop"]
    fast = meeting.run_case("chain", meeting.parameters("chain", {"window": 1}))
    slow = meeting.run_case("chain", meeting.parameters("chain", {"window": 15}))
    assert slow["filter_delay_ms"] > fast["filter_delay_ms"]


def test_route_migrates_old_session_and_preserves_lab_state_until_explicit_transfer():
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["meeting_step"] = "② 单点接触"
    app.session_state["meeting_settings"] = {"x": 52.0, "count": 16}
    app.session_state["meeting_enabled"] = True
    app.run()
    assert not app.exception
    assert app.radio(key="meeting_step").value == meeting.STEPS[0]
    headings = [e.value for e in app.subheader]
    assert headings.index("引导式实验路线") < headings.index("机器人光纤感知 · 关节、肢体与手足")
    assert not next(e for e in app.expander if e.label == "机器人应用座谈 · 可选展示链路").proto.expanded
    app.slider(key="global_temperature").set_value(18.0)
    app.slider(key="eskin_touch1_x").set_value(35.0)
    app.button(key="meeting_next").click().run()
    app.slider(key="meeting_angle").set_value(62.0).run()
    assert not app.exception
    assert app.slider(key="global_temperature").value == 18.0
    assert app.slider(key="eskin_touch1_x").value == 35.0
    app.button(key="meeting_full_lab").click().run()
    assert not app.exception
    assert app.session_state["foundation_navigation"] == "弯曲标定与诊断"
    assert app.slider(key="hand_bend_angle").value == 62.0
    assert app.slider(key="global_temperature").value == 20.0
    app.button(key="meeting_return").click().run()
    assert app.radio(key="meeting_step").value == meeting.STEPS[1]
    assert app.slider(key="meeting_angle").value == 62.0
    app.radio(key="meeting_step").set_value(meeting.STEPS[2]).run()
    app.radio(key="meeting_gradient").set_value(8.0).run()
    app.button(key="meeting_related_结构健康").click().run()
    assert app.session_state["structure_navigation"] == "结构健康"
    assert app.slider(key="global_temperature").value == 20.0
    app.button(key="meeting_return").click().run()
    assert not app.exception
    assert app.radio(key="meeting_gradient").value == 8.0
    app.button(key="meeting_full_lab").click().run()
    assert not app.exception
    assert app.session_state["structure_navigation"] == "连续体形状"
    assert app.slider(key="shape_temperature_gradient").value == 8.0
    assert app.slider(key="global_temperature").value == 0.0


def test_hand_foot_feedback_transfer_reset_and_return():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.toggle(key="meeting_enabled").set_value(True).run()
    app.radio(key="meeting_step").set_value(meeting.STEPS[3]).run()
    app.slider(key="meeting_force").set_value(7.0).run()
    app.button(key="meeting_full_lab").click().run()
    assert not app.exception
    assert app.session_state["hand_navigation"] == "材质识别"
    assert app.slider(key="tactile_grip_force").value == 7.0
    assert app.selectbox(key="tactile_material").value == "硬块"
    app.button(key="meeting_return").click().run()
    app.radio(key="meeting_limb").set_value("足底支撑").run()
    app.slider(key="meeting_phase").set_value(90).run()
    app.radio(key="meeting_foot_case").set_value("通道失效").run()
    assert not app.exception
    assert any("不应直接作为平衡控制依据" in w.value for w in app.warning)
    app.button(key="meeting_full_lab").click().run()
    assert not app.exception
    assert app.session_state["foot_navigation"] == "平衡与步态"
    assert app.slider(key="foot_phase").value == 90
    assert app.selectbox(key="global_failed_channel").value == "足底区域 1"
    app.button(key="meeting_return").click().run()
    app.radio(key="meeting_step").set_value(meeting.STEPS[4]).run()
    app.select_slider(key="meeting_window").set_value(15).run()
    assert not app.exception
    assert app.button(key="meeting_next").disabled
    app.button(key="meeting_full_lab").click().run()
    assert not app.exception
    assert app.session_state["foundation_navigation"] == "解调与实验任务"
    assert app.select_slider(key="chain_filter_window").value == 15
    assert app.slider(key="chain_angle").value == 35.0
    app.button(key="meeting_return").click().run()
    assert app.select_slider(key="meeting_window").value == 15
    app.button(key="meeting_reset").click().run()
    assert app.radio(key="meeting_step").value == meeting.STEPS[0]
    app.button(key="meeting_next").click().run()
    assert app.slider(key="meeting_angle").value == 45.0
    assert not app.exception
