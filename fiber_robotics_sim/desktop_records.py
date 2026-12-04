"""Portable desktop experiment files. Save model inputs and rebuild calculated results."""

from datetime import datetime
import json

import streamlit as st

from . import experiments
from .models import MULTICORE_NODE_COUNT, SAMPLE_RATES_HZ

CALIBRATION, HEALTH, GRASP, OPTICAL = "弯曲标定与诊断", "结构健康", "三维抓取", "偏振与干涉"
SHAPE = "连续体形状"
DISTRIBUTED = "分布式感知"
FORMAT = "fiber-robotics-lab/desktop-experiment"
MAX_BYTES = 128 * 1024


def number(low, high, *, integer=False):
    def validate(value):
        if type(value) not in (int, float) or not low <= value <= high or (integer and type(value) is not int):
            raise ValueError("数值超出实验范围")
        return int(value) if integer else float(value)
    return validate


def choice(*allowed):
    def validate(value):
        if type(value) is not type(allowed[0]) or value not in allowed:
            raise ValueError("无法识别的实验选项")
        return value
    return validate


def vector(*validators):
    def validate(values):
        if not isinstance(values, (list, tuple)) or len(values) != len(validators):
            raise ValueError("姿态维数不符")
        return tuple(check(v) for check, v in zip(validators, values, strict=True))
    return validate


flag = choice(False, True)
offset = number(-2, 2)
world = number(-3, 3)
reach = (number(-3, 5), world, world)  # The search step can reach 2 units beyond the target.
arm = (number(-20, 100), number(-100, 40), number(-70, 70))
joint = number(0, 110)
digits = ("thumb", "index", "middle", "ring", "little")
finger_keys = [[f"three_d_{digit}_{link}" for link in (("mcp", "ip") if digit == "thumb" else ("mcp", "pip", "dip"))]
               for digit in digits]
COMMON = {
    "global_temperature": number(-20, 50), "global_noise": number(0, .02),
    "global_drift": number(0, .02), "global_sample_rate": choice(*SAMPLE_RATES_HZ),
    "global_failed_channel": choice("无", "手部 FBG 1", "手部 FBG 2", "手部 FBG 3", "足底区域 1"),
    "global_seed": number(0, 2**32-1, integer=True),
}
FIELDS = {
    DISTRIBUTED: {
        "distributed_mode": choice(*experiments.DISTRIBUTED_MODES), "distributed_preset": choice(*experiments.DISTRIBUTED_PRESETS),
        "distributed_fiber_length": number(100, 800), "distributed_event_position": number(0, 800),
        "distributed_event_strength": number(0, 1000), "distributed_spatial_spacing": number(2, 40, integer=True),
        "distributed_inspect_index": number(0, float("inf"), integer=True),
        "distributed_compare_all": flag, "show_distributed_demo": flag,
        "distributed_comp_strain": number(0, 800), "distributed_comp_ambient": number(-10, 10),
        "distributed_comp_rise": number(0, 30), "distributed_comp_noise": number(0, 2),
    },
    SHAPE: {
        "shape_curvature": number(0, 20), "shape_direction": number(0, 359), "shape_twist": number(-20, 20),
        "shape_length": number(50, 300), "shape_temperature_gradient": number(-20, 20),
        "shape_preset": choice(*experiments.SHAPE_PRESETS), "show_shape_demo": flag,
        "shape_inspect_core": choice(0, 1, 2), "shape_inspect_node": number(0, MULTICORE_NODE_COUNT-1, integer=True),
        "shape_inspect_reference": flag,
    },
    CALIBRATION: {
        "hand_bend_angle": number(-100, 100), "calibration_length": number(40, 140), "calibration_offset": offset,
        "calibration_reference_offset": lambda v: None if v is None else offset(v),
        "calibration_attachment": choice(*experiments.ATTACHMENT_GAINS), "calibration_preset": choice(*experiments.PRESETS),
        "calibration_redundant_angle": number(-90, 90), "calibration_fault_mode": choice("无", "漂移", "断纤", "噪声增大"),
        "calibration_fault_channel": number(1, 4, integer=True), "calibration_contact_position": number(0, 70),
        "calibration_contact_force": number(0, 10), "calibration_influence_width": number(5, 25), "show_fbg_demo": flag,
    },
    HEALTH: {
        "arm_load": number(0, 160), "anomaly_position": number(0, 520), "anomaly_severity": number(0, 1),
        "arm_fbg_count": choice(4, 6, 8), "health_reference_mm": number(0, 520),
        "health_inspect_channel": number(0, 7, integer=True), "health_inspect_reference": flag,
        "health_preset": choice(*experiments.HEALTH_PRESETS), "show_health_demo": flag,
    },
    OPTICAL: {
        "optical_stress": number(0, 250), "optical_twist": number(-90, 90),
        "optical_gyro_rate": number(-180, 180), "optical_pressure": number(0, 1),
        "optical_cavity_um": number(10, 60), "optical_preset": choice(*experiments.OPTICAL_PRESETS),
        "optical_demo_mechanism": choice(*experiments.OPTICAL_MECHANISMS), "show_optical_demo": flag,
    },
    GRASP: {
        **{key: joint for chain in finger_keys for key in chain},
        **dict(zip(("three_d_shoulder", "three_d_elbow", "three_d_wrist"), arm, strict=True)),
        **{f"three_d_can_{axis}": world for axis in "xyz"},
        **{f"three_d_reach_{axis}": check for axis, check in zip("xyz", reach, strict=True)},
        "three_d_previous_target": vector(world, world, world), "three_d_previous_reach": vector(*reach),
        "three_d_previous_arm_joints": vector(*arm),
        "three_d_previous_finger_joints": vector(*(vector(*[joint]*len(chain)) for chain in finger_keys)),
        "three_d_task_phase": choice("未启动", "寻找目标", "对准目标", "闭合抓取", "搬运目标", "松开并放置", "完成", "抓取失败"),
        "three_d_action": choice("三维张开", "三维握拳", "三维初始"),
        "three_d_drag_enabled": flag, "three_d_drag_axis": choice("X", "Y", "Z"),
        "thumb_inspector_enabled": flag, "smooth_animation": flag, "three_d_repeat_samples": choice(20, 50, 100, 200),
        "three_d_inspect_channel": choice("拇指", "食指", "中指", "无名指", "小指", "掌心"),
    },
}
BASELINES = {CALIBRATION: "calibration_baseline", HEALTH: "health_baseline", OPTICAL: "optical_baseline",
             SHAPE: "shape_baseline", DISTRIBUTED: "distributed_baseline"}
DISTRIBUTED_INPUTS = {
    "mode": "distributed_mode", "fiber_length_mm": "distributed_fiber_length",
    "event_position_mm": "distributed_event_position", "event_strength": "distributed_event_strength",
    "spatial_spacing_mm": "distributed_spatial_spacing", "sample_rate_hz": "global_sample_rate",
}
SHAPE_INPUTS = {
    "curvature_per_m": "shape_curvature", "direction_deg": "shape_direction", "twist_per_m": "shape_twist",
    "length_mm": "shape_length", "core_temperature_gradient_c": "shape_temperature_gradient",
    "temperature_c": "global_temperature", "noise_nm": "global_noise", "seed": "global_seed",
}
HEALTH_INPUTS = {"load_n": "arm_load", "anomaly_position_mm": "anomaly_position", "anomaly_severity": "anomaly_severity",
                 "sensor_count": "arm_fbg_count", "temperature_c": "global_temperature", "noise_nm": "global_noise",
                 "seed": "global_seed"}
OPTICAL_INPUTS = {"stress_mpa": "optical_stress", "twist_deg": "optical_twist", "gyro_rate_deg_s": "optical_gyro_rate",
                  "pressure_mpa": "optical_pressure", "cavity_um": "optical_cavity_um", "temperature_c": "global_temperature"}
BASELINE_MODELS = {HEALTH: (HEALTH_INPUTS, experiments.run_health_experiment),
                   OPTICAL: (OPTICAL_INPUTS, experiments.run_optical_experiment),
                   SHAPE: (SHAPE_INPUTS, experiments.run_shape_experiment),
                   DISTRIBUTED: (DISTRIBUTED_INPUTS, experiments.run_distributed_experiment)}


def checked_fields(values, fields):
    if not isinstance(values, dict) or values.keys() != fields.keys():
        raise ValueError("实验参数不完整或无法识别")
    return {key: validate(values[key]) for key, validate in fields.items()}


def record_fields(page, state):
    fields = COMMON | FIELDS[page]
    if page == DISTRIBUTED and state.get("distributed_mode") == "φ-OTDR / DAS":
        fields["das_compare_rate"] = COMMON["global_sample_rate"]
    return fields


def encode(page, state):
    fields = record_fields(page, state)
    # The axis selector only mounts after the close-up has been enabled.
    controls = {key: (state.get(key, "X") if key == "three_d_drag_axis" else state[key]) for key in fields}
    baseline = state.get(BASELINES[page]) if page in BASELINES else None
    doc = {"format": FORMAT, "version": 1, "experiment": page, "controls": checked_fields(controls, fields),
           "baseline": baseline["parameters"] if baseline is not None else None}
    return json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")


def decode(data):
    if len(data) > MAX_BYTES:
        raise ValueError("文件过大")
    try:
        doc = json.loads(data.decode("utf-8-sig"))
    except (UnicodeError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("无法读取 JSON") from exc
    if (not isinstance(doc, dict) or doc.get("format") != FORMAT or type(doc.get("version")) is not int
            or doc["version"] != 1 or not isinstance(doc.get("experiment"), str) or doc["experiment"] not in FIELDS
            or not isinstance(doc.get("controls"), dict) or "baseline" not in doc):
        raise ValueError("无法识别的存档格式或版本")
    page = doc["experiment"]
    fields = record_fields(page, doc["controls"])
    values = checked_fields(doc["controls"], fields)
    if page == DISTRIBUTED:
        if values.get("das_compare_rate") == values["global_sample_rate"]:
            raise ValueError("两档 DAS 采样率必须不同")
        params = {name: values[key] for name, key in DISTRIBUTED_INPUTS.items()}
        params["event_position_mm"] = min(params["event_position_mm"], params["fiber_length_mm"])
        positions = experiments.run_distributed_experiment(params)["results"]["profile_position_mm"]
        if values["distributed_inspect_index"] >= len(positions):
            raise ValueError("所选测点超出本次空间采样范围")
        values.setdefault("das_compare_rate", None)
    baseline = doc["baseline"]
    if page == CALIBRATION:
        values["calibration_position_locked"] = values["calibration_reference_offset"] is not None
        values[BASELINES[page]] = experiments.run_calibration(baseline) if baseline is not None else None
    elif page in BASELINE_MODELS:
        if baseline is not None:
            inputs, calculate = BASELINE_MODELS[page]
            validators = {name: fields[key] for name, key in inputs.items()}
            if page == SHAPE:
                validators["core_radius_um"] = number(experiments.SHAPE_CORE_RADIUS_UM, experiments.SHAPE_CORE_RADIUS_UM)
            parameters = checked_fields(baseline, validators)
            if page == DISTRIBUTED and parameters["event_position_mm"] > parameters["fiber_length_mm"]:
                raise ValueError("基线事件位置超出光纤长度")
            baseline = calculate(parameters)
        values[BASELINES[page]] = baseline
    elif baseline is not None:
        raise ValueError("三维抓取存档包含未知基线")
    else:
        values["three_d_fist_profile_version"] = 4
    return page, values


def render_save(slot, page):
    if slot is not None:
        filename = f"{page}_{datetime.now():%Y%m%d_%H%M%S}.json"
        slot.download_button("保存当前实验", encode(page, st.session_state), filename, "application/json",
                             key=f"desktop_save_{page}", on_click="ignore")


def render_open(navigate):
    state = st.session_state
    revision = state.get("_desktop_record_revision", 0)
    upload_key = f"desktop_open_record_{revision}"

    def open_file():
        uploaded = state[upload_key]
        if uploaded is None:
            state.pop("_desktop_record_notice", None)
            return
        try:
            restored_page, values = decode(uploaded.getvalue())
        except ValueError:
            state["_desktop_record_notice"] = ("error", "无法打开此实验存档。请选择本程序保存的完整 JSON 文件（最大 128 KB）。")
            return
        state.update(values)
        navigate(restored_page)
        state["_desktop_record_revision"] = revision + 1
        state["_desktop_record_notice"] = ("success", "已恢复实验，可继续操作。")

    with st.expander("实验存档", expanded=False):
        st.caption("可在弯曲标定、连续体形状、结构健康、三维抓取、分布式感知和偏振与干涉页顶部保存实验，在这里打开存档继续。")
        st.file_uploader("打开本机实验存档", type=["json"], max_upload_size=1,
                         key=upload_key, on_change=open_file)
        notice = state.pop("_desktop_record_notice", None)
        if notice:
            (st.success if notice[0] == "success" else st.error)(notice[1])
