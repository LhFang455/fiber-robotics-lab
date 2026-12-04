"""Discussion route for embedded robot sensing, using existing teaching models."""

from copy import deepcopy

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from . import demo_views, experiments, models, visuals

STEPS = ("① 感知神经", "② 关节弯曲", "③ 臂腿形变", "④ 手足受力", "⑤ 反馈与验证")
DEFAULTS = {"angle": 45.0, "temperature": 20.0, "gradient": 0.0,
            "limb": "手部握持", "force": 5.0, "phase": 55, "foot_case": "支撑期", "window": 5}
CONTROL_KEYS = ("meeting_angle", "meeting_temperature", "meeting_gradient", "meeting_limb",
                "meeting_force", "meeting_phase", "meeting_foot_case", "meeting_window", "meeting_animation")
TARGETS = {"joint": "弯曲标定与诊断", "shape": "连续体形状", "hand": "材质识别",
           "foot": "平衡与步态", "chain": "解调与实验任务"}
RELATED = {
    0: (("三维抓取", "查看手—腕—臂的运动与感知场景"), ("结构健康", "查看肢体结构应变与异常定位")),
    1: (("弯曲标定与诊断", "深入温补、冗余通道与标定"),),
    2: (("连续体形状", "查看空间形变与重建误差"), ("结构健康", "刚性臂腿可从结构应变与异常监测另行讨论")),
    3: (("三维抓取", "讨论手指关节与抓持反馈"), ("平衡与步态", "讨论足底载荷和压力中心"),
        ("装配校验", "讨论足部复装后的传力与空载筛查")),
    4: (("解调与实验任务", "深入滤波、状态判据和任务记录"),),
}


def parameters(kind, settings=None):
    values = {**DEFAULTS, **(settings or {})}
    if kind == "joint":
        return {**deepcopy(experiments.PRESETS["理想标定"]),
                "angle_deg": values["angle"], "temperature_c": values["temperature"]}
    if kind == "shape":
        return {**deepcopy(experiments.SHAPE_PRESETS["理想恒曲率"]),
                "core_temperature_gradient_c": values["gradient"]}
    if kind == "hand":
        return {**deepcopy(experiments.TACTILE_PRESETS["硬块对照"]), "grip_force_n": values["force"]}
    if kind == "foot":
        return {**deepcopy(experiments.FOOT_PRESETS["平地中期"]),
                "phase_percent": float(values["phase"]),
                "support": "摆动期" if values["foot_case"] == "摆动期" else "支撑期",
                "failed_zone": 1 if values["foot_case"] == "通道失效" else None, "drift_nm": 0.0}
    if kind == "chain":
        return {**deepcopy(experiments.DEMODULATION_PRESETS["阈值附近噪声"]),
                "filter_window": values["window"], "seed": 17}
    raise ValueError("unknown meeting model")


def run_case(kind, params):
    runners = {"joint": experiments.run_calibration, "shape": experiments.run_shape_experiment,
               "hand": experiments.run_tactile_experiment, "foot": experiments.run_foot_experiment}
    if kind == "chain":
        return models.simulate_demodulation_chain(
            params["angle_deg"], params["temperature_c"], params["sample_rate_hz"],
            params["noise_nm"], params["seed"], filter_window=params["filter_window"],
            control_threshold_deg=params["control_threshold_deg"],
        )
    return runners[kind](params)["results"]


def lab_state(kind, params):
    """Return an explicit same-model transfer, including shared measurement inputs."""
    mapping = {
        "joint": {"angle_deg": "hand_bend_angle", "length_mm": "calibration_length",
                  "fiber_offset_mm": "calibration_offset", "attachment": "calibration_attachment"},
        "shape": {"curvature_per_m": "shape_curvature", "direction_deg": "shape_direction",
                  "twist_per_m": "shape_twist", "length_mm": "shape_length",
                  "core_temperature_gradient_c": "shape_temperature_gradient"},
        "hand": {"material": "tactile_material", "grip_force_n": "tactile_grip_force",
                 "contact_area_percent": "tactile_contact_area", "pattern_noise": "tactile_pattern_noise"},
        "foot": {"terrain": "foot_terrain", "load_n": "foot_load", "support": "foot_support"},
        "chain": {"angle_deg": "chain_angle", "noise_nm": "chain_noise",
                  "filter_window": "chain_filter_window", "control_threshold_deg": "chain_control_threshold",
                  "sample_rate_hz": "global_sample_rate"},
    }
    result = {widget: params[name] for name, widget in mapping[kind].items()}
    result.update(global_temperature=params["temperature_c"], global_seed=params["seed"])
    if kind == "joint":
        reference = params.get("calibrated_offset_mm")
        result.update(calibration_reference_offset=reference, calibration_position_locked=reference is not None)
    if kind != "chain":
        result["global_noise"] = params["noise_nm"]
    if kind in {"joint", "foot"}:
        result["global_failed_channel"] = "足底区域 1" if params.get("failed_zone") == 1 else "无"
        result["global_drift"] = params.get("drift_nm", 0.0)
    if kind == "foot":
        result["foot_phase"] = int(params["phase_percent"])
    return TARGETS[kind], result


def reset():
    st.session_state.meeting_step = STEPS[0]
    st.session_state.meeting_saved_step = STEPS[0]
    st.session_state.meeting_settings = dict(DEFAULTS)
    for key in CONTROL_KEYS:
        st.session_state.pop(key, None)


def move(step):
    index = STEPS.index(st.session_state.get("meeting_step", STEPS[0]))
    st.session_state.meeting_step = STEPS[min(max(index + step, 0), len(STEPS) - 1)]


def bar_comparison(labels, reference, estimate, title, unit):
    figure = go.Figure()
    figure.add_bar(x=labels, y=reference, name="仿真设定 / 参考")
    figure.add_bar(x=labels, y=estimate, name="反演")
    figure.update_layout(title=title, yaxis_title=unit, barmode="group", template="plotly_white",
                         height=330, legend=dict(orientation="h"), margin=dict(t=45, b=40))
    return figure


def _plots(kind, params, result):
    if kind == "joint":
        diagram = models.simulate_finger(params["angle_deg"], params["length_mm"], params["fiber_offset_mm"],
                                         np.asarray([.25, .5, .75]) * params["length_mm"],
                                         params["temperature_c"], params["noise_nm"], params["seed"])
        left, right = st.columns(2)
        left.plotly_chart(visuals.finger_figure(diagram), key="meeting_joint_shape", width="stretch")
        fig = go.Figure()
        fig.add_bar(x=["FBG 1", "FBG 2", "FBG 3"], y=result["raw_shifts_nm"], name="原始波长漂移")
        fig.add_bar(x=["FBG 1", "FBG 2", "FBG 3"], y=result["compensated_shifts_nm"], name="温补后")
        fig.update_layout(title="关节运动中的机械与温度响应", yaxis_title="波长漂移 (nm)", barmode="group", height=330)
        right.plotly_chart(fig, key="meeting_joint_signal", width="stretch")
        a, b, c = st.columns(3)
        a.metric("仿真弯曲角", f"{params['angle_deg']:.1f}°")
        b.metric("未温补反演角", f"{result['uncompensated_angle_deg']:.1f}°")
        c.metric("温补后反演角", f"{result['estimated_angle_deg']:.1f}°")
        st.caption("柔性手指恒曲率模型用于解释应变到角度的关系，不是刚性关节编码器或真实膝肘结构模型；温补使用已知温差，未验证走纤滑移和疲劳。")
    elif kind == "shape":
        figure = go.Figure()
        for key, name, color in (("true_centerline_xyz_mm", "仿真参考中心线", "#1c768f"),
                                  ("estimated_centerline_xyz_mm", "重建中心线", "#d65532")):
            xyz = np.asarray(result[key])
            figure.add_scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines", name=name,
                                line=dict(color=color, width=6))
        figure.update_layout(height=370, scene=dict(aspectmode="data", xaxis_title="x (mm)",
                                                    yaxis_title="y (mm)", zaxis_title="z (mm)"))
        st.plotly_chart(figure, key="meeting_shape", width="stretch")
        a, b, c = st.columns(3)
        a.metric("反演曲率", f"{result['estimated_curvature_per_m']:.2f} 1/m")
        b.metric("中心线 RMSE", f"{result['centerline_rmse_mm']:.3f} mm")
        c.metric("末端误差", f"{result['tip_error_mm']:.3f} mm")
        st.caption("这里借三芯恒曲率模型讨论臂腿中的柔性段或感知构件。不能直接代表完整刚性臂腿；扭转率是已知先验，未由波长独立识别。")
    elif kind == "hand":
        st.plotly_chart(bar_comparison(["拇指", "食指", "中指", "无名指", "小指", "掌心"],
                                      result["ideal_touch_n"], result["estimated_touch_n"],
                                      "五指与掌心的 FBG 分区受力", "通道受力 (N)"), key="meeting_hand", width="stretch")
        a, b = st.columns(2)
        a.metric("输入握持力参数", f"{params['grip_force_n']:.1f} N")
        b.metric("反演通道合力", f"{sum(result['estimated_touch_n']):.2f} N")
        st.caption("复用五指与掌心 FBG 接触模板，只讨论受力通道；不展示材料分类结论，也不是电子皮肤压力场。握持力参数与通道合力并非同一量，未实现真实力矩或抗滑闭环。")
    elif kind == "foot":
        st.plotly_chart(visuals.foot_schematic_figure(np.asarray(result["estimated_zone_loads_n"]), params["terrain"],
                                                     np.asarray(result["estimated_cop_xy"])), key="meeting_foot", width="stretch")
        a, b, c = st.columns(3)
        a.metric("仿真支撑合力", f"{result['true_total_load_n']:.1f} N")
        b.metric("反演合力", f"{result['estimated_total_load_n']:.1f} N")
        c.metric("CoP 状态", "可用于当前模型对照" if result["reliable_cop"] else "不可作为可靠定位")
        if not result["reliable_cop"]:
            st.warning("低载荷或通道失效：图中的估计位置不应直接作为平衡控制依据。")
        st.caption("六区载荷与压力中心（CoP）模型，不是全身重心估计或完整步行动力学；失效通道只演示读数替换，不模拟所有断纤后果。")
    else:
        st.plotly_chart(visuals.demodulation_figure(result), key="meeting_chain", width="stretch")
        a, b, c = st.columns(3)
        a.metric("理论滤波延迟", f"{result['filter_delay_ms']:.1f} ms")
        b.metric("滤波后噪声 RMS", f"{result['filtered_noise_rms_nm']:.4f} nm")
        c.metric("教学阈值输出", str(result["control_command"]))
        st.caption("本页链路使用独立合成波长流，未连接前几步的模型输出。延迟为理论滤波延迟，不包括解调器、通信和执行器；阈值指令不代表物理闭环已实现。")


def render(open_full_lab, open_related):
    if st.session_state.get("meeting_route_version") != 2:
        reset()
        st.session_state.meeting_route_version = 2
    st.subheader("机器人光纤感知 · 关节、肢体与手足")
    if not st.toggle("进入 5 分钟座谈展示", key="meeting_enabled"):
        st.session_state.meeting_was_open = False
        st.caption("感知神经 → 关节弯曲 → 臂腿形变 → 手足受力 → 反馈与验证；可选链路，按需展开。")
        return False
    if not st.session_state.get("meeting_was_open", False):
        st.session_state.meeting_step = st.session_state.get("meeting_saved_step", STEPS[0])
    st.session_state.meeting_was_open = True
    st.session_state.setdefault("meeting_step", st.session_state.get("meeting_saved_step", STEPS[0]))
    selected = st.radio("展示步骤", STEPS, key="meeting_step", horizontal=True)
    st.session_state.meeting_saved_step = selected
    index = STEPS.index(selected)
    st.progress((index + 1) / len(STEPS))
    st.caption("‘感知神经’是机器人内部状态与受力反馈的功能类比，不是生物神经模型。以下均为仿真探索。")
    previous, following, restart = st.columns(3)
    previous.button("← 上一步", key="meeting_previous", disabled=index == 0, on_click=move, args=(-1,), width="stretch")
    following.button("下一步 →", key="meeting_next", disabled=index == len(STEPS) - 1, on_click=move, args=(1,), width="stretch")
    restart.button("重新开始", key="meeting_reset", on_click=reset, width="stretch")
    settings = {**DEFAULTS, **st.session_state.get("meeting_settings", {})}
    if index == 0:
        st.markdown("### 光纤沿机器人结构布置，能补充哪些内部感知？")
        st.write("本项目关注关节、手足与臂腿中的光纤布置，希望把弯曲、形变、受力与状态反馈连接起来。机器人集成仍是本项目的理论与试验方向。")
        st.markdown("**结构运动／受力 → 沿结构布置的光纤 → 波长读数 → 标定与状态估计 → 反馈判据**")
        st.table([
            {"位置": "手指、腕、肘、膝等关节", "希望获得": "弯曲与运动状态", "先问": "走纤路径如何兼顾应变传递与反复运动？"},
            {"位置": "臂腿结构及柔性段", "希望获得": "局部应变、形状或结构异常", "先问": "刚性构件与柔性段分别需要什么标定？"},
            {"位置": "手指／掌部、足部", "希望获得": "分区接触、支撑力与压力中心", "先问": "怎样建立稳定传力、复装与故障判据？"},
            {"位置": "采集与反馈系统", "希望获得": "同步状态、可靠性与响应时延", "先问": "相比已有编码器和力传感器，新增信息如何验证？"},
        ])
        st.info("座谈目标：选一个部位，明确已有方案缺什么，再确定布置、参考测量和最小验证实验。")
        st.caption("范围说明针对本项目，不据此判断整个领域是否已有研究或商业应用；电子皮肤保留为扩展话题。")
    else:
        if index == 1:
            st.markdown("### 关节：运动引起的波长变化怎样转成角度？")
            settings["angle"] = st.slider("仿真弯曲角 (°)", 0.0, 90.0, float(settings["angle"]), 1.0, key="meeting_angle")
            settings["temperature"] = st.radio("温度变化 ΔT (°C)", (0.0, 20.0), index=(0.0, 20.0).index(settings["temperature"]), horizontal=True, key="meeting_temperature")
            kind = "joint"
            question = "经过反复弯折和重新安装后，角度标定是否仍可复用？如何与编码器做独立对照？"
        elif index == 2:
            st.markdown("### 臂腿：沿结构的形变信息，怎样变成空间状态？")
            settings["gradient"] = st.radio("芯间温度梯度 (°C/芯)", (0.0, 8.0), index=(0.0, 8.0).index(settings["gradient"]), horizontal=True, key="meeting_gradient")
            st.caption("同一 150 mm 恒曲率段、8 1/m、35° 弯曲方向；只改变芯间温差，观察误差。")
            kind = "shape"
            question = "实际臂腿需要局部应变还是整段形状？走纤、固定和温度差异如何影响可观测量？"
        elif index == 3:
            st.markdown("### 手足：分区受力如何支持抓持与支撑判断？")
            choices = ("手部握持", "足底支撑")
            settings["limb"] = st.radio("观察部位", choices, index=choices.index(settings["limb"]), horizontal=True, key="meeting_limb")
            if settings["limb"] == "手部握持":
                settings["force"] = st.slider("握持力参数 (N)", 1.0, 10.0, float(settings["force"]), .5, key="meeting_force")
                kind = "hand"
            else:
                settings["phase"] = st.slider("支撑相位 (%)", 0, 100, int(settings["phase"]), key="meeting_phase")
                cases = ("支撑期", "摆动期", "通道失效")
                settings["foot_case"] = st.radio("足部工况", cases, index=cases.index(settings["foot_case"]), horizontal=True, key="meeting_foot_case")
                kind = "foot"
            question = "传力结构和光纤如何解耦运动与接触？低载荷、复装或单通道失效时，反馈应怎样降级？"
        else:
            st.markdown("### 反馈：测得信号以后，还缺哪些闭环条件？")
            settings["window"] = st.select_slider("滤波窗口（采样点）", options=(1, 5, 15), value=settings["window"], key="meeting_window")
            kind = "chain"
            question = "系统允许多大延迟、漂移和误判？先证明感知可靠，还是验证它能改善某个机器人任务？"
        st.session_state.meeting_settings = settings
        params = parameters(kind, settings)
        result = run_case(kind, params)
        _plots(kind, params, result)
        st.success("讨论问题：" + question)
        if kind != "chain":
            with st.expander("三维过程示意（可选）"):
                if st.toggle("加载三维示意", key="meeting_animation"):
                    demo_kind = {"joint": "fbg", "shape": "shape", "hand": "tactile", "foot": "foot"}[kind]
                    demo_views.render_demo_panel(demo_kind, params, instance_key=f"meeting-{kind}", context="meeting")
                    st.caption("播放帧与上方静态参数不同；点击模型‘当前参数’对照。动画不代表实测或机器人控制。")
        st.button("载入当前算例，进入对应完整实验", key="meeting_full_lab", on_click=open_full_lab, args=(kind, params), width="stretch")
        st.caption("载入将覆盖目标页相关输入，并同步该模型所需的公共温度、噪声、种子等条件；其他页面会读取新的公共条件。只想浏览可使用下方相关入口。")
        if index == 4:
            st.table([
                {"验证环节": "单部位台架", "建议": "先选一个关节、结构段或手足传力单元", "待确定": "走纤与固定、参考角度／位移／力测量"},
                {"验证环节": "重复与环境", "建议": "重复运动、卸载、重新安装和温度变化", "待确定": "误差、滞后、漂移、循环次数与失效判据"},
                {"验证环节": "任务与分工", "建议": "与现有传感方案比较，再评估反馈收益", "待确定": "任务指标、同步与延迟、双方设备和职责"},
            ])
            st.caption("这些是拟议验证内容，不是已完成的实物试验或生产应用证明。")
    st.markdown("#### 相关实验 · 按讨论需要展开")
    for section, purpose in RELATED[index]:
        left, right = st.columns([2, 3])
        left.button(f"打开{section}", key=f"meeting_related_{section}", on_click=open_related, args=(section,), width="stretch")
        right.caption(purpose)
    st.caption("相关入口只切换实验，不传递参数；可从侧栏返回原步骤。各段是相关的独立模型，还未形成统一机器人数据链。")
    if index in (0, 4):
        with st.expander("补充方向：电子皮肤与表面触觉"):
            st.caption("表面压力、触觉阵列可作为扩展对照；本链路重点是关节、肢体和手足中的感知布置。")
            st.button("打开光学皮肤（补充）", key="meeting_related_skin_extra", on_click=open_related, args=("FBG 光学皮肤",))
    return True
