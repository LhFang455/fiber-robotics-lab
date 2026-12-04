"""Spatial sample inspector for existing distributed models; no interpolation."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from .foot_inspector import selection_value
from . import models


def sample(record, index):
    r = record["results"]
    x = float(r["profile_position_mm"][index])
    v = r["profile_value"][index]
    return dict(
        id=f"D-{x:.3f}mm",
        position=x,
        value=float(v) if np.isfinite(v) else None,
        unit=r["unit"],
    )


def figures(record, index):
    r = record["results"]
    x = r["profile_position_mm"]
    values = r["profile_value"]
    spatial = go.Figure(
        go.Scatter(
            x=x,
            y=[0] * len(x),
            customdata=list(range(len(x))),
            mode="markers",
            marker=dict(
                size=10,
                color=["#ffcf69" if i == index else "#64ccc5" for i in range(len(x))],
            ),
            unselected=dict(marker=dict(opacity=1)),
            hovertemplate="采样位置 %{x:.2f} mm<extra></extra>",
        )
    )
    spatial.add_shape(
        type="line",
        x0=0,
        x1=record["parameters"]["fiber_length_mm"],
        y0=0,
        y1=0,
        line=dict(color="#59788d", width=6),
        layer="below",
    )
    profile = go.Figure(
        go.Scatter(
            x=x,
            y=[v if np.isfinite(v) else None for v in values],
            customdata=list(range(len(x))),
            mode="lines+markers",
            connectgaps=False,
            marker=dict(
                size=8,
                color=["#ffcf69" if i == index else "#64ccc5" for i in range(len(x))],
            ),
            line=dict(color="#64ccc5"),
            hovertemplate="位置 %{x:.2f} mm<br>值 %{y:.4f} "
            + r["unit"]
            + "<extra></extra>",
        )
    )
    for fig in (spatial, profile):
        fig.add_vline(x=x[index], line_color="#ffcf69", line_dash="dash")
        if r["localization_valid"]:
            fig.add_vline(
                x=r["estimated_event_position_mm"],
                line_color="#e99a66",
                line_dash="dot",
            )
        fig.update_layout(
            template="plotly_dark",
            showlegend=False,
            clickmode="event+select",
            xaxis=dict(
                title="光纤轴向位置 (mm)",
                range=[0, record["parameters"]["fiber_length_mm"]],
            ),
            margin=dict(l=50, r=15, t=45, b=40),
        )
    spatial.update_layout(
        title="光纤采样位置 · 点击选取",
        height=200,
        yaxis=dict(visible=False, range=[-0.4, 0.4]),
    )
    profile.update_layout(
        title="空间剖面 · 点击采样点",
        height=320,
        yaxis_title=r["observable"] + " (" + r["unit"] + ")",
    )
    return spatial, profile


def waveform(result, index):
    x = np.asarray(result["position_mm"])
    time = np.asarray(result["time_s"])
    amplitude = np.asarray(result["amplitude"])
    if amplitude.shape != (len(time), len(x)):
        raise ValueError("DAS 时间与距离维度不匹配")
    y = amplitude[:, index]
    fig = go.Figure(
        go.Scatter(
            x=time,
            y=[float(v) if np.isfinite(v) else None for v in y],
            mode="lines+markers",
            connectgaps=False,
            line=dict(color="#ffcf69"),
            marker=dict(size=4),
        )
    )
    fig.update_layout(
        title=f"DAS：{x[index]:.2f} mm 处的时间波形",
        template="plotly_dark",
        height=300,
        xaxis_title="模型相对时间 (s)",
        yaxis_title="振动幅值 (a.u.)",
        margin=dict(l=50, r=15, t=45, b=40),
    )
    return fig


def spectrum(result, index, sample_rate_hz):
    samples = np.asarray(result["amplitude"])[:, index]
    count = len(samples)
    bins = np.fft.rfftfreq(count, d=1 / sample_rate_hz)
    magnitude = np.abs(np.fft.rfft(samples)) / count
    magnitude[1:(count + 1) // 2] *= 2  # The DC and even-length Nyquist bins have no negative-frequency partners.
    fig = go.Figure(go.Scatter(x=bins, y=magnitude, mode="lines+markers", line=dict(color="#64ccc5")))
    if np.ptp(samples) > 1e-12:
        peak = int(np.argmax(magnitude))
        fig.add_scatter(x=[bins[peak]], y=[magnitude[peak]], mode="markers+text",
                        marker=dict(size=9, color="#ffcf69"), text=[f"{bins[peak]:.2f} Hz"],
                        textposition="top center")
    else:
        fig.add_annotation(x=0.5, y=0.85, xref="paper", yref="paper", showarrow=False,
                           text="该位置的采样波形近乎恒定，无法辨认振动主峰。")
    fig.update_layout(
        title=f"DAS：{result['position_mm'][index]:.2f} mm 处的单边幅度谱",
        template="plotly_dark", height=300, showlegend=False,
        xaxis=dict(title="频率 (Hz)", range=[0, sample_rate_hz / 2]),
        yaxis_title="单边 FFT 幅值 (a.u.)", margin=dict(l=50, r=15, t=45, b=40),
    )
    return fig


def das_comparison_figures(parameters, current, index, compare_rate):
    """Sample the same modeled event twice and plot the same spatial column on common axes."""
    rate = parameters["sample_rate_hz"]
    comparison, _ = models.simulate_distributed_mechanism(
        parameters["mode"], parameters["fiber_length_mm"], parameters["event_position_mm"],
        parameters["event_strength"], compare_rate,
    )
    comparison = models.decimate_distributed_result(comparison, parameters["spatial_spacing_mm"])
    if not np.array_equal(current["position_mm"], comparison["position_mm"]):
        raise ValueError("DAS 对照的空间采样位置不一致")
    pairs = [(waveform(data, index), spectrum(data, index, hz))
             for data, hz in ((current, rate), (comparison, compare_rate))]
    amplitude = max(np.max(np.abs(wave.data[0].y)) for wave, _ in pairs)
    fft_max = max(max(spec.data[0].y) for _, spec in pairs)
    wave_limit = 1.12 * amplitude if amplitude > 1e-12 else 1.0
    fft_limit = 1.2 * fft_max if fft_max > 1e-12 else 1.0
    half_window = models.DAS_WINDOW_S / 2
    max_frequency = max(rate, compare_rate) / 2
    for (wave, spec), hz in zip(pairs, (rate, compare_rate), strict=True):
        wave.update_layout(title="时间波形", xaxis_range=[-half_window, half_window],
                           yaxis_range=[-wave_limit, wave_limit])
        spec.update_layout(title="单边幅度谱", xaxis_range=[0, max_frequency], yaxis_range=[0, fft_limit])
        if hz / 2 < max_frequency:
            spec.add_vrect(x0=hz / 2, x1=max_frequency, fillcolor="rgba(130,145,159,0.20)",
                           line_width=0, layer="below")
    return pairs


def render_das_comparison(parameters, current, index):
    rate = parameters["sample_rate_hz"]
    options = [hz for hz in models.SAMPLE_RATES_HZ if hz != rate]
    if st.session_state.get("das_compare_rate") not in options:
        st.session_state.das_compare_rate = max(options)
    st.markdown("#### DAS 双采样率对照")
    compare_rate = st.selectbox("对照采样率 (Hz)", options, key="das_compare_rate")
    position = current["position_mm"][index]
    st.caption(f"两列取自同一 {position:.2f} mm 测点和同一 {models.DAS_CARRIER_HZ:g} Hz 振动事件。"
               "两列坐标范围相同。金色频点标出采样数据的 FFT 主峰，灰区超出该列的奈奎斯特频率。")
    charts = das_comparison_figures(parameters, current, index, compare_rate)
    settings = (
        (rate, f"当前采样 · {rate:g} Hz", "distributed_time_view", "distributed_spectrum_view"),
        (compare_rate, f"对照采样 · {compare_rate:g} Hz", "distributed_compare_time", "distributed_compare_spectrum"),
    )
    for column, (wave, spec), (hz, title, time_key, spectrum_key) in zip(st.columns(2), charts, settings, strict=True):
        with column:
            st.markdown(f"**{title}**")
            st.caption(f"{len(wave.data[0].x)} 个样本 · 时间间隔 {1000/hz:g} ms · 奈奎斯特频率 {hz/2:g} Hz")
            st.plotly_chart(wave, key=time_key, config={"displayModeBar": False})
            st.plotly_chart(spec, key=spectrum_key, config={"displayModeBar": False})
            if hz / 2 < models.DAS_CARRIER_HZ:
                folded = abs((models.DAS_CARRIER_HZ + hz / 2) % hz - hz / 2)
                st.warning(f"此采样率下的理论折叠频率为 {folded:g} Hz。")


def render(record, result):
    st.markdown("#### 分布式位置与信号观察器")
    st.caption(
        "模拟数据 · 光纤按轴向距离展开，不代表真实铺设路径。D 编号使用实际采样位置；圆点为原模型保留下来的空间样本，连线不代表新增测量或插值结果。"
    )
    r = record["results"]
    count = len(r["profile_position_mm"])
    st.session_state.setdefault("distributed_inspect_index", 0)
    if st.session_state.distributed_inspect_index >= count:
        st.session_state.distributed_inspect_index = count - 1

    def pick(key):
        v = selection_value(st.session_state.get(key, {}))
        if isinstance(v, int) and 0 <= v < count:
            st.session_state.distributed_inspect_index = v

    index = st.select_slider(
        "查看空间采样点",
        options=list(range(count)),
        key="distributed_inspect_index",
        format_func=lambda i: f"{r['profile_position_mm'][i]:.2f} mm",
    )
    c = sample(record, index)
    a, b = st.columns(2)
    a.metric("选中位置", f"{c['position']:.2f} mm")
    b.metric(
        r["observable"] + " · 选中值",
        "缺测" if c["value"] is None else f"{c['value']:.4f} {c['unit']}",
    )
    spacing = np.diff(r["profile_position_mm"])
    st.caption(
        f"{c['id']} · 第 {index + 1}/{count} 个样本。实际相邻距离 {spacing.min():.3f}～{spacing.max():.3f} mm；金色线标记当前选择，橙色点线仅在原模型存在有效定位时显示。采样间隔不等同于仪器空间分辨率。"
    )
    spatial, profile = figures(record, index)
    st.plotly_chart(
        spatial,
        key="distributed_space_pick",
        on_select=lambda: pick("distributed_space_pick"),
        selection_mode="points",
        config={"displayModeBar": False},
    )
    st.plotly_chart(
        profile,
        key="distributed_profile_pick",
        on_select=lambda: pick("distributed_profile_pick"),
        selection_mode="points",
        config={"displayModeBar": False},
    )
    if record["parameters"]["mode"] == "φ-OTDR / DAS":
        np.testing.assert_allclose(result["position_mm"], r["profile_position_mm"])
        render_das_comparison(record["parameters"], result, index)
    st.caption(
        r["model_note"]
        + " 本观察器只读取已有模拟结果，不接入上传数据，也不改变原定位算法。"
    )
