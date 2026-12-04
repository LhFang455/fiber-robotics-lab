"""Move a simulated defect along the existing axial FBG array."""

from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component

from . import experiments, i18n_streamlit

LENGTH_MM = 520
STEP_MM = 5
_HERE = Path(__file__).resolve().parent
_SCENE_KEY = "health_defect_scene"


@st.cache_data(show_spinner=False, max_entries=24)
def position_sweep(*, load_n, anomaly_severity, sensor_count, temperature_c, noise_nm, seed):
    """Keep the same noise realization and acquisition conditions at every position."""
    params = dict(load_n=load_n, anomaly_severity=anomaly_severity, sensor_count=sensor_count,
                  temperature_c=temperature_c, noise_nm=noise_nm, seed=seed)
    frames = []
    for position in range(0, LENGTH_MM + 1, STEP_MM):
        result = experiments.run_health_experiment({**params, "anomaly_position_mm": position})["results"]
        valid = result["localization_valid"]
        frames.append(dict(wavelength_pm=[v * 1000 for v in result["wavelength_shifts_nm"]],
                           suspected_mm=result["suspected_location_mm"] if valid else None,
                           uncertainty_mm=result["location_uncertainty_mm"] if valid else None))
    return dict(length_mm=LENGTH_MM, step_mm=STEP_MM, sensor_mm=result["sensor_positions_mm"],
                severity=anomaly_severity, frames=frames)


def committed_position(event):
    if not isinstance(event, dict) or not event.get("event_id"):
        return None
    value = event.get("position_mm")
    if type(value) is int and 0 <= value <= LENGTH_MM and value % STEP_MM == 0:
        return value
    return None


def _accept_drag():
    position = committed_position(st.session_state.get(_SCENE_KEY))
    if position is not None:
        st.session_state.anomaly_position = float(position)


def _pin_position():
    st.session_state.health_reference_mm = st.session_state.anomaly_position


def render(parameters):
    position = parameters["anomaly_position_mm"]
    reference = st.session_state.setdefault("health_reference_mm", position)
    st.markdown("#### 缺陷位置与测点响应 · 三维拖动实验")
    if parameters["anomaly_severity"] == 0:
        st.caption("当前为健康基线，移动位置时各通道读数保持不变。选择“局部异常”并点击“载入健康场景”，即可观察缺陷移动的影响。")
    st.button("固定当前位置作对照", key="health_pin_position", on_click=_pin_position)
    sweep = position_sweep(**{k: v for k, v in parameters.items() if k != "anomaly_position_mm"})
    assets = declare_component("health_beam_assets", path=_HERE / "vendor")
    scene = declare_component("health_defect", path=_HERE / "health_drag_component")
    scene(payload=sweep, position_mm=int(position), reference_mm=int(reference), language=i18n_streamlit.language(),
          three_asset=f"../{assets.name}/three.min.js", key=_SCENE_KEY, on_change=_accept_drag, default=None)
