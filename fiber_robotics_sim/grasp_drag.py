"""Interactive object translation using the page's collision and FBG models."""

from pathlib import Path

import numpy as np
import streamlit as st
from streamlit.components.v1 import declare_component

from . import i18n_streamlit, models

HERE = Path(__file__).resolve().parent
SCENE_KEY = "three_d_object_drag_scene"
AXES = ("X", "Y", "Z")


@st.cache_data(show_spinner=False, max_entries=24)
def sweep(axis, fixed_coordinates, reach, fingers, arm, temperature):
    """Sample the active slider axis. Moving on that axis reuses the entire sweep."""
    curls = tuple(map(np.mean, fingers))
    world = list(fixed_coordinates)
    world.insert(axis, 0.0)
    frames = []
    for tick in range(-30, 31):
        world[axis] = tick / 10
        offset = models.relative_3d_target_offset(world, reach)
        sensing = models.evaluate_3d_grasp_sensing(curls, offset, temperature, arm, fingers)
        decision = models.classify_3d_grasp_from_fbg(sensing, temperature)
        center = sensing["can_center_xyz"]
        links = models.three_d_finger_capsules(sensing["collision_limited_joint_angles_deg"])
        frames.append({
            "center": center.tolist(),
            "joints": [[chain[0][0].tolist(), *[end.tolist() for _, end, _ in chain]] for chain in links],
            "contacts": [models.cylinder_contact_marker(chain, center) if i in decision["contact_fingers"] else None
                         for i, chain in enumerate(links)],
            "forces": decision["contact_force_n"].tolist(),
            "palm": decision["palm_touch_n"],
            "held": decision["is_grasped"],
        })
    return {"frames": frames, "radii": models._HAND_FINGER_RADII, "radius": models._CAN_RADIUS,
            "half_height": models._CAN_HALF_LENGTH,
            "palm_threshold": models.THREE_D_GRASP_CALIBRATION.palm_contact_threshold_n}


def committed_tick(event, axis):
    if not isinstance(event, dict) or not event.get("event_id") or event.get("axis") != axis:
        return None
    value = event.get("tick")
    return value if type(value) is int and -30 <= value <= 30 else None


def render(world, reach, fingers, arm, temperature, verify_grasp):
    if all(angle == 0 for chain in fingers for angle in chain):
        st.caption("试做接触对照：先点击“恢复三维初始姿态”，再点击“三维一键握拳”，沿 X 轴把罐体从 0.0 拖到 +1.0。")
    axis = st.radio("物体移动轴", AXES, horizontal=True, key="three_d_drag_axis")
    index = AXES.index(axis)
    fixed = tuple(v for i, v in enumerate(world) if i != index)
    payload = sweep(index, fixed, reach, fingers, arm, temperature)

    def accept_drag():
        value = committed_tick(st.session_state.get(SCENE_KEY), axis)
        if value is not None:
            st.session_state["three_d_can_" + axis.lower()] = value / 10
            if st.session_state.three_d_task_phase == "搬运目标" and not verify_grasp():
                st.session_state.three_d_task_phase = "抓取失败"

    assets = declare_component("grasp_drag_assets", path=HERE / "vendor")
    scene = declare_component("grasp_object_drag", path=HERE / "grasp_drag_component")
    scene(world=world, axis=axis, payload=payload, language=i18n_streamlit.language(),
          three_asset=f"../{assets.name}/three.min.js", key=SCENE_KEY, on_change=accept_drag, default=None)
