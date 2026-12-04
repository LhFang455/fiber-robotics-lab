"""Interactive rotation of a symmetric contact pair on the optical FBG skin."""

from collections.abc import Callable
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component

_HERE = Path(__file__).resolve().parent
_KEY = "optical_skin_probe_rotation_scene"


def _committed_angle(event: object) -> int | None:
    if not isinstance(event, dict) or not event.get("event_id"):
        return None
    angle = event.get("angle_deg")
    return angle if type(angle) is int and 0 <= angle <= 180 else None


def render_rotation(payload: dict, angle_deg: int, language: str, on_angle_change: Callable[[int], None]) -> None:
    def on_change():
        angle = _committed_angle(st.session_state.get(_KEY))
        if angle is not None and payload["separation_mm"] > 0:
            on_angle_change(angle)

    assets = declare_component("skin_rotation_assets", path=_HERE / "vendor")
    scene = declare_component("optical_skin_rotation", path=_HERE / "skin_rotation_component")
    scene(payload=payload, angle_deg=angle_deg, language=language, three_asset=f"../{assets.name}/three.min.js",
          key=_KEY, on_change=on_change, default=None)
