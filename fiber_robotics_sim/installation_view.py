"""Bidirectional fiber-position view for the single-finger calibration experiment."""

from collections.abc import Callable
from math import isfinite, radians
from pathlib import Path

import numpy as np
import streamlit as st
from streamlit.components.v1 import declare_component

from .models import _constant_curvature_centerline


_HERE = Path(__file__).resolve().parent
_WIDGET_KEY = "calibration_installation_scene"


def _committed_offset(event: object) -> float | None:
    if not isinstance(event, dict) or not event.get("event_id"):
        return None
    offset = event.get("offset_mm")
    if type(offset) not in (int, float) or not isfinite(offset) or not -2 <= offset <= 2:
        return None
    tick = round(offset * 20) / 20
    return tick if abs(tick - offset) < 1e-9 else None


def render_installation(
    parameters: dict,
    rows: list[dict],
    language: str,
    on_offset_change: Callable[[float], None],
    *,
    centerline_xy_mm=None,
) -> None:
    """Display canonical preview rows and commit user edits before the next script run."""
    if centerline_xy_mm is None:
        length = parameters["length_mm"]
        centerline_xy_mm = _constant_curvature_centerline(length, radians(parameters["angle_deg"]) / length)
    points = np.asarray(centerline_xy_mm, dtype=float)
    indices = np.linspace(0, len(points) - 1, min(41, len(points)), dtype=int)

    def on_change():
        value = _committed_offset(st.session_state.get(_WIDGET_KEY))
        if value is not None:
            on_offset_change(value)

    # Streamlit serves both frontend directories on the same prefix, including
    # subpath deployments. Reuse the project's licensed Three.js distribution.
    assets = declare_component("installation_assets", path=_HERE / "vendor")
    scene = declare_component("fiber_installation", path=_HERE / "installation_component")
    scene(
        rows=rows,
        centerline=points[indices].tolist(),
        angle_deg=parameters["angle_deg"],
        offset_mm=parameters["fiber_offset_mm"],
        calibrated_offset_mm=parameters.get("calibrated_offset_mm"),
        language=language,
        three_asset=f"../{assets.name}/three.min.js",
        key=_WIDGET_KEY,
        on_change=on_change,
        default=None,
    )
