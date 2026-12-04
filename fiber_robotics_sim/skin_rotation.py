"""Wavelength responses for a symmetric contact pair rotating on an FBG skin."""

import math
from numbers import Integral, Real

import numpy as np

from . import eskin


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def model_parameters(width, height, receptive, n):
    if not all(_finite(v) and v > 0 for v in (width, height, receptive)):
        raise ValueError("Skin dimensions and receptive width must be positive and finite.")
    if not isinstance(n, Integral) or n not in (4, 8, 16):
        raise ValueError("The FBG skin supports 4, 8 or 16 sensors.")
    return dict(sensor_count=int(n), skin_width_mm=float(width), skin_height_mm=float(height),
                receptive_width_mm=float(receptive), temperature_c=25.0, noise_nm=0.0)


def contact_hypotheses(width, height, force, separation, angle_deg):
    if not all(_finite(v) for v in (force, separation, angle_deg)) or force < 0 or separation < 0:
        raise ValueError("The load and spacing must be nonnegative; load, spacing and angle must be finite.")
    cx, cy = width / 2, height / 2
    angle = math.radians(angle_deg % 360)
    dx = separation / 2 * math.cos(angle)
    dy = separation / 2 * math.sin(angle)
    if abs(dx) > cx or abs(dy) > cy:
        raise ValueError("The rotated probes must lie inside the plate.")
    return [(cx, cy, force)], [(cx - dx, cy - dy, force / 2), (cx + dx, cy + dy, force / 2)]


def rotation_payload(width, height, receptive, force, separation, n):
    """Return the noiseless 0–180° sweep as plain JSON data, with shifts in pm."""
    settings = model_parameters(width, height, receptive, n)
    single, _ = contact_hypotheses(width, height, force, separation, 0)
    if separation > min(width, height):
        raise ValueError("For a full rotation, spacing must fit both plate dimensions.")
    reference = eskin.simulate_fbg_skin(touch_points=single, **settings)
    single_pm = reference["compensated_shift_nm"] * 1000
    frames = []
    for angle in range(181):
        _, double = contact_hypotheses(width, height, force, separation, angle)
        response = eskin.simulate_fbg_skin(touch_points=double, **settings)
        double_pm = response["compensated_shift_nm"] * 1000
        delta_pm = double_pm - single_pm
        magnitudes = np.abs(delta_pm)
        maximum = float(magnitudes.max())
        peak_indices = []
        if maximum >= 1e-9:  # Same numerical-zero tolerance as the comparison in nm.
            tied = np.isclose(magnitudes, maximum, rtol=1e-12, atol=1e-12)
            peak_indices = np.flatnonzero(tied).tolist()
        frames.append(dict(
            angle_deg=angle, touches_mm=[[float(x), float(y)] for x, y, _ in double],
            double_pm=double_pm.tolist(), delta_pm=delta_pm.tolist(),
            max_abs_pm=maximum, peak_indices=peak_indices,
        ))
    return dict(width_mm=float(width), height_mm=float(height), separation_mm=float(separation),
                total_force_n=float(force), sensors=reference["sensor_positions_mm"].tolist(),
                single_pm=single_pm.tolist(), frames=frames)
