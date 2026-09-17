"""Stable six-zone identity at the UI/model boundary, independent of locale."""
import re
from numbers import Integral


_LABEL = re.compile(r"SOLE-(0[1-6])(?:\s*·\s*[^·]+\s*·\s*FBG\s+([1-6]))?")


def zone_index(value):
    """Accept a zero-based index or a known SOLE label without guessing a zone."""
    if isinstance(value, str):
        text = value.strip()
        match = _LABEL.fullmatch(text)
        if match:
            channel = int(match[1])
            if match[2] is not None and int(match[2]) != channel:
                raise ValueError(f"Conflicting sole and FBG channel IDs: {value!r}")
            return channel - 1
        if text in {str(i) for i in range(6)}:
            return int(text)
    if isinstance(value, Integral) and not isinstance(value, bool) and 0 <= value < 6:
        return int(value)
    raise ValueError(f"Invalid sole selection: {value!r}; expected index 0–5 or SOLE-01–06")
