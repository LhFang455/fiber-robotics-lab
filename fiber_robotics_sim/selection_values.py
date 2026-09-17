"""Canonical numeric selections; localized labels never enter simulation math."""
import math
import re
from numbers import Integral

from .foot_selection import zone_index

# Explicit identities, not arbitrary trailing numbers (positions are not IDs).
_PATTERNS = {
    'health': (r'ARM-N\d+-(\d+)(?:\s*·\s*[+-]?[\d.]+ mm)?', 1),
    'skin': (r'(?:SKIN-N\d+-|FBG\s+)(\d+)', 1),
    'taxel': (r'TAXEL-C(\d+)', 1),
    'core': (r'CORE-(\d+)(?:\s*·\s*(?:通道|Channel|channel)\s+\d+)?', 1),
    'shape': (r'S-(\d+)', 0),
    'dynamic': (r'FRAME-(\d+)', 0),
    'row': (r'(?:第\s*(\d+)\s*行|Row\s+(\d+))', 1),
    'col': (r'(?:第\s*(\d+)\s*列|Column\s+(\d+))', 1),
}
STATE_KINDS = {
    'foot_inspector_zone': 'foot', 'health_inspect_channel': 'health',
    'skin_inspect_channel': 'skin', 'taxel_inspect_channel': 'taxel',
    'shape_inspect_core': 'core', 'shape_inspect_node': 'shape',
    'dynamic_inspect_index': 'dynamic',
    'pressure_inspect_row': 'row', 'pressure_inspect_col': 'col',
}


def index_value(value, kind, count=None, *, positions=None):
    if isinstance(value, Integral) and not isinstance(value, bool):
        index = int(value)
    elif isinstance(value, str) and re.fullmatch(r'[+-]?\d+', value.strip()):
        index = int(value)
    elif kind == 'foot':
        index = zone_index(value)
    elif kind == 'distributed' and isinstance(value, str) and positions is not None:
        match = re.fullmatch(r'(?:D-)?([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*mm', value.strip())
        if not match or not len(positions):
            raise ValueError(f'Invalid distributed sample label: {value!r}')
        position = float(match[1])
        if not math.isfinite(position):
            raise ValueError(f'Invalid sample position: {value!r}')
        index = min(range(len(positions)), key=lambda i: abs(float(positions[i]) - position))
    elif kind in _PATTERNS and isinstance(value, str):
        pattern, offset = _PATTERNS[kind]
        match = re.fullmatch(pattern, value.strip())
        if not match:
            raise ValueError(f'Invalid {kind} selection label: {value!r}')
        index = int(next(v for v in match.groups() if v is not None)) - offset
        if index < 0:
            raise ValueError(f'Invalid {kind} selection label: {value!r}')
    else:
        raise ValueError(f'Invalid {kind} selection: {value!r}')
    # Keep the existing behavior when a sensor/grid count has been reduced.
    return max(0, min(index, count - 1)) if count is not None else index


def restore_session(state):
    """Run before controls and models, including sessions without widget metadata."""
    for key, kind in STATE_KINDS.items():
        value = state.get(key)
        if isinstance(value, str):
            state[key] = index_value(value, kind)
    for key, allowed in (('eskin_sparse_size', (4, 8)), ('eskin_output_size', (16, 32))):
        value = state.get(key)
        if isinstance(value, str):
            match = re.fullmatch(r'(\d+)×\1', value.strip())
            if match and int(match[1]) in allowed:
                state[key] = int(match[1])


def spatial_state(state, positions):
    key = 'distributed_inspect_index'
    index = index_value(state.get(key, 0), 'distributed', len(positions), positions=positions)
    if state.get(key) != index:
        state[key] = index
    return index
