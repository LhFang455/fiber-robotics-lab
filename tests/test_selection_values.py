from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest
from fiber_robotics_sim.selection_values import index_value, restore_session, spatial_state

CASES = [
 ('foot', 'SOLE-01 · Forefoot · FBG 1', 0),
 ('health', 'ARM-N06-01 · 80.0 mm', 0),
 ('health', 'ARM-N12-05 · 220.0 mm', 4),
 ('skin', 'FBG 3', 2), ('skin', 'SKIN-N08-03', 2),
 ('taxel', 'TAXEL-C4', 3), ('core', 'CORE-02 · 通道 2', 1),
 ('core', 'CORE-02 · Channel 2', 1), ('shape', 'S-080', 80),
 ('dynamic', 'FRAME-0200', 200), ('row', '第 3 行', 2),
 ('row', 'Row 3', 2), ('col', '第 4 列', 3), ('col', 'Column 4', 3),
]

@pytest.mark.parametrize('kind,label,expected', CASES)
def test_known_labels_recover_exact_index(kind, label, expected):
    assert index_value(label, kind) == expected
    assert index_value(expected, kind) == expected


def test_position_is_resolved_against_samples_and_unknown_labels_are_not_guessed():
    state = {'distributed_inspect_index': '80.00 mm'}
    assert spatial_state(state, [0., 40., 80., 120.]) == 2
    assert state['distributed_inspect_index'] == 2
    assert index_value('ARM-N12-12 · 440.0 mm', 'health', 6) == 5
    for value in ('ARM-N06-01 · 80.0 mm', '80 mm', 'unknown 3'):
        with pytest.raises(ValueError):
            index_value(value, 'skin', 8)


@pytest.mark.parametrize('language', ['zh', 'en'])
def test_all_stale_selections_without_widget_metadata_load_and_switch(language):
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py', default_timeout=120)
    raw = {
        'foot_inspector_zone': 'SOLE-01 · Forefoot · FBG 1',
        'health_inspect_channel': 'ARM-N06-01 · 80.0 mm',
        'skin_inspect_channel': 'FBG 3', 'taxel_inspect_channel': 'TAXEL-C4',
        'shape_inspect_core': 'CORE-02 · Channel 2', 'shape_inspect_node': 'S-080',
        'pressure_inspect_row': 'Row 3', 'pressure_inspect_col': '第 4 列',
        'dynamic_inspect_index': 'FRAME-0200', 'distributed_inspect_index': '80.00 mm',
        'eskin_sparse_size': '4×4', 'eskin_output_size': '16×16',
    }
    expected = dict(raw)
    restore_session(expected)
    for key, value in raw.items():
        app.session_state[key] = value
    app.session_state['ui_language'] = language
    app.session_state['global_temperature'] = 18.0
    app.run()
    assert not app.exception
    for key, value in expected.items():
        if key != 'distributed_inspect_index':
            assert app.session_state[key] == value
    assert isinstance(app.session_state['distributed_inspect_index'], int)
    app.selectbox(key='health_inspect_channel').set_value(3).run()
    app.selectbox(key='skin_inspect_channel').set_value(1).run()
    app.button(key='language_toggle').click().run()
    assert not app.exception
    assert app.session_state['health_inspect_channel'] == 3
    assert app.session_state['skin_inspect_channel'] == 1
    assert app.session_state['global_temperature'] == 18.0
