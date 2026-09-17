import json
import copy
import plotly.io as pio
from fiber_robotics_sim import i18n_streamlit, math_labels, models, visuals


def background_snapshot(spec):
    layout = spec['layout']
    return {key: copy.deepcopy(layout.get(key)) for key in ('template','paper_bgcolor','plot_bgcolor','shapes')}


def test_english_text_changes_preserve_all_backgrounds_shapes_and_numeric_data():
    assembly=models.simulate_replaceable_sole_assembly('正常装配',0)
    for fig in [visuals.replaceable_sole_explainer_figure(assembly,[30]*6,'平地',2.5,'支撑期'),
                visuals.sole_component_explorer_figure(assembly,'固定光纤感知芯')]:
        raw=pio.to_json(fig)
        source=json.loads(raw)
        en=json.loads(i18n_streamlit._plot_spec(raw,'en'))
        assert background_snapshot(en)==background_snapshot(source)
        for a,b in zip(source['data'],en['data']):
            for key in ('x','y','z','customdata','ids','marker','line','fillcolor'):
                assert a.get(key)==b.get(key)
        zh=json.loads(i18n_streamlit._plot_spec(raw,'zh'))
        assert zh==math_labels.plot_labels(source)
        assert json.loads(i18n_streamlit._plot_spec(json.dumps(en),'en'))==en


def test_sole_english_labels_wrap_and_use_dark_text_only_on_existing_light_panel():
    fig=visuals.replaceable_sole_explainer_figure(models.simulate_replaceable_sole_assembly('正常装配',0),[30]*6,'平地',2.5,'支撑期')
    en=json.loads(i18n_streamlit._plot_spec(pio.to_json(fig),'en'))
    assert any('Replaceable outsole /<br>' in a['text'] for a in en['layout']['annotations'])
    cop=next(t for t in en['data'] if t.get('text')==['CoP'])
    assert cop['textfont']['color']=='#173445'
    note=next(a for a in en['layout']['annotations'] if a.get('yref')=='paper')
    assert note['y']<0 and 'color' not in note['font']
