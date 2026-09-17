import json
from streamlit.testing.v1 import AppTest
from fiber_robotics_sim.math_labels import typeset, plot_labels


def test_physical_symbols_and_protected_identifiers():
    assert typeset("Fx / Fy / Fz；S1；εxx") == "$F_{x}$ / $F_{y}$ / $F_{z}$；$S_{1}$；$\\varepsilon_{xx}$"
    protected = "`εxx` `$F_x$` file_Fx.csv ARM-N06-01 C1 $F_{z}$"
    assert typeset(protected) == protected
    result = plot_labels({"name": "Fz", "customdata": ["Fx"], "x": ["S1"], "layout": {"title": {"text": "σzz"}}})
    assert result["name"] == "F<sub>z</sub>"
    assert result["customdata"] == ["Fx"]
    assert result["x"] == ["S1"]
    assert result["layout"]["title"]["text"] == "σ<sub>zz</sub>"
    assert plot_labels(result) == result


def test_bilingual_ui_and_chart_subscripts_preserve_values():
    app = AppTest.from_string("""
import streamlit as st
import plotly.graph_objects as go
from fiber_robotics_sim import i18n_streamlit
i18n_streamlit.install()
i18n_streamlit.language_switch()
st.slider('法向力 Fz (N)', 0., 10., 3., key='force')
st.markdown('Stokes S1/S2/S3')
st.plotly_chart(go.Figure(go.Scatter(x=[1], y=[3], name='Fz')))
""").run()
    for locale in ['zh', 'en']:
        assert not app.exception
        assert '$F_{z}$' in app.slider(key='force').label
        assert app.slider(key='force').value == 3
        spec = json.loads(app.get('plotly_chart')[0].proto.spec)
        assert spec['data'][0]['name'] == 'F<sub>z</sub>'
        assert spec['data'][0]['y'] == [3]
        if locale == 'zh':
            app.button(key='language_toggle').click().run()
