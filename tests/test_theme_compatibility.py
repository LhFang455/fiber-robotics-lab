import json
from PIL import ImageColor
from pathlib import Path
from streamlit.testing.v1 import AppTest

def luminance(color):
    rgb = ImageColor.getrgb(color)
    channels = [v / 255 for v in rgb]
    linear = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in channels]
    return sum(v * w for v, w in zip(linear, [.2126, .7152, .0722]))


ROOT = Path(__file__).resolve().parents[1]


def test_native_widget_colors_are_not_overridden():
    source = (ROOT / "app.py").read_text()
    assert '[data-testid="stSidebar"] *' not in source
    assert '[data-testid="stMetric"] *' not in source
    assert '[data-testid="stMetricDelta"] {color:' not in source
    assert 'appearance.render()' in source
    for name in ["demo_scene.html", "thumb_inspector.html"]:
        assert "color-scheme:dark" in (ROOT / "fiber_robotics_sim" / name).read_text()


def test_default_chart_theme_is_not_disabled_in_both_languages():
    app = AppTest.from_string("""
import streamlit as st
import plotly.graph_objects as go
from fiber_robotics_sim import i18n_streamlit
i18n_streamlit.install()
i18n_streamlit.language_switch()
for name in ['plotly_white','plotly_dark']:
    fig=go.Figure(go.Scatter(x=[1,2],y=[3,4],name='参考值'))
    fig.update_layout(template=name)
    st.plotly_chart(fig,key=name)
""").run()
    for locale in ["zh", "en"]:
        assert not app.exception
        charts = app.get("plotly_chart")
        assert len(charts) == 2
        for chart in charts:
            assert chart.proto.theme == "streamlit"
            spec = json.loads(chart.proto.spec)
            template = spec["layout"]["template"]["layout"]
            light, dark = sorted([luminance(template["paper_bgcolor"]), luminance(template["font"]["color"])], reverse=True)
            assert (light + .05) / (dark + .05) >= 4.5
            assert spec["data"][0]["y"] == [3,4]
        if locale == "zh":
            app.button(key="language_toggle").click().run()
