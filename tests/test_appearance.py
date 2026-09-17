from pathlib import Path
import shutil
import subprocess
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_native_menu_forwarding():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed for the DOM mock")
    subprocess.run([node, str(Path(__file__).with_name("appearance_dom_check.cjs")),
                    str(ROOT / "fiber_robotics_sim/appearance.js")], check=True)


def test_compact_controls_keep_language_callback():
    app = AppTest.from_string("""
import streamlit as st
from fiber_robotics_sim import appearance, i18n_streamlit
i18n_streamlit.install()
with st.sidebar:
    appearance.render()
    i18n_streamlit.language_switch()
""").run()
    assert not app.exception
    assert '跟随系统' in app.get('html')[0].proto.body
    app.button(key='language_toggle').click().run()
    assert not app.exception
    assert app.session_state['ui_language'] == 'en'
    assert 'Language: Chinese (Simplified)' in app.get('html')[0].proto.body
