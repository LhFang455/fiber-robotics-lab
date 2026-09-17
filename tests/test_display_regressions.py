from streamlit.testing.v1 import AppTest
from fiber_robotics_sim import i18n


def test_fragment_only_context_preserves_language_on_open_and_close():
    # A saved fragment is executed in a new ScriptRunContext without the app
    # header, as on a fragment-only rerun. Plain @st.fragment reproduces Chinese.
    app = AppTest.from_string('''
import streamlit as st
from fiber_robotics_sim import i18n_streamlit
if 'view' not in st.session_state:
    i18n_streamlit.install()
    st.session_state.ui_language = 'en'
    @i18n_streamlit.fragment
    def view():
        st.subheader('拇指结构与测点观察器')
        st.toggle('打开拇指测点观察器',key='thumb')
        st.selectbox('查看哪个部位的通道',['拇指','食指'],key='part')
    st.session_state.view = view
st.session_state.view()
''').run()
    for enabled in (True, False, True):
        app.toggle(key='thumb').set_value(enabled).run()
        assert not app.exception
        assert app.subheader[0].value == 'Thumb Structure & Sensing-Point Inspector'
        assert not i18n.CJK.search(app.toggle[0].label)
        assert app.selectbox[0].value == '拇指'
        assert app.selectbox[0].options[0] == 'Thumb'
