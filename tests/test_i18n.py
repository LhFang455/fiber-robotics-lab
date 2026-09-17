import base64
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg
from streamlit.testing.v1 import AppTest

from fiber_robotics_sim import i18n, i18n_html, i18n_streamlit, meeting_showcase

APP = Path(__file__).resolve().parents[1] / 'app.py'


def visible_chinese(app):
    residuals = []
    for item in app:
        if getattr(item, 'key', None) == 'language_toggle':
            continue  # The Chinese-language button is intentionally labelled 英文.
        for attr in ('label', 'help', 'placeholder'):
            value = getattr(item, attr, None)
            if isinstance(value, str) and i18n.CJK.search(value):
                residuals.append(value)
        if item.type in {'markdown', 'caption', 'title', 'header', 'subheader', 'info',
                         'warning', 'success', 'error', 'text', 'metric'}:
            value = getattr(item, 'value', None)
            if isinstance(value, str) and i18n.CJK.search(value):
                residuals.append(value)
    return residuals


def documents(app):
    def unpack(text):
        yield text
        for data in re.findall(r'data:text/html;charset=utf-8;base64,([A-Za-z0-9+/=]+)', text):
            yield from unpack(base64.b64decode(data).decode())
    for item in app.get('html'):
        yield from unpack(item.proto.body)
    for item in app.get('iframe'):
        yield from unpack(item.proto.srcdoc or item.proto.src)


def test_reviewed_copy_handles_whitespace_dynamic_captions_and_preserves_chinese():
    assert i18n.translate('关节弯曲', 'zh') == '关节弯曲'
    assert i18n.english('温度椭圆率偏移 (°)') == 'Thermal ellipticity-angle shift (°)'
    assert i18n.english('50 Hz · 无') == '50 Hz · No fault'
    for text in ('缺测（无有效数值）', '模型分配触觉力 ', '触觉力：无可用观测'):
        assert not i18n.CJK.search(i18n.english(text))
    assert i18n.english('<b>空载自检\n（必须卸载）</b>') == '<b>Unloaded self-check\n(load must be removed)</b>'
    caption = '加载阶段。 本动画帧 TAXEL-C1：主动 +2.1000 / 参考 -0.2000 / 校正 +2.3000 pF。'
    # The complete numeric sentence is translated; values retain precision and sign.
    localized = i18n.english(caption[len('加载阶段。'):])
    assert not i18n.CJK.search(localized)
    assert all(number in localized for number in ('+2.1000', '-0.2000', '+2.3000'))
    for source, target in i18n.catalog().items():
        assert set(i18n.PLACEHOLDER.findall(source)) == set(i18n.PLACEHOLDER.findall(target)), source


def test_localization_clones_messages_and_keeps_plot_data_and_selection_identity():
    message = ForwardMsg()
    spec = {'data': [{'name': '仿真设定 / 参考', 'x': ['拇指', '食指'], 'y': [1.25, 3.5],
                      'customdata': ['拇指', '食指'], 'ids': ['拇指', '食指']}],
            'layout': {'title': {'text': '五指与掌心的 FBG 分区受力'}}}
    message.delta.new_element.plotly_chart.spec = json.dumps(spec, ensure_ascii=False)
    original = message.SerializeToString()
    translated = json.loads(i18n_streamlit.localize_message(message).delta.new_element.plotly_chart.spec)
    assert message.SerializeToString() == original
    assert translated['data'][0]['y'] == spec['data'][0]['y']
    assert translated['data'][0]['customdata'] == spec['data'][0]['customdata']
    assert translated['data'][0]['ids'] == spec['data'][0]['ids']
    assert translated['data'][0]['x'] == ['Thumb', 'Index finger']
    assert not i18n.CJK.search(translated['layout']['title']['text'])


def test_arrow_and_downloads_preserve_numerics_and_canonical_json():
    table = pa.Table.from_pandas(pd.DataFrame({'模型载荷_N': [1.25, 2.5], '状态': ['稳定', None]}))
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    translated = pa.ipc.open_stream(i18n_streamlit._arrow_bytes(sink.getvalue().to_pybytes())).read_all()
    assert translated.column(0).to_pylist() == [1.25, 2.5]
    assert translated.column(1).to_pylist() == ['Stable', None]
    assert translated.to_pandas().columns[0] == 'Model load (N)'
    raw = json.dumps({'material': '硬块', 'grip_force_n': 5.0}, ensure_ascii=False).encode()
    assert i18n.localize_download(raw, 'application/json', 'experiment.json') == raw
    csv = '模型载荷_N,状态\n1.25,稳定\n'.encode('utf-8-sig')
    result = i18n.localize_download(csv, 'text/csv', 'results.csv')
    assert result.startswith(b'\xef\xbb\xbf')
    assert result.decode('utf-8-sig') == 'Model load (N),Status\n1.25,Stable\n'
    assert i18n.localize_download(csv, 'text/csv', language='zh') == csv
    assert i18n.localize_download('样本序号,抓稳判定\r\n1,否\r\n', 'text/csv').endswith('1,No\r\n')
    report = i18n.localize_download('类别间隔：0.75 个百分点；次高类别：薄板', 'text/plain')
    assert report == 'Class margin: 0.75 percentage points; runner-up class: Thin plate'
    multiline = '目标材质：海绵；识别结果：海绵；有效接触：是\n类别间隔：0.75 个百分点；次高类别：薄板\n重复识别一致率：100.0%（24 次）'
    assert not i18n.CJK.search(i18n.localize_download(multiline, 'text/plain'))


def test_embedded_translation_keeps_javascript_expressions_and_numerical_payload():
    source = '<html lang="zh"><button>播放演示</button><script>const x = {angle: 45}; const s = `已暂停 · ${x.angle}`;</script></html>'
    data = 'data:text/html;charset=utf-8;base64,' + base64.b64encode(source.encode()).decode()
    translated = i18n_html.localize_html('<iframe src="' + data + '"></iframe>')
    encoded = re.search(r'base64,([A-Za-z0-9+/=]+)', translated)[1]
    document = base64.b64decode(encoded).decode()
    assert not i18n.CJK.search(document)
    assert '${x.angle}' in document and '{angle: 45}' in document
    assert 'lang="en"' in document
    assert source.startswith('<html lang="zh">')
    assert i18n_html.localize_html(document) == document
    assert i18n_html.localize_html(translated) == translated


def test_language_roundtrip_keeps_parameters_and_meeting_transfer_and_localizes_rich_content():
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    original_title = app.title[0].value
    assert app.button(key='language_toggle').label == '英文'
    app.slider(key='global_temperature').set_value(18.0)
    app.toggle(key='meeting_enabled').set_value(True)
    app.button(key='language_toggle').click().run()
    assert not app.exception
    assert app.session_state['ui_language'] == 'en'
    assert app.button(key='language_toggle').label == 'Chinese (Simplified)'
    assert app.title[0].value != original_title
    assert app.slider(key='global_temperature').value == 18.0
    comparison = next(item for item in app.checkbox if item.label == i18n.english('四机制对比视图（同一事件参数）'))
    comparison.set_value(True).run()
    assert not app.exception
    assert not visible_chinese(app)
    for chart in app.get('plotly_chart'):
        assert not i18n.CJK.search(chart.proto.spec)
    # Simulate the English label sent by a real tab click, rather than writing
    # canonical state directly. Sidebar and internal navigation must agree.
    states = app._tree.get_widget_states()
    tab_id = app.get('tab_container')[0].proto.id
    for index in reversed(range(len(states.widgets))):
        if states.widgets[index].id == tab_id:
            del states.widgets[index]
    state = states.widgets.add()
    state.id = tab_id
    state.string_value = i18n.english('⑦ 电子皮肤与多模态感知')
    app._run(states)
    assert not app.exception
    assert app.session_state['main_navigation'] == '⑦ 电子皮肤与多模态感知'
    assert app.selectbox(key='sidebar_module_navigation').value == '⑦ 电子皮肤与多模态感知'
    for document in documents(app):
        for attrs, body in re.findall(r'<script([^>]*)>(.*?)</script>', document, re.S):
            if 'application/json' in attrs:
                assert not i18n.CJK.search(body), body[:200]
            else:
                assert not any(i18n.CJK.search(m[0]) for m in i18n_html.STRINGS.finditer(body))
        body = re.sub(r'<script.*?</script>', '', document, flags=re.S)
        assert not any(i18n.CJK.search(t) for t in re.findall(r'>([^<>]+)<', body))
    app.radio(key='meeting_step').set_value(meeting_showcase.STEPS[1]).run()
    app.slider(key='meeting_angle').set_value(62.0).run()
    app.button(key='meeting_full_lab').click().run()
    assert not app.exception
    assert app.session_state['foundation_navigation'] == '弯曲标定与诊断'
    assert app.slider(key='hand_bend_angle').value == 62.0
    app.button(key='meeting_return').click().run()
    assert app.radio(key='meeting_step').value == meeting_showcase.STEPS[1]
    assert not visible_chinese(app)
    app.button(key='language_toggle').click().run()
    assert not app.exception
    assert app.title[0].value == original_title
    assert app.radio(key='meeting_step').value == meeting_showcase.STEPS[1]
    assert app.slider(key='meeting_angle').value == 62.0
    assert app.session_state['ui_language'] == 'zh'


def test_stale_language_labels_decode_to_sensor_indices_and_repair_stored_values():
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception

    def send_label(label):
        states = app._tree.get_widget_states()
        widget = next(item for item in states.widgets if item.id.endswith('-foot_inspector_zone'))
        widget.string_value = label
        app._run(states)
        assert not app.exception

    # English label arriving after the page has switched back to Chinese.
    send_label('SOLE-05 · Heel · FBG 5')
    assert app.session_state['foot_inspector_zone'] == 4
    app.button(key='language_toggle').click().run()
    assert not app.exception
    assert app.session_state['foot_inspector_zone'] == 4
    # The reverse direction must work as well.
    send_label('SOLE-02 · 前掌 · FBG 2')
    assert app.session_state['foot_inspector_zone'] == 1
    # Recover a session already containing the erroneous display string.
    app.session_state['foot_inspector_zone'] = 'SOLE-03 · Forefoot · FBG 3'
    # Rerun the stored session directly; AppTest's client formatter itself
    # cannot serialize an already-corrupted numeric widget value.
    app._run()
    assert not app.exception
    assert app.session_state['foot_inspector_zone'] == 2


def test_language_switch_pushes_selected_labels_and_changes_chart_cache_identity():
    app = AppTest.from_string("""
import streamlit as st
import plotly.graph_objects as go
from fiber_robotics_sim import i18n_streamlit
i18n_streamlit.install()
i18n_streamlit.language_switch()
st.selectbox('场景', ['平地中期', '脚跟着地'], key='scene')
st.multiselect('分区', ['拇指', '食指'], default=['拇指'], key='zones')
st.radio('方向', ['拇指', '食指'], key='direction')
st.plotly_chart(go.Figure(go.Scatter(x=[1, 2], y=[3, 4], name='拇指')), key='result', on_select='rerun')
""", default_timeout=30).run()
    assert not app.exception
    zh_chart = app.get('plotly_chart')[0].proto.id
    zh_select = app.selectbox(key='scene').proto.id
    app.button(key='language_toggle').click().run()
    assert not app.exception
    selected = app.selectbox(key='scene')
    assert selected.value == '平地中期'
    assert selected.proto.id == zh_select
    assert selected.proto.set_value
    assert selected.proto.raw_value == 'Level-Ground Mid-Stance'
    assert app.multiselect(key='zones').proto.set_value
    assert list(app.multiselect(key='zones').proto.raw_values) == ['Thumb']
    assert app.radio(key='direction').proto.set_value
    assert app.radio(key='direction').proto.raw_value == 'Thumb'
    en_chart = app.get('plotly_chart')[0].proto
    assert en_chart.id != zh_chart
    assert not i18n.CJK.search(en_chart.spec)
    app.run()
    assert not app.selectbox(key='scene').proto.set_value
    assert app.get('plotly_chart')[0].proto.id == en_chart.id
    app.button(key='language_toggle').click().run()
    assert not app.exception
    assert app.selectbox(key='scene').proto.set_value
    assert app.selectbox(key='scene').proto.raw_value == '平地中期'
    assert app.get('plotly_chart')[0].proto.id == zh_chart


def test_delayed_chinese_shape_selection_is_echoed_in_english_without_reselection():
    app = AppTest.from_string("""
import streamlit as st
from fiber_robotics_sim import i18n_streamlit, experiments
i18n_streamlit.install()
i18n_streamlit.language_switch()
st.selectbox('推荐实验场景', list(experiments.SHAPE_PRESETS), key='shape_preset')
""", default_timeout=30).run()
    app.button(key='language_toggle').click().run()
    app.run()  # The language-switch update is no longer in the current message.
    states = app._tree.get_widget_states()
    selected = app.selectbox(key='shape_preset')
    for state in states.widgets:
        if state.id == selected.proto.id:
            state.string_value = '理想恒曲率'
    app._run(states)
    assert not app.exception
    selected = app.selectbox(key='shape_preset')
    assert selected.value == '理想恒曲率'
    assert selected.proto.set_value
    assert selected.proto.raw_value == 'Ideal Constant Curvature'
    assert app.button(key='language_toggle').label == 'Chinese (Simplified)'
