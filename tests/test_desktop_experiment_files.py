import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest
from streamlit.testing.v1 import AppTest


def desktop(monkeypatch):
    monkeypatch.setenv("FIBER_ROBOTICS_DESKTOP", "1")
    return AppTest.from_file("app.py", default_timeout=60).run()


@pytest.mark.parametrize("page", ["弯曲标定与诊断", "结构健康", "三维抓取"])
def test_file_resumes_the_page_and_its_comparison_in_a_fresh_session(monkeypatch, page):
    app = desktop(monkeypatch)
    app.selectbox(key="quick_experiment").set_value(page).run()
    assert any(b.label == "保存当前实验" for b in app.get("download_button"))
    from fiber_robotics_sim import desktop_records

    app.slider(key="global_temperature").set_value(12.5).run()
    if page == "弯曲标定与诊断":
        app.toggle(key="calibration_position_locked").set_value(True).run()
        app.button(key="save_calibration_baseline").click().run()
        app.slider(key="calibration_offset").set_value(0.).run()
        wanted = {"calibration_reference_offset": 1., "calibration_offset": 0., "calibration_position_locked": True}
        baseline_key = "calibration_baseline"
        navigation = "foundation_navigation"
    elif page == "结构健康":
        app.slider(key="anomaly_position").set_value(150.).run()
        app.button(key="health_pin_position").click().run()
        app.button(key="save_health_baseline").click().run()
        app.slider(key="anomaly_position").set_value(415.).run()
        wanted = {"anomaly_position": 415., "health_reference_mm": 150.}
        baseline_key = "health_baseline"
        navigation = "structure_navigation"
    else:
        app.button(key="three_d_reset_initial").click().run()
        app.toggle(key="three_d_drag_enabled").set_value(True).run()
        app.radio(key="three_d_drag_axis").set_value("Z").run()
        app.slider(key="three_d_can_z").set_value(.8).run()
        app.button(key="start_three_d_grasp_task").click().run()
        app.button(key="advance_three_d_grasp_task").click().run()
        wanted = {"three_d_drag_axis":"Z", "three_d_drag_enabled":True, "three_d_can_z":.8,
                  "three_d_reach_x":2., "three_d_task_phase":"对准目标"}
        baseline_key = None
        navigation = "hand_navigation"
    payload = desktop_records.encode(page, app.session_state.filtered_state)
    fresh = desktop(monkeypatch)
    assert not any(b.label == "保存当前实验" for b in fresh.get("download_button"))
    fresh.file_uploader(key="desktop_open_record_0").upload("中文实验.json", payload).run()
    assert not fresh.exception
    assert fresh.session_state[navigation] == page
    assert fresh.session_state["global_temperature"] == 12.5
    for key, value in wanted.items():
        assert fresh.session_state[key] == value
    if baseline_key:
        assert fresh.session_state[baseline_key] == app.session_state[baseline_key]
    else:
        fresh.button(key="advance_three_d_grasp_task").click().run()
        assert fresh.session_state["three_d_task_phase"] == "闭合抓取"


def test_optical_file_restores_independent_baseline_and_current_settings(monkeypatch):
    from fiber_robotics_sim import desktop_records

    page = "偏振与干涉"
    app = desktop(monkeypatch)
    app.selectbox(key="quick_experiment").set_value(page).run()
    assert any(b.label == "保存当前实验" for b in app.get("download_button"))
    app.button(key="load_optical_preset").click().run()
    no_baseline = desktop_records.encode(page, app.session_state.filtered_state)
    app.button(key="save_optical_baseline").click().run()
    def overlaid_charts(session):
        tab = next(item for item in session.tabs if item.label == page)
        charts = [json.loads(node.proto.spec) for node in tab if node.type == "plotly_chart"]
        return {chart["layout"]["title"]["text"] for chart in charts
                if {"基线 A", "当前 B"} <= {trace.get("name") for trace in chart["data"]}}

    expected_charts = {"偏振态：Stokes 向量 / 庞加莱球坐标", "EFPI：腔长变化引起的干涉谱"}
    assert overlaid_charts(app) == expected_charts
    app.selectbox(key="optical_preset").set_value("旋转与压力").run()
    app.button(key="load_optical_preset").click().run()
    app.slider(key="optical_pressure").set_value(.63).run()
    app.slider(key="global_temperature").set_value(-4.5).run()
    app.selectbox(key="optical_demo_mechanism").set_value("EFPI 微腔").run()
    app.toggle(key="show_optical_demo").set_value(False).run()
    saved = desktop_records.encode(page, app.session_state.filtered_state)

    fresh = desktop(monkeypatch)
    fresh.file_uploader(key="desktop_open_record_0").upload("光学实验.json", saved).run()
    assert not fresh.exception
    assert fresh.session_state["optics_navigation"] == page
    assert fresh.selectbox(key="optical_preset").value == "旋转与压力"
    assert fresh.slider(key="optical_pressure").value == .63
    assert fresh.slider(key="global_temperature").value == -4.5
    assert fresh.selectbox(key="optical_demo_mechanism").value == "EFPI 微腔"
    assert fresh.toggle(key="show_optical_demo").value is False
    assert any(m.label == "EFPI 腔长变化" and m.value == "-220.5 nm" for m in fresh.metric)
    assert fresh.session_state["optical_baseline"] == app.session_state["optical_baseline"]
    assert overlaid_charts(fresh) == expected_charts
    assert fresh.session_state["optical_baseline"]["parameters"]["pressure_mpa"] == 0
    assert any(b.label == "下载光学 A/B 对照 CSV" for b in fresh.get("download_button"))
    comparison = next(table.value for table in fresh.dataframe if "变化量 Δ" in table.value.columns).set_index("指标")
    assert comparison.at["EFPI 压力", "变化量 Δ"] == .63
    assert comparison.at["腔长变化", "变化量 Δ"] == pytest.approx(-220.5)

    damaged = json.loads(saved)
    damaged["baseline"]["pressure_mpa"] = 2
    fresh.file_uploader(key="desktop_open_record_1").upload("损坏.json", json.dumps(damaged).encode()).run()
    assert fresh.error and not fresh.exception
    assert desktop_records.encode(page, fresh.session_state.filtered_state) == saved
    fresh.file_uploader(key="desktop_open_record_1").upload("无基线.json", no_baseline).run()
    assert not fresh.exception
    assert fresh.session_state["optical_baseline"] is None
    assert not overlaid_charts(fresh)
    assert fresh.slider(key="optical_pressure").value == 0
    assert all(b.label != "下载光学 A/B 对照 CSV" for b in fresh.get("download_button"))


def test_shape_file_restores_the_same_core_node_and_independent_baseline(monkeypatch):
    from fiber_robotics_sim import desktop_records

    page = "连续体形状"
    app = desktop(monkeypatch)
    app.selectbox(key="quick_experiment").set_value(page).run()
    assert any(b.label == "保存当前实验" for b in app.get("download_button"))
    app.button(key="load_shape_preset").click().run()
    no_baseline = desktop_records.encode(page, app.session_state.filtered_state)
    app.button(key="save_shape_baseline").click().run()
    app.selectbox(key="shape_preset").set_value("芯间温差对照")
    app.button(key="load_shape_preset").click().run()
    for key, value in {"shape_curvature": 12., "shape_twist": 18., "shape_length": 300.,
                       "shape_temperature_gradient": 7.}.items():
        app.slider(key=key).set_value(value)
    app.selectbox(key="shape_inspect_core").set_value(2)
    app.checkbox(key="shape_inspect_reference").uncheck()
    app.toggle(key="show_shape_demo").set_value(False).run()
    app.button(key="shape_peak_error").click().run()
    assert app.slider(key="shape_inspect_node").value == 113
    saved = desktop_records.encode(page, app.session_state.filtered_state)
    assert json.loads(saved)["baseline"] == app.session_state["shape_baseline"]["parameters"]

    fresh = desktop(monkeypatch)
    fresh.file_uploader(key="desktop_open_record_0").upload("形状对照.json", saved).run()
    assert not fresh.exception
    assert fresh.session_state["structure_navigation"] == page
    assert fresh.session_state["shape_baseline"] == app.session_state["shape_baseline"]
    assert fresh.selectbox(key="shape_inspect_core").value == 2
    assert fresh.slider(key="shape_inspect_node").value == 113
    assert not fresh.checkbox(key="shape_inspect_reference").value
    assert not fresh.toggle(key="show_shape_demo").value
    assert any("S-113" in c.value and "5.4650 mm" in c.value for c in fresh.caption)
    assert json.loads(desktop_records.encode(page, fresh.session_state.filtered_state)) == json.loads(saved)

    for section, key, invalid in [("controls", "shape_inspect_node", 161), ("baseline", "core_radius_um", 0)]:
        damaged = json.loads(saved)
        damaged[section][key] = invalid
        fresh.file_uploader(key="desktop_open_record_1").upload("损坏.json", json.dumps(damaged).encode()).run()
        assert fresh.error and not fresh.exception
        assert json.loads(desktop_records.encode(page, fresh.session_state.filtered_state)) == json.loads(saved)
    fresh.file_uploader(key="desktop_open_record_1").upload("无基线.json", no_baseline).run()
    assert not fresh.exception
    assert fresh.session_state["shape_baseline"] is None
    assert fresh.slider(key="shape_inspect_node").value == 80


def test_distributed_file_resumes_sampling_comparison_and_compensation(monkeypatch):
    from fiber_robotics_sim import desktop_records

    page = "分布式感知"
    app = desktop(monkeypatch)
    app.selectbox(key="quick_experiment").set_value(page).run()
    assert any(b.label == "保存当前实验" for b in app.get("download_button"))
    app.button(key="load_distributed_preset").click().run()
    rayleigh = desktop_records.encode(page, app.session_state.filtered_state)
    app.button(key="save_distributed_baseline").click().run()
    app.selectbox(key="distributed_preset").set_value("DAS 振动事件")
    app.button(key="load_distributed_preset").click().run()
    app.select_slider(key="distributed_inspect_index").set_value(15)
    app.selectbox(key="das_compare_rate").set_value(25)
    app.checkbox(key="distributed_compare_all").check()
    app.slider(key="distributed_comp_strain").set_value(0.)
    app.slider(key="distributed_comp_ambient").set_value(3.5)
    app.slider(key="distributed_comp_rise").set_value(12.)
    app.slider(key="distributed_comp_noise").set_value(0.)
    app.toggle(key="show_distributed_demo").set_value(False).run()
    saved = desktop_records.encode(page, app.session_state.filtered_state)
    doc = json.loads(saved)
    assert doc["baseline"]["mode"] == "Rayleigh/OFDR"
    assert doc["controls"]["distributed_mode"] == "φ-OTDR / DAS"

    fresh = desktop(monkeypatch)
    fresh.file_uploader(key="desktop_open_record_0").upload("采样率对照.json", saved).run()
    assert not fresh.exception
    assert fresh.session_state["optics_navigation"] == page
    assert fresh.session_state["distributed_baseline"] == app.session_state["distributed_baseline"]
    assert fresh.select_slider(key="global_sample_rate").value == 100
    assert fresh.selectbox(key="das_compare_rate").value == 25
    assert any(m.label == "选中位置" and m.value == "150.00 mm" for m in fresh.metric)
    assert any(m.label == "温补后最大假应变" and m.value == "0 με" for m in fresh.metric)
    assert json.loads(desktop_records.encode(page, fresh.session_state.filtered_state)) == doc

    for section, key, value in (("controls", "das_compare_rate", 100), ("controls", "distributed_inspect_index", 31),
                                ("controls", "distributed_spatial_spacing", 0), ("baseline", "event_position_mm", 400)):
        damaged = {**doc, section: {**doc[section], key: value}}
        fresh.file_uploader(key="desktop_open_record_1").upload("损坏.json", json.dumps(damaged).encode()).run()
        assert fresh.error and not fresh.exception
        assert json.loads(desktop_records.encode(page, fresh.session_state.filtered_state)) == doc

    fresh.file_uploader(key="desktop_open_record_1").upload("无基线.json", rayleigh).run()
    assert not fresh.exception
    assert fresh.session_state["distributed_baseline"] is None
    assert not any(s.key == "das_compare_rate" for s in fresh.selectbox)
    assert json.loads(desktop_records.encode(page, fresh.session_state.filtered_state)) == json.loads(rayleigh)

    for mode in ("Brillouin", "Raman"):
        fresh.selectbox(key="distributed_mode").set_value(mode)
        fresh.slider(key="distributed_event_position").set_value(480.)
        fresh.button(key="save_distributed_baseline").click().run()
        encoded = desktop_records.encode(page, fresh.session_state.filtered_state)
        _, values = desktop_records.decode(encoded)
        assert values["distributed_mode"] == mode
        assert values["distributed_event_position"] == 480.
        assert values["distributed_baseline"] == fresh.session_state["distributed_baseline"]
        assert values["distributed_baseline"]["parameters"]["event_position_mm"] == 300.


def test_bad_desktop_file_keeps_current_experiment_and_inputs(monkeypatch):
    app = desktop(monkeypatch)
    app.selectbox(key="quick_experiment").set_value("结构健康").run()
    app.slider(key="anomaly_position").set_value(215.).run()
    assert any(widget.key == "desktop_open_record_0" for widget in app.file_uploader)
    from fiber_robotics_sim import desktop_records

    doc = json.loads(desktop_records.encode("结构健康", app.session_state.filtered_state))
    for change in ({"controls": {**doc["controls"], "arm_fbg_count": 1000000}}, {"version": 999}):
        data = json.dumps({**doc, **change}).encode()
        app.file_uploader(key="desktop_open_record_0").upload("损坏.json", data).run()
        assert not app.exception
        assert app.error
        assert app.session_state["anomaly_position"] == 215.
        assert app.session_state["structure_navigation"] == "结构健康"


def test_actual_download_contains_pose_from_latest_grasp_fragment_run():
    """A sidebar download used to keep the pose from the last full app rerun."""
    from desktop.launcher import wait_ready

    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as manager:
        chromium = manager.chromium
        try:
            browser = chromium.launch(channel=None if Path(chromium.executable_path).exists() else "chrome")
        except pw.Error as exc:
            if "not found" in str(exc).lower() or "doesn't exist" in str(exc).lower():
                pytest.skip("Chromium is required for the desktop download test")
            raise
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}/"
        proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py",
                                 "--server.address=127.0.0.1", f"--server.port={port}", "--server.headless=true",
                                 "--server.fileWatcherType=none", "--browser.gatherUsageStats=false"],
                                cwd=Path(__file__).resolve().parents[1],
                                env={**os.environ, "FIBER_ROBOTICS_DESKTOP":"1", "PYTHONUTF8":"1"},
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            wait_ready(proc, url)
            page = browser.new_page()
            page.set_default_timeout(60000)
            page.goto(url)
            page.locator(".st-key-quick_experiment [data-baseweb=select]").click()
            page.get_by_role("option", name="三维抓取", exact=True).click()
            page.locator(".st-key-three_d_reset_initial button").click()
            pw.expect(page.locator('.st-key-three_d_can_x [role=slider]')).to_have_attribute(
                "aria-valuenow", "0", timeout=60000)
            page.locator(".st-key-three_d_close button").click()
            pw.expect(page.locator(".st-key-three_d_grasp_metrics")).to_contain_text("5 / 5", timeout=60000)
            with page.expect_download() as event:
                page.get_by_text("保存当前实验", exact=True).click()
            controls = json.loads(Path(event.value.path()).read_bytes())["controls"]
            assert (controls["three_d_action"], controls["three_d_thumb_mcp"], controls["three_d_can_x"]) == (
                "三维握拳", 90., 0.)
        finally:
            proc.terminate()
            proc.wait(timeout=10)
            browser.close()
