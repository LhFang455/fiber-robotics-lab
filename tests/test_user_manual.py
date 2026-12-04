from html.parser import HTMLParser
from pathlib import Path
from streamlit.testing.v1 import AppTest
from fiber_robotics_sim import experiments
from fiber_robotics_sim.user_manual import SOURCE, manual_html

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_optical_walkthrough_points_to_the_first_actions_in_its_export_section(monkeypatch):
    monkeypatch.setenv("FIBER_ROBOTICS_DESKTOP", "1")
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.selectbox(key="quick_experiment").set_value("偏振与干涉").run()
    assert not app.exception
    tab = next(tab for tab in app.tabs if tab.label == "偏振与干涉")
    actions = [node.label for node in tab if node.type in {"button", "download_button"}]
    export_labels = ["下载偏振与干涉 CSV", "下载偏振与干涉报告"]
    save_baseline = actions.index("保存当前为光学基线 A")
    assert actions[save_baseline-2:save_baseline] == export_labels
    chapter = SOURCE.read_text(encoding="utf-8").split("## 14. 偏振与干涉", 1)[1].split("\n## ", 1)[0]
    assert all(label in chapter for label in export_labels)
    assert "本页没有独立下载按钮" not in chapter


def test_portable_manual_links_and_content():
    source = SOURCE.read_text()
    assert "/Users/" not in source
    assert "macurry" not in source
    document = manual_html(source).decode()
    class Parser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ids, self.links, self.external = [], [], []
        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if "id" in attrs:
                self.ids.append(attrs["id"])
            if tag == "a":
                self.links.append(attrs["href"])
            if tag in {"script", "iframe", "link", "img"}:
                self.external.append(tag)
    parser = Parser()
    parser.feed(document)
    assert len(parser.ids) == len(set(parser.ids))
    assert all(link[1:] in parser.ids for link in parser.links)
    assert not parser.external
    assert document.count("<li>") >= 100
    assert "@media print" in document
    assert SOURCE.with_suffix(".html").read_bytes() == manual_html(source)


def test_manual_walkthrough_presets_tasks_and_bilingual_entry():
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert app.get("download_button")
    assert any(x.label == "下载使用手册" for x in app.get("download_button"))
    # Follow each preset-loading action named by the manual, not state injection.
    cases = [
        ("弯曲标定与诊断", "calibration_preset", "理想标定", "load_calibration_preset", "hand_bend_angle", 45),
        ("解调与实验任务", "chain_preset", "阈值附近噪声", "load_chain_preset", "chain_filter_window", 1),
        ("材质识别", "tactile_preset", "标准海绵", "load_tactile_preset", "tactile_grip_force", 5),
        ("平衡与步态", "foot_preset", "平地中期", "load_foot_preset", "foot_phase", 55),
        ("连续体形状", "shape_preset", "理想恒曲率", "load_shape_preset", "shape_curvature", 8),
        ("结构健康", "health_preset", "局部异常", "load_health_preset", "anomaly_severity", .7),
        ("分布式感知", "distributed_preset", "Rayleigh 局部应变", "load_distributed_preset", "distributed_spatial_spacing", 2),
        ("偏振与干涉", "optical_preset", "偏振基线", "load_optical_preset", "optical_cavity_um", 28),
        ("三轴触觉单元", "eskin_preset", "三轴温漂校正", "load_eskin_preset", "eskin_reference_match", .98),
        ("FBG 光学皮肤", "eskin_preset", "双点光学触觉", "load_eskin_preset", "eskin_touch2_force", 4),
        ("稀疏压力重建", "eskin_preset", "稀疏双点重建", "load_eskin_preset", "eskin_sparse_size", 4),
        ("动态滑移与多模态", "eskin_preset", "即将滑移", "load_eskin_preset", "eskin_dynamic_sample_rate", 100),
    ]
    for page, selector, preset, button, key, expected in cases:
        app.selectbox(key="quick_experiment").set_value(page).run()
        app.selectbox(key=selector).set_value(preset)
        app.button(key=button).click().run()
        assert not app.exception, page
        assert app.session_state[key] == expected, page
    app.selectbox(key="quick_experiment").set_value("数据兼容").run()
    for preset, valid in [("标准空白八列", True), ("CSV 含表头", True), ("列数不足（应失败）", False), ("位置重复（应失败）", False)]:
        app.selectbox(key="fbg_simplus_example").set_value(preset)
        app.button(key="load_fbg_simplus_example").click().run()
        assert not app.exception
        assert bool(app.success) if valid else bool(app.error)
    app.selectbox(key="quick_experiment").set_value("装配校验").run()
    for case in ["正常装配", "压入不足", "单侧错位"]:
        app.selectbox(key="assembly_case_choice").set_value(case).run()
        assert not app.exception
        assert app.session_state["sole_assembly_case"] == case
    # Both guided grasp tasks can progress from the documented starting controls.
    for page, start, advance, state in [
        ("二维抓取", "start_two_d_grasp_task", "advance_two_d_grasp_task", "two_d_task_phase"),
        ("三维抓取", "start_three_d_grasp_task", "advance_three_d_grasp_task", "three_d_task_phase"),
    ]:
        app.selectbox(key="quick_experiment").set_value(page).run()
        app.button(key="demo_preset").click().run()
        if page == "三维抓取":
            app.button(key="three_d_reset_initial").click().run()
        app.button(key=start).click().run()
        for _ in range(8):
            assert not app.exception
            if app.session_state[state] in {"完成", "抓取失败"}:
                break
            app.button(key=advance).click().run()
        assert app.session_state[state] in {"完成", "抓取失败"}
    app.button(key="language_toggle").click().run()
    assert not app.exception
    assert any(x.label == "Download manual" for x in app.get("download_button"))


def test_manual_calibration_roundtrip_and_temperature_comparison():
    a = experiments.run_calibration(experiments.PRESETS["理想标定"])
    b = experiments.run_calibration(experiments.PRESETS["温漂对照"])
    current, baseline = experiments.import_record(experiments.export_record(b, a))
    assert current["parameters"]["temperature_c"] == 20
    assert baseline["parameters"]["temperature_c"] == 0
    assert abs(current["results"]["estimated_angle_deg"] - 45) < .001
