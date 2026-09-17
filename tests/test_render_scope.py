from pathlib import Path
from streamlit.testing.v1 import AppTest
from fiber_robotics_sim import render_scope

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_nested_inactive_tab_cannot_enable_heavy_views():
    class Tab:
        open = True
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            pass
    assert render_scope.visible()
    with render_scope.ViewTab(Tab(), False):
        nested, = render_scope.tracked_views([Tab()])
        with nested:
            assert not render_scope.visible()
    assert render_scope.visible()


def test_heavy_views_follow_navigation_without_losing_parameters():
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert not app.get("plotly_chart")
    assert not app.get("iframe")
    app.slider(key="global_temperature").set_value(18.0)
    app.button(key="language_toggle").click().run()
    assert not app.exception
    assert sum(item.proto.ByteSize() for item in app.get("html")) < 100_000
    # Every lab and subpage remains reachable; only the selected page sends views.
    scenes = ["弯曲标定与诊断", "解调与实验任务", "二维抓取", "三维抓取", "材质识别",
              "平衡与步态", "装配校验", "连续体形状", "结构健康", "分布式感知",
              "偏振与干涉", "数据兼容", "三轴触觉单元", "FBG 光学皮肤",
              "稀疏压力重建", "动态滑移与多模态"]
    for scene in scenes:
        app.selectbox(key="quick_experiment").set_value(scene).run()
        assert not app.exception, scene
        assert app.slider(key="global_temperature").value == 18.0
        assert len(app.get("plotly_chart")) < 20, scene
        if scene not in {"数据兼容", "解调与实验任务"}:
            assert app.get("plotly_chart"), scene
    app.selectbox(key="quick_experiment").set_value("连续体形状").run()
    selected = app.selectbox(key="shape_preset").value
    app.button(key="language_toggle").click().run()
    assert not app.exception
    assert app.selectbox(key="shape_preset").value == selected
    assert app.get("plotly_chart")
