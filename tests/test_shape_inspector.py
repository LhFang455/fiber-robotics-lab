import numpy as np
from streamlit.testing.v1 import AppTest
from fiber_robotics_sim import experiments, shape_inspector as inspector

PARAMS=dict(curvature_per_m=8.,direction_deg=35.,twist_per_m=0.,length_mm=150.,
            core_radius_um=125.,temperature_c=20.,noise_nm=0.,core_temperature_gradient_c=0.,seed=7)


def test_core_mapping_and_common_mode_rejection():
    record=experiments.run_shape_experiment(PARAMS)
    registry=inspector.core_registry(record)
    assert [c['channel'] for c in registry]==[1,2,3]
    np.testing.assert_allclose(np.linalg.norm([c['local_um'] for c in registry],axis=1),125.)
    np.testing.assert_allclose(inspector.differential_strain(record),np.array(record['results']['strain'])*1e6)
    record['results']['wavelength_shifts_nm'][1]=float('nan')
    assert inspector.differential_strain(record)==[None]*3


def test_error_node_and_3d_positions_match_original_solver():
    record=experiments.run_shape_experiment(dict(PARAMS,core_temperature_gradient_c=4.))
    i=120
    chart=inspector.error_figure(record,i)
    assert chart.data[0].customdata[i]==i
    assert chart.data[0].x[i]==112.5
    fig=inspector.position_figure(record,i)
    np.testing.assert_allclose([fig.data[3].x[0],fig.data[3].y[0],fig.data[3].z[0]],
                              record['results']['estimated_centerline_xyz_mm'][i])
    assert len(inspector.position_figure(record,i,False).data)==2
    assert record['results']['point_error_mm'][i]>0


def test_shape_inspector_page_selection():
    app=AppTest.from_file('app.py',default_timeout=30).run()
    assert not app.exception
    app.selectbox(key='shape_inspect_core').set_value(2).run()
    app.slider(key='shape_inspect_node').set_value(120).run()
    assert not app.exception
    assert any('CORE-03 → 通道 3' in c.value for c in app.caption)
    assert any('S-120 · 模型弧长 112.50 mm' in c.value for c in app.caption)


def test_error_background_does_not_intercept_sparse_node_selection():
    record = experiments.run_shape_experiment(PARAMS)
    figure = inspector.error_figure(record, 81)
    assert figure.data[0].hoverinfo == "skip"
    assert len(figure.data[0].x) == 161
    assert 81 in figure.data[1].customdata
    selected = list(figure.data[1].customdata).index(120)
    assert figure.data[1].x[selected] == 112.5


def test_peak_jump_selects_an_interior_node_and_shows_the_signed_3d_offset(monkeypatch):
    monkeypatch.setenv("FIBER_ROBOTICS_DESKTOP", "1")
    app = AppTest.from_file("app.py", default_timeout=60).run()
    app.selectbox(key="quick_experiment").set_value("连续体形状").run()
    app.selectbox(key="shape_preset").set_value("理想恒曲率").run()
    app.button(key="load_shape_preset").click().run()
    assert app.button(key="shape_peak_error").disabled

    app.slider(key="shape_curvature").set_value(12.)
    app.slider(key="shape_twist").set_value(18.)
    app.slider(key="shape_length").set_value(300.)
    app.slider(key="shape_temperature_gradient").set_value(7.).run()
    app.button(key="shape_peak_error").click().run()
    assert not app.exception
    assert app.slider(key="shape_inspect_node").value == 113
    assert any("S-113 · 模型弧长 211.88 mm · 空间误差 5.4650 mm" in c.value for c in app.caption)
    assert any("Δx +1.6221 mm" in c.value and "Δy -1.3632 mm" in c.value and "Δz +5.0375 mm" in c.value
               for c in app.caption)

    p = dict(experiments.SHAPE_PRESETS["理想恒曲率"], curvature_per_m=12., twist_per_m=18.,
             length_mm=300., core_temperature_gradient_c=7.)
    record = experiments.run_shape_experiment(p)
    connector = next(t for t in inspector.position_figure(record, 113).data if t.name == "节点偏差（参考 → 反演）")
    ends = np.array([connector.x, connector.y, connector.z]).T
    np.testing.assert_allclose(ends[0], record["results"]["true_centerline_xyz_mm"][113])
    np.testing.assert_allclose(ends[1], record["results"]["estimated_centerline_xyz_mm"][113])
    assert all(t.name != connector.name for t in inspector.position_figure(record, 113, False).data)
    assert all(t.name != connector.name for t in inspector.position_figure(record, 0).data)
