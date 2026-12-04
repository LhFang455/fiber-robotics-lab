import json
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from fiber_robotics_sim import experiments


@pytest.mark.parametrize("count", [4, 6, 8])
def test_preview_uses_recorded_readings_and_diagnosis_at_every_position(count):
    from fiber_robotics_sim.health_drag import position_sweep

    params = dict(experiments.HEALTH_PRESETS["噪声定位对照"], sensor_count=count, temperature_c=13.0)
    params.pop("anomaly_position_mm")
    data = position_sweep(**params)
    assert len(data["frames"]) == 105
    for i, frame in enumerate(data["frames"]):
        r = experiments.run_health_experiment(dict(params, anomaly_position_mm=i * 5))["results"]
        np.testing.assert_allclose(data["sensor_mm"], r["sensor_positions_mm"])
        np.testing.assert_allclose(frame["wavelength_pm"], np.array(r["wavelength_shifts_nm"]) * 1000)
        assert frame["suspected_mm"] == (r["suspected_location_mm"] if r["localization_valid"] else None)
        assert frame["uncertainty_mm"] == (r["location_uncertainty_mm"] if r["localization_valid"] else None)


def test_healthy_noisy_beam_keeps_each_sensor_reading_as_position_moves():
    from fiber_robotics_sim.health_drag import position_sweep

    params = dict(experiments.HEALTH_PRESETS["健康基线"], noise_nm=0.01)
    params.pop("anomaly_position_mm")
    data = position_sweep(**params)
    assert all(frame == data["frames"][0] for frame in data["frames"])
    assert data["frames"][0]["suspected_mm"] is None


def test_only_valid_released_positions_can_update_the_page():
    from fiber_robotics_sim.health_drag import committed_position

    for x in (0, 320, 520):
        assert committed_position({"position_mm": x, "event_id": "release"}) == x
    for x in (True, 17, -5, 525, None, "5", float("nan")):
        assert committed_position({"position_mm": x, "event_id": "release"}) is None
    assert committed_position({"position_mm": 0}) is None


def test_reference_is_fixed_across_moves_and_recalculated_for_current_array():
    app = AppTest.from_file("app.py", default_timeout=50).run()
    app.selectbox(key="quick_experiment").set_value("结构健康").run()

    def scene():
        assert not app.exception
        component = next(c for c in app.get("component_instance") if c.proto.component_name.endswith(".health_defect"))
        return json.loads(component.proto.json_args)

    app.selectbox(key="health_preset").set_value("局部异常").run()
    app.button(key="load_health_preset").click().run()
    assert scene()["reference_mm"] == 320
    app.slider(key="anomaly_position").set_value(80.0).run()
    assert (scene()["position_mm"], scene()["reference_mm"]) == (80, 320)
    app.button(key="health_pin_position").click().run()
    app.slider(key="anomaly_position").set_value(440.0).run()
    app.select_slider(key="arm_fbg_count").set_value(4).run()
    assert (scene()["position_mm"], scene()["reference_mm"]) == (440, 80)
    assert len(scene()["payload"]["sensor_mm"]) == 4
    app.button(key="reset_arm_health").click().run()
    assert (scene()["position_mm"], scene()["reference_mm"]) == (320, 320)


@pytest.mark.parametrize("fallback", [False, True], ids=["webgl", "plan"])
def test_drag_previews_each_channel_before_release_and_clamps_to_ends(fallback):
    from fiber_robotics_sim import health_drag

    pw_api = pytest.importorskip("playwright.sync_api")
    source = Path(health_drag.__file__).parent
    params = dict(experiments.HEALTH_PRESETS["局部异常"])
    x = params.pop("anomaly_position_mm")
    data = health_drag.position_sweep(**params)
    args = dict(payload=data, position_mm=x, reference_mm=x, language="en", three_asset="/three.min.js")
    flags = ["--disable-webgl"] if fallback else ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
    with pw_api.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(channel=None if Path(pw.chromium.executable_path).exists() else "chrome", args=flags)
        except pw_api.Error as exc:
            if "not found" in str(exc).lower() or "doesn't exist" in str(exc).lower():
                pytest.skip("The optional interaction test requires Chromium or Chrome")
            raise
        page = browser.new_page(viewport={"width": 520 if fallback else 1050, "height": 700})

        def serve(route):
            name = route.request.url.rsplit("/", 1)[-1]
            directory = "vendor" if name == "three.min.js" else "health_drag_component"
            route.fulfill(path=source / directory / name)

        page.route("http://component.test/**", serve)
        page.goto("http://component.test/index.html")
        page.evaluate("""args => {
            window.commits = [];
            addEventListener('message', e => {
                if (e.data.type === 'streamlit:setComponentValue') window.commits.push(e.data.value.position_mm);
            });
            window.postMessage({type:'streamlit:render', args}, '*');
        }""", args)
        stage = page.locator("#beam")
        handle = page.locator("#defect")
        pw_api.expect(handle).to_have_attribute("aria-valuenow", "320")
        assert stage.get_attribute("data-mode") == ("2d" if fallback else "3d")
        box = handle.bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.down()
        page.mouse.move(1, box["y"] + box["height"] / 2, steps=12)
        pw_api.expect(handle).to_have_attribute("aria-valuenow", "0")
        signed = page.locator("#responses .change").all_text_contents()
        expected = np.subtract(data["frames"][0]["wavelength_pm"], data["frames"][64]["wavelength_pm"])
        np.testing.assert_allclose([float(v.replace("−", "-")) for v in signed], expected, atol=.011)
        assert page.evaluate("window.commits") == []
        page.mouse.up()
        page.wait_for_function("window.commits.length === 1")
        assert page.evaluate("window.commits") == [0]
        handle.press("End")
        handle.press("ArrowLeft")
        page.wait_for_function("window.commits.length === 3")
        assert page.evaluate("window.commits") == [0, 520, 515]
        browser.close()
