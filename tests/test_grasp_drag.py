import json
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from fiber_robotics_sim import models


CLOSED = ((90., 90.),) + ((72., 104., 74.),) * 4
ARM = (38., -58., 18.)


@pytest.mark.parametrize("axis,world,reach", [(0, (0, .3, -.1), (.2, .3, -.1)),
                                              (1, (.4, 0, .1), (.4, -.1, .1)),
                                              (2, (.3, .1, 0), (.3, .1, 0))])
def test_swept_contacts_follow_model_and_lie_on_the_can(axis, world, reach):
    from fiber_robotics_sim import grasp_drag

    data = grasp_drag.sweep(axis, tuple(v for i, v in enumerate(world) if i != axis), reach, CLOSED, ARM, 19.)
    assert len(data["frames"]) == 61
    for tick in (-30, -7, 0, 2, 10, 30):
        target = list(world)
        target[axis] = tick / 10
        result = models.evaluate_3d_grasp_sensing(tuple(map(np.mean, CLOSED)), np.subtract(target, reach), 19.,
                                                  arm_joint_angles_deg=ARM, finger_joint_angles_deg=CLOSED)
        expected = models.classify_3d_grasp_from_fbg(result, 19.)
        frame = data["frames"][tick + 30]
        np.testing.assert_allclose(frame["center"], result["can_center_xyz"])
        np.testing.assert_allclose(frame["forces"], expected["contact_force_n"])
        assert frame["held"] == expected["is_grasped"]
        assert frame["palm"] == pytest.approx(expected["palm_touch_n"])
        assert [i for i, point in enumerate(frame["contacts"]) if point is not None] == expected["contact_fingers"]
        capsules = models.three_d_finger_capsules(result["collision_limited_joint_angles_deg"])
        for finger, (links, contact) in enumerate(zip(capsules, frame["contacts"])):
            np.testing.assert_allclose(frame["joints"][finger], [links[0][0], *[link[1] for link in links]])
            if contact is None:
                continue
            x, y, z = np.subtract(contact["xyz"], frame["center"])
            radial = np.hypot(x, z)
            assert radial <= data["radius"] + 1e-8 and abs(y) <= data["half_height"] + 1e-8
            assert np.isclose(radial, data["radius"]) or np.isclose(abs(y), data["half_height"])
            gaps = [models._capsule_cylinder_clearance(*link, np.array(frame["center"])) for link in links]
            assert gaps[contact["link"] - 1] == pytest.approx(min(gaps))


def test_drag_commit_rejects_wrong_axes_and_invalid_or_out_of_range_ticks():
    from fiber_robotics_sim.grasp_drag import committed_tick

    for tick in (-30, 0, 30):
        assert committed_tick({"axis": "X", "tick": tick, "event_id": "end"}, "X") == tick
    for event in (None, {}, {"axis":"X", "tick":0}, {"axis":"Z", "tick":0, "event_id":"end"},
                  *({"axis":"X", "tick":value, "event_id":"end"} for value in (3.5, True, 31, -31))):
        assert committed_tick(event, "X") is None


def test_drag_view_shares_grasp_controls_and_three_world_coordinates():
    app = AppTest.from_file("app.py", default_timeout=60).run()
    app.selectbox(key="quick_experiment").set_value("三维抓取").run()
    app.toggle(key="three_d_drag_enabled").set_value(True).run()
    app.button(key="three_d_reset_initial").click().run()
    app.button(key="three_d_close").click().run()

    def scene():
        assert not app.exception
        component = next(c for c in app.get("component_instance") if c.proto.component_name.endswith(".grasp_object_drag"))
        return json.loads(component.proto.json_args)

    assert scene()["payload"]["frames"][30]["held"]
    app.radio(key="three_d_drag_axis").set_value("Z").run()
    app.slider(key="three_d_can_z").set_value(2.).run()
    args = scene()
    assert args["axis"] == "Z" and args["world"] == [0., 0., 2.]
    assert not args["payload"]["frames"][50]["held"]
    assert all(point is None for point in args["payload"]["frames"][50]["contacts"])
    app.button(key="three_d_reset_initial").click().run()
    assert scene()["world"] == [0., 0., 0.]


def test_transport_after_moving_target_to_workspace_edge_places_within_slider_limits():
    app = AppTest.from_file("app.py", default_timeout=60).run()
    app.selectbox(key="quick_experiment").set_value("三维抓取").run()
    app.button(key="three_d_reset_initial").click().run()
    app.slider(key="three_d_can_x").set_value(3.).run()
    app.button(key="start_three_d_grasp_task").click().run()
    for _ in range(4):
        app.button(key="advance_three_d_grasp_task").click().run()
    assert not app.exception
    assert app.session_state["three_d_task_phase"] == "松开并放置"
    assert -3. <= app.slider(key="three_d_can_x").value < 3.


@pytest.mark.parametrize("fallback", [False, True], ids=["webgl", "projection"])
def test_dragging_the_can_previews_a_lost_grasp_before_single_release(fallback):
    from fiber_robotics_sim import grasp_drag

    pw = pytest.importorskip("playwright.sync_api")
    data = grasp_drag.sweep(0, (0., 0.), (0., 0., 0.), CLOSED, ARM, 0.)
    args = dict(payload=data, axis="X", world=[0.,0.,0.], language="en", three_asset="/three.min.js")
    flags = ["--disable-webgl"] if fallback else ["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"]
    with pw.sync_playwright() as manager:
        try:
            chromium = manager.chromium
            browser = chromium.launch(channel=None if Path(chromium.executable_path).exists() else "chrome", args=flags)
        except pw.Error as exc:
            if "not found" in str(exc).lower() or "doesn't exist" in str(exc).lower():
                pytest.skip("Chromium is required for the drag interaction test")
            raise
        page = browser.new_page(viewport={"width": 430 if fallback else 760, "height":700}, device_scale_factor=2)

        def serve(route):
            name = route.request.url.rsplit("/", 1)[-1]
            folder = "vendor" if name == "three.min.js" else "grasp_drag_component"
            route.fulfill(path=grasp_drag.HERE / folder / name)

        page.route("http://component.test/**", serve)
        page.goto("http://component.test/index.html")
        page.evaluate("""args => {
            window.commits = [];
            addEventListener('message',e=>{
                if(e.data.type==='streamlit:setComponentValue') window.commits.push(e.data.value.tick);
            });
            window.postMessage({type:'streamlit:render',args},'*');
        }""", args)
        stage = page.locator("#stage")
        pw.expect(stage).to_have_attribute("aria-valuenow", "0")
        assert stage.get_attribute("data-mode") == ("2d" if fallback else "3d")

        chart = page.locator("#force-chart")
        traces = chart.locator("polyline")
        pw.expect(traces).to_have_count(5)
        curves = [np.array([point.split(",") for point in trace.get_attribute("points").split()], dtype=float)
                  for trace in traces.all()]
        assert all(curve.shape == (61, 2) for curve in curves)
        assert all(np.all(np.diff(curve[:, 0]) > 0) for curve in curves)
        model_forces = np.array([frame["forces"] for frame in data["frames"]])
        # All fingers must share the same linear force scale.
        y_zero = curves[0][0, 1]
        sample, finger = np.unravel_index(np.argmax(model_forces), model_forces.shape)
        scale = (y_zero - curves[finger][sample, 1]) / model_forces[sample, finger]
        assert scale > 0
        for i, curve in enumerate(curves):
            np.testing.assert_allclose(curve[:, 1], y_zero - scale * model_forces[:, i], atol=.03)

        def check_marker(sample):
            expected = [curve[sample] for curve in curves]
            dots = chart.locator("circle").all()
            assert len(dots) == 5
            for dot, point in zip(dots, expected):
                np.testing.assert_allclose([float(dot.get_attribute(attr)) for attr in ("cx", "cy")], point, atol=.02)
            assert float(chart.locator("#force-cursor").get_attribute("x1")) == pytest.approx(expected[0][0])
            assert page.locator("#force-values output").all_text_contents() == [
                f"{n:.3f}" for n in data["frames"][sample]["forces"]]

        check_marker(30)
        stable = np.flatnonzero([frame["held"] for frame in data["frames"]])
        runs = np.split(stable, np.where(np.diff(stable) != 1)[0] + 1)
        bands = chart.locator("#held-bands rect").all()
        assert len(bands) == len(runs)
        for band, run in zip(bands, runs):
            left = float(band.get_attribute("x"))
            right = left + float(band.get_attribute("width"))
            assert left == pytest.approx(curves[0][run[0], 0], abs=1)
            assert right == pytest.approx(curves[0][run[-1], 0], abs=1)

        def center():
            box = page.locator("#grip").bounding_box()
            return np.array([box["x"] + box["width"]/2, box["y"] + box["height"]/2])

        start = center()
        stage.press("End")
        end = center()
        args["world"][0] = 0
        page.evaluate("args=>window.postMessage({type:'streamlit:render',args},'*')", args)
        pw.expect(stage).to_have_attribute("aria-valuenow", "0")
        page.mouse.move(*start)
        page.mouse.down()
        page.mouse.move(*(start + (end-start)/3), steps=10)
        pw.expect(stage).to_have_attribute("aria-valuenow", "1")
        check_marker(40)
        assert page.locator("#status").get_attribute("data-held") == "false"
        assert page.locator('#fingers tr[data-contact="true"]').count() == 4
        for row, contact in zip(page.locator("#fingers tr").all(), data["frames"][40]["contacts"]):
            point = row.locator("td").nth(2).inner_text()
            if contact:
                np.testing.assert_allclose([float(v) for v in point.split(",")], contact["xyz"], atol=.0051)
            else:
                assert point == "—"
        assert page.evaluate("window.commits") == [30]
        page.mouse.up()
        page.wait_for_function("window.commits.length===2")
        assert page.evaluate("window.commits") == [30,10]
        # Exercise disjoint ranges, isolated points, both endpoints and an empty sweep.
        args.update(axis="Y", world=[1., -3., 0.], language="zh")
        for i, frame in enumerate(data["frames"]):
            frame["held"] = i in (0, 15, 16, 60)
        def render_again():
            page.evaluate("args=>window.postMessage({type:'streamlit:render',args},'*')", args)
        render_again()
        pw.expect(page.locator("#force-position")).to_have_text("Y = -3.0")
        pw.expect(chart.locator("#held-bands rect")).to_have_count(3)
        pw.expect(page.locator("#held-ranges")).to_contain_text("-1.5 – -1.4")
        for frame in data["frames"]:
            frame["held"] = False
        render_again()
        pw.expect(chart.locator("#held-bands rect")).to_have_count(0)
        pw.expect(page.locator("#held-ranges")).to_contain_text("无抓稳采样点")
        browser.close()
