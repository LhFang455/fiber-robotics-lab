import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from fiber_robotics_sim import skin_rotation, skin_rotation_view


def test_rotation_event_only_accepts_whole_degrees_in_range():
    decode = skin_rotation_view._committed_angle
    for angle in (0, 17, 90, 180):
        assert decode({"event_id": "drag", "angle_deg": angle}) == angle
    for value in (None, {}, {"angle_deg": 0}, {"event_id": "x", "angle_deg": True},
                  {"event_id": "x", "angle_deg": 90.5}, {"event_id": "x", "angle_deg": 181}):
        assert decode(value) is None


def test_render_rotation_keeps_preview_separate_from_native_state(monkeypatch):
    seen = {}
    changes = []
    state = {}

    def declare(name, *, path):
        if name == "skin_rotation_assets":
            assert (path / "three.min.js").is_file()
            return SimpleNamespace(name="test.assets")
        assert (path / "index.html").is_file()
        def scene(**kwargs):
            seen.update(kwargs)
        return scene

    monkeypatch.setattr(skin_rotation_view, "declare_component", declare)
    monkeypatch.setattr(skin_rotation_view, "st", SimpleNamespace(session_state=state))
    payload = {"separation_mm": 30}
    skin_rotation_view.render_rotation(payload, 23, "en", changes.append)
    assert seen["payload"] is payload and seen["angle_deg"] == 23
    state[seen["key"]] = {"event_id": "rotation", "angle_deg": 55}
    seen["on_change"]()
    assert changes == [55]
    skin_rotation_view.render_rotation(payload, 0, "zh", changes.append)
    assert changes == [55]


@pytest.mark.parametrize("fallback", [False, True], ids=["webgl", "canvas"])
def test_both_probe_handles_preview_physical_angles_and_tied_channels(fallback):
    pw_api = pytest.importorskip("playwright.sync_api")
    package = Path(skin_rotation_view.__file__).parent
    args = {"angle_deg": 0, "language": "en", "three_asset": "/three.min.js",
            "payload": skin_rotation.rotation_payload(120, 50, 18, 8, 30, 8)}
    flags = ["--disable-webgl"] if fallback else ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]

    def serve(route):
        name = route.request.url.rsplit("/", 1)[-1]
        source = "vendor" if name == "three.min.js" else "skin_rotation_component"
        route.fulfill(path=package / source / name)

    with pw_api.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(channel=None if Path(pw.chromium.executable_path).exists() else "chrome", args=flags)
        except pw_api.Error as exc:
            if "not found" in str(exc).lower() or "doesn't exist" in str(exc).lower():
                pytest.skip("The optional interaction test requires Chromium or Chrome")
            raise
        page = browser.new_page(viewport={"width": 540 if fallback else 1050, "height": 690})
        page.route("http://component.test/**", serve)
        page.goto("http://component.test/index.html")
        page.evaluate("""() => {
            window.commits = [];
            addEventListener('message', e => {
                if (e.data.type === 'streamlit:setComponentValue') window.commits.push(e.data.value.angle_deg);
            });
        }""")

        def render():
            page.evaluate("args=>window.postMessage({type:'streamlit:render',args},'*')", args)

        def grip(selector):
            box = page.locator(selector).bounding_box()
            return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

        def check_rows():
            degree = int(page.locator("#angle-value").inner_text().strip("°"))
            expected = args["payload"]["frames"][degree]
            for i, row in enumerate(page.locator("#channel-rows tr").all()):
                assert row.get_attribute("data-peak") == str(i in expected["peak_indices"]).lower()
                signed_pm = float(row.locator(".delta").inner_text().replace("−", "-"))
                assert signed_pm == pytest.approx(expected["delta_pm"][i], abs=.0051)
            return degree

        render()
        stage = page.locator("#rotation-stage")
        page.locator("#angle-value").get_by_text("0°", exact=True).wait_for()
        assert stage.get_attribute("data-mode") == ("2d" if fallback else "3d")
        assert check_rows() == 0
        assert page.locator('#channel-rows tr[data-peak="true"]').count() > 1
        a0, b0 = grip("#probe-a"), grip("#probe-b")
        page.locator("#angle-90").click()
        a90, b90 = grip("#probe-a"), grip("#probe-b")
        page.locator("#angle-0").click()
        page.wait_for_function("window.commits.length===2")
        # Each handle follows its own end of the pair. Orthographic Y scaling
        # must be inverted before atan2 to recover an oblique physical angle.
        cx = (a0[0]+b0[0])/2
        cy = (a0[1]+b0[1])/2
        target = (cx + (b0[0]-cx)*math.cos(math.radians(40)), cy + (b90[1]-cy)*math.sin(math.radians(40)))
        page.mouse.move(*b0)
        page.mouse.down()
        page.mouse.move(*target, steps=12)
        assert check_rows() == pytest.approx(40, abs=1)
        assert page.evaluate("window.commits.length") == 2
        page.mouse.up()
        page.wait_for_function("window.commits.length===3")
        page.locator("#angle-0").click()
        page.mouse.move(*a0)
        page.mouse.down()
        page.mouse.move(*a90, steps=12)
        assert check_rows() == pytest.approx(90, abs=1)
        page.mouse.up()
        stage.press("End")
        assert check_rows() == 180
        args.update(language="zh", payload=skin_rotation.rotation_payload(120, 50, 18, 8, 0, 8))
        render()
        page.get_by_text("方向未定义", exact=True).wait_for()
        assert page.locator("#angle-90").is_disabled()
        assert not page.locator("#probe-b").is_visible()
        assert page.locator('#channel-rows tr[data-peak="true"]').count() == 0
        assert page.locator("#peak-channels").inner_text() == "各通道差异接近零"
        browser.close()
