from pathlib import Path
from types import SimpleNamespace

import pytest

from fiber_robotics_sim import installation_view


def test_committed_offset_accepts_only_finite_in_range_ticks():
    decode = installation_view._committed_offset
    assert decode({"event_id": "a", "offset_mm": -1.25}) == -1.25
    assert decode({"event_id": "b", "offset_mm": 0}) == 0.0
    for value in (True, "1", 1.007, 2.05, -2.05, float("nan"), float("inf")):
        assert decode({"event_id": "c", "offset_mm": value}) is None
    for value in (None, {}, 0.5, {"offset_mm": -0.5}):
        assert decode(value) is None


def test_server_only_applies_an_offset_when_the_component_fires(monkeypatch):
    calls = {}
    changed = []
    state = {}

    def declare(name, *, path):
        assert path.is_dir()
        if name == "installation_assets":
            assert (path / "three.min.js").is_file()
            return SimpleNamespace(name="test.installation_assets")
        assert (path / "index.html").is_file()

        def instance(**kwargs):
            calls.update(kwargs)
            return state.get(kwargs["key"])
        return instance

    monkeypatch.setattr(installation_view, "declare_component", declare)
    monkeypatch.setattr(installation_view, "st", SimpleNamespace(session_state=state))
    rows = [{"offset_mm": 0, "strain_ue": 0, "raw_shift_nm": 0.03, "estimated_angle_deg": None}]
    params = {"fiber_offset_mm": 0.0123, "angle_deg": 22, "length_mm": 80}
    installation_view.render_installation(params, rows, "en", changed.append)
    assert calls["rows"] is rows
    assert calls["offset_mm"] == 0.0123
    assert calls["calibrated_offset_mm"] is None
    assert calls["centerline"][0] == [0, 0]
    assert calls["centerline"][-1][1] > 0
    assert not changed
    state[calls["key"]] = {"event_id": "drag1", "offset_mm": -1.25}
    calls["on_change"]()
    assert changed == [-1.25]
    params["calibrated_offset_mm"] = 0.0
    installation_view.render_installation(params, rows, "zh", changed.append)
    assert calls["calibrated_offset_mm"] == 0.0
    assert changed == [-1.25]


@pytest.mark.parametrize("fallback", [False, True], ids=["webgl", "canvas"])
def test_locked_reference_and_live_errors_in_browser(fallback):
    """Exercise the same local component assets with each supported renderer."""
    browser_api = pytest.importorskip("playwright.sync_api")
    package = Path(installation_view.__file__).parent

    def serve(route):
        name = route.request.url.rsplit("/", 1)[-1]
        if name == "three.min.js":
            route.fulfill(path=package / "vendor" / name)
        else:
            route.fulfill(path=package / "installation_component" / name)

    flags = ["--disable-webgl"] if fallback else ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
    with browser_api.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(
                channel=None if Path(pw.chromium.executable_path).exists() else "chrome", args=flags,
            )
        except browser_api.Error as exc:
            if "not found" in str(exc).lower() or "doesn't exist" in str(exc).lower():
                pytest.skip("Chromium or Google Chrome is required for the optional browser test")
            raise
        page = browser.new_page(viewport={"width": 480, "height": 600})
        page.route("http://component.test/**", serve)
        page.goto("http://component.test/index.html")
        args = {
            "centerline": [[0, 0], [10, 0.5], [20, 2]], "angle_deg": 10, "offset_mm": 1,
            "rows": [
                {"offset_mm": 0, "strain_ue": 0, "raw_shift_nm": 0.02, "estimated_angle_deg": 0,
                 "offset_error_mm": -1, "error_deg": -10},
                {"offset_mm": 1, "strain_ue": 200, "raw_shift_nm": 0.3, "estimated_angle_deg": 10,
                 "offset_error_mm": 0, "error_deg": 0},
                {"offset_mm": 1.05, "strain_ue": 210, "raw_shift_nm": 0.32, "estimated_angle_deg": 10.5,
                 "offset_error_mm": 0.05, "error_deg": 0.5},
            ],
            "language": "en", "three_asset": "/three.min.js",
        }

        def render():
            page.evaluate("args => window.postMessage({type:'streamlit:render',args}, '*')", args)

        def path_image():
            return page.locator("#reference-path").evaluate("canvas => canvas.toDataURL()")

        render()
        page.get_by_text("+1.00 mm", exact=True).wait_for()
        assert page.locator("#section").is_visible() == fallback
        assert not page.locator("#reference-path").is_visible()
        assert not page.locator("#offset-error").is_visible()

        # The live and nominal positions coincide when first locked.
        args["calibrated_offset_mm"] = 1
        render()
        page.get_by_text("Calibration position +1.00 mm").wait_for()
        assert page.locator("#reference-path").is_visible()
        before = path_image()
        stage = page.locator("#stage")
        stage.press("ArrowRight")
        page.get_by_text("+0.05 mm", exact=True).wait_for()
        assert page.locator("#angle-error").inner_text() == "+0.50°"
        assert path_image() == before

        def grip_center():
            rect = page.locator("#grip").bounding_box()
            return rect["x"] + rect["width"] / 2, rect["y"] + rect["height"] / 2

        args["offset_mm"] = 0
        render()
        page.locator("#position").get_by_text("0.00 mm", exact=True).wait_for()
        neutral = grip_center()
        args["offset_mm"] = 1
        render()
        page.locator("#position").get_by_text("+1.00 mm", exact=True).wait_for()
        page.mouse.move(*grip_center())
        page.mouse.down()
        page.mouse.move(*neutral, steps=24)
        assert page.locator("#offset-error").inner_text() == "−1.00 mm"
        assert page.locator("#angle-error").inner_text() == "−10.00°"
        assert path_image() == before
        page.mouse.up()

        if not fallback:
            # Orbit changes the projection of the fixed calibration curve.
            page.mouse.move(8, 90)
            page.mouse.down()
            page.mouse.move(50, 85, steps=4)
            page.mouse.up()
            assert path_image() != before

        # A locked neutral layer is distinct from an unlocked reference.
        args.update(calibrated_offset_mm=0, language="zh", offset_mm=0)
        args["rows"] = [{"offset_mm": 0, "strain_ue": 0, "raw_shift_nm": 0.02, "estimated_angle_deg": None,
                         "offset_error_mm": 0, "error_deg": None}]
        render()
        page.get_by_text("标定位置 0.00 mm").wait_for()
        assert page.locator("#reference-path").is_visible()
        assert page.locator("#angle-error").inner_text() == "不可反演"
        args["calibrated_offset_mm"] = None
        render()
        page.locator("#reference-path").wait_for(state="hidden")
        assert not page.locator("#angle-error").is_visible()
        browser.close()
