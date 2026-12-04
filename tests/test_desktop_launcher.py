import subprocess
import sys

import pytest


def test_backend_arguments_load_the_local_app_offline_under_its_own_url(tmp_path):
    from desktop.launcher import server_arguments

    args = server_arguments(tmp_path, 54321, "lab-example")
    assert args[:2] == ["run", str(tmp_path / "app.py")]
    for flag in ("--server.address=127.0.0.1", "--server.port=54321", "--server.baseUrlPath=lab-example",
                 "--server.headless=true", "--browser.gatherUsageStats=false", "--server.fileWatcherType=none"):
        assert flag in args


def test_server_is_terminated_when_window_start_fails():
    from desktop.launcher import owned_process

    with pytest.raises(RuntimeError, match="window failed"):
        with owned_process([sys.executable, "-c", "import time; time.sleep(90)"]) as child:
            assert child.poll() is None
            raise RuntimeError("window failed")
    assert child.poll() is not None


def test_readiness_handles_child_that_exits_before_serving():
    from desktop.launcher import wait_ready

    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(timeout=10)
    with pytest.raises(RuntimeError):
        wait_ready(child, "http://127.0.0.1:1/lab-example/", timeout=1)


def test_webview_prefers_registered_runtime_and_recovers_from_stale_registration(tmp_path):
    from desktop.launcher import select_runtime

    for version in ("99.1", "102.1", "103.0", "setup"):
        (tmp_path / version).mkdir()
        (tmp_path / version / "msedgewebview2.exe").touch()
    assert select_runtime(lambda folder: folder is None, [tmp_path]) is None
    usable = [str(tmp_path / version) for version in ("99.1", "102.1")]
    assert select_runtime(usable.__contains__, [tmp_path]) == usable[1]
    with pytest.raises(RuntimeError, match="WebView2"):
        select_runtime(lambda _: False, [tmp_path])


def test_new_zip_replaces_previous_release_after_windows_releases_its_handle(tmp_path, monkeypatch):
    from pathlib import Path

    from desktop.build_windows import publish_zip

    package, released = tmp_path / "new.zip", tmp_path / "release.zip"
    package.write_bytes(b"new")
    released.write_bytes(b"previous")
    replace = Path.replace
    locks = [True, True]

    def replace_after_scan(path, destination):
        if locks:
            locks.pop()
            assert destination.read_bytes() == b"previous"
            error = PermissionError("sharing violation")
            error.winerror = 32
            raise error
        return replace(path, destination)

    monkeypatch.setattr(Path, "replace", replace_after_scan)
    assert publish_zip(package, released) == released
    assert released.read_bytes() == b"new"
