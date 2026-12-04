"""Native Windows window and private loopback server for the portable lab."""

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import logging
import multiprocessing
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

TITLE = "光纤机器人实验室"


def resources():
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[1]


def server_arguments(root, port, base):
    return [
        "run", str(root / "app.py"), "--server.address=127.0.0.1",
        f"--server.port={port}", f"--server.baseUrlPath={base}",
        "--server.headless=true", "--server.fileWatcherType=none",
        "--browser.gatherUsageStats=false", "--global.developmentMode=false",
    ]


def watch_parent(pid):
    """Release the server even if Windows forcibly ends the desktop window."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        os._exit(1)
    try:
        kernel.WaitForSingleObject(handle, 0xFFFFFFFF)
    finally:
        kernel.CloseHandle(handle)
    os._exit(0)


def serve(port, base, parent_pid, log):
    with open(log, "a", encoding="utf-8", buffering=1) as stream:
        sys.stdout = sys.stderr = stream
        try:
            threading.Thread(target=watch_parent, args=(parent_pid,), daemon=True).start()
            root = resources()
            os.chdir(root)  # Load the bundled .streamlit theme.
            os.environ["FIBER_ROBOTICS_DESKTOP"] = "1"
            from streamlit.web.cli import main

            main(args=server_arguments(root, port, base), standalone_mode=False)
        except Exception:
            traceback.print_exc()
            return 1
    return 0


@contextmanager
def owned_process(command):
    child = subprocess.Popen(command, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        yield child
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def wait_ready(child, url, timeout=75):
    local = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError(f"本地实验服务提前退出（{child.returncode}）。")
        try:
            with local.open(url + "_stcore/health", timeout=0.6) as response:
                if response.read(16).strip() == b"ok":
                    return
        except (OSError, URLError):
            pass
        time.sleep(0.12)
    raise RuntimeError("等待本地实验服务启动超时。")


def select_runtime(probe, install_roots):
    """Use automatic discovery first, then probe installed Evergreen versions."""
    if probe(None):
        return None
    for root in install_roots:
        candidates = [exe.parent for exe in root.glob("*/msedgewebview2.exe")
                      if all(part.isdecimal() for part in exe.parent.name.split("."))]
        for folder in sorted(candidates, key=lambda p: tuple(map(int, p.name.split("."))), reverse=True):
            if probe(str(folder)):
                return str(folder)
    raise RuntimeError("未检测到可用的 Microsoft Edge WebView2 Runtime。请安装 x64 Evergreen Runtime 后再打开实验室。")


def webview_runtime(webview):
    loader = Path(webview.__file__).parent / "lib/runtimes/win-x64/native/WebView2Loader.dll"
    get_version = ctypes.WinDLL(str(loader)).GetAvailableCoreWebView2BrowserVersionString
    get_version.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_void_p)]
    get_version.restype = ctypes.c_long
    free = ctypes.windll.ole32.CoTaskMemFree
    free.argtypes = [ctypes.c_void_p]
    free.restype = None

    def probe(folder):
        version = ctypes.c_void_p()
        result = get_version(folder, ctypes.byref(version))
        try:
            return result == 0 and bool(version.value)
        finally:
            free(version)

    roots = [Path(os.environ[key]) / "Microsoft/EdgeWebView/Application"
             for key in ("LOCALAPPDATA", "ProgramFiles(x86)", "ProgramFiles") if key in os.environ]
    return select_runtime(probe, roots)


def desktop(log):
    import webview

    webview.settings["WEBVIEW2_RUNTIME_PATH"] = webview_runtime(webview)
    command = [sys.executable]
    if not getattr(sys, "frozen", False):
        command.append(str(Path(__file__).resolve()))
    for attempt in range(3):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = "lab-" + uuid4().hex
        url = f"http://127.0.0.1:{port}/{base}/"
        with owned_process([*command, "--serve", str(port), base, str(os.getpid()), str(log)]) as child:
            try:
                wait_ready(child, url)
            except RuntimeError:
                if attempt < 2 and child.poll() is not None:
                    continue
                raise
            webview.settings["ALLOW_DOWNLOADS"] = True
            webview.create_window(TITLE, url, width=1440, height=940, min_size=(720, 520),
                                  text_select=True, background_color="#EEF1F4")
            logger = logging.getLogger("pywebview")
            with log.open("a", encoding="utf-8", buffering=1) as stream:
                handler = logging.StreamHandler(stream)
                logger.addHandler(handler)
                try:
                    webview.start(gui="edgechromium", localization={"windows.fileFilter.allFiles": "所有文件"})
                finally:
                    logger.removeHandler(handler)
            return


def main():
    multiprocessing.freeze_support()
    if sys.argv[1:2] == ["--serve"]:
        _, _, port, base, pid, log = sys.argv
        return serve(int(port), base, int(pid), log)
    with tempfile.NamedTemporaryFile(prefix="FiberRoboticsLab-", suffix=".log", delete=False) as file:
        log = Path(file.name)
    try:
        desktop(log)
    except Exception as exc:
        with log.open("a", encoding="utf-8") as stream:
            traceback.print_exc(file=stream)
        ctypes.windll.user32.MessageBoxW(None, f"{exc}\n\n请确认已安装 Microsoft Edge WebView2 Runtime。\n启动日志：{log}", TITLE, 0x10)
        return 1
    log.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
