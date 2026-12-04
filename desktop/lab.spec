# Windows x64, one-folder build. Run with PyInstaller in a clean build environment.
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

root = Path(SPECPATH).parent
datas = [
    (str(root / "app.py"), "."),
    (str(root / ".streamlit" / "config.toml"), ".streamlit"),
    (str(root / "docs" / "STEP_BY_STEP_GUIDE.md"), "docs"),
    (str(root / "THIRD_PARTY_NOTICES.md"), "."),
]
datas += collect_data_files("streamlit", excludes=[".agents/**"]) + collect_data_files("fiber_robotics_sim")
for package in ("streamlit", "pywebview", "plotly"):
    datas += copy_metadata(package, recursive=True)

analysis = Analysis(
    [str(root / "desktop" / "launcher.py")], pathex=[str(root)], datas=datas, binaries=[],
    hiddenimports=collect_submodules("fiber_robotics_sim") + [
        "webview.platforms.winforms", "webview.platforms.edgechromium",
        "streamlit.runtime.scriptrunner.magic_funcs", "plotly.graph_objects", "plotly.subplots",
    ],
    module_collection_mode={"fiber_robotics_sim": "py", "streamlit": "pyz+py"},
    excludes=["pytest", "playwright", "IPython", "matplotlib", "tkinter", "PyQt5", "PyQt6",
              "PySide2", "PySide6", "webview.platforms.cef", "webview.platforms.qt", "webview.platforms.gtk",
              "webview.platforms.cocoa"],
)
pyz = PYZ(analysis.pure)
exe = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name="光纤机器人实验室",
          console=False, upx=False)
dist = COLLECT(exe, analysis.binaries, analysis.datas, name="光纤机器人实验室", upx=False)
