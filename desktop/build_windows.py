"""Build and zip the Windows x64 portable version in the selected directory."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile


def archive_bundle(bundle, destination):
    shutil.copy2(Path(__file__).with_name("使用说明.txt"), bundle / "使用说明.txt")
    with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for file in sorted(bundle.rglob("*")):
            if file.is_file():
                archive.write(file, file.relative_to(bundle.parent))


def publish_zip(package, destination):
    # Windows can briefly hold a newly written ZIP during indexing or scanning.
    for delay in (0.1, 0.2, 0.5, 1, 2):
        try:
            return package.replace(destination)
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (32, 33):
                raise
            time.sleep(delay)
    return package.replace(destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("dist"))
    output = cli.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    # Keep dependency paths independent of the release destination's depth.
    with tempfile.TemporaryDirectory(prefix="frl-") as scratch:
        build = Path(scratch)
        subprocess.run([sys.executable, "-m", "PyInstaller", "--distpath", str(build / "dist"),
                        "--workpath", str(build / "work"), str(root / "desktop/lab.spec")], cwd=root, check=True)
        # Stage the ZIP on its destination volume so replacement is atomic.
        with tempfile.TemporaryDirectory(prefix="zip-", dir=output) as staging:
            package = Path(staging) / "光纤机器人实验室-Windows-x64.zip"
            archive_bundle(build / "dist/光纤机器人实验室", package)
            print(publish_zip(package, output / package.name))
