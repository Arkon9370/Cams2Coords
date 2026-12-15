"""Build a native x86-64 Cam2Coords standalone distribution."""

import argparse
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--version", default="dev", help="Release version, for example v1.0.0.")
    parser.add_argument("--log-level", choices=("INFO", "DEBUG", "TRACE"), default="INFO")
    parser.add_argument("--windowed", action="store_true", help="Hide the Windows console.")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("Use Python 3.12.")
    if platform.machine().lower() not in ("x86_64", "amd64") or sys.platform not in ("win32", "linux"):
        parser.error("Build natively on x86-64 Windows or Linux.")
    if args.version != "dev" and not re.fullmatch(r"v\d+\.\d+\.\d+(?:-[a-zA-Z0-9.-]+)?", args.version):
        parser.error("Use a tag like v1.0.0 or v1.0.0-rc.1.")
    if args.version != "dev" and any(int(part) > 65535 for part in args.version[1:].split("-")[0].split(".")):
        parser.error("Windows version components cannot exceed 65535.")
    if args.windowed and sys.platform != "win32":
        parser.error("--windowed applies to Windows builds.")
    if not shutil.which("git") or (sys.platform == "linux" and not shutil.which("objdump")):
        parser.error("Install Git and, on Linux, binutils (objdump).")

    work = ROOT / "build"
    distribution = ROOT / "dist"
    environment_dir = ROOT / ".venv-build"
    for directory in (work, distribution, environment_dir):
        if directory.exists():
            shutil.rmtree(directory)
    work.mkdir()
    (work / "BUILD_VERSION").write_text(args.version + "\n", encoding="utf-8")
    venv.EnvBuilder(with_pip=True).create(environment_dir)
    python_path = environment_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

    def run(*command, **options):
        subprocess.run([str(python_path), "-m", *command], cwd=ROOT, check=True, **options)

    run("pip", "install", "-r", f"requirements-torch-{args.variant}.txt")
    run("pip", "install", "-r", "requirements-packaging.txt")
    run("pip", "install", "--no-deps", "-r", "requirements-da3.txt")
    environment = os.environ.copy()
    environment["CAM2COORDS_WINDOWED"] = "1" if args.windowed else "0"
    run(
        "PyInstaller", "--noconfirm", "--workpath", str(work / "pyinstaller"),
        "--distpath", str(distribution), "--log-level", args.log_level,
        "packaging/cam2coords.spec", env=environment,
    )
    shutil.copy2(ROOT / "LICENSE", distribution / "Cam2Coords" / "LICENSE")
    shutil.copy2(ROOT / "assets" / "leaflet" / "LICENSE", distribution / "Cam2Coords" / "LEAFLET-LICENSE")
    print(f"Standalone bundle written to {distribution / 'Cam2Coords'}")


if __name__ == "__main__":
    main()
