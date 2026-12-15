# -*- mode: python ; coding: utf-8 -*-
import os
import re
import sys
from importlib.metadata import distributions
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

root = Path(SPECPATH).parent
build_version = root / "build" / "BUILD_VERSION"
version = build_version.read_text(encoding="utf-8").strip()
windows = sys.platform == "win32"

datas = [(str(root / "assets" / "leaflet"), "assets/leaflet"), (str(build_version), ".")]
# Gradio serves the frontend from templates/frontend and discovers component assets.
for package in ("gradio", "gradio_client", "depth_anything_3"):
    datas += collect_data_files(package, includes=["configs/*.yaml"] if package == "depth_anything_3" else None)
    datas += copy_metadata(package.replace("_", "-"))
datas += copy_metadata("huggingface-hub")
# Gradio dependencies read these files directly when imported.
for package in ("safehttpx", "groovy"):
    datas += collect_data_files(package, includes=["version.txt"])

# Preserve third-party notices shipped with the dependency wheels.
for distribution in distributions():
    for entry in distribution.files or ():
        if not entry.parts[0].endswith((".dist-info", ".egg-info")):
            continue
        if "licenses" in entry.parts or entry.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE")):
            license_path = Path(distribution.locate_file(entry))
            if license_path.is_file():
                datas.append((str(license_path), str(Path("third-party-licenses") / entry.parent)))

# DA3 resolves model constructors from YAML, including the DINOv2 namespace
# package, which has no __init__.py. Uvicorn also resolves protocols by name.
hiddenimports = [
    "depth_anything_3.model.da3",
    "depth_anything_3.model.dinov2.dinov2",
    "depth_anything_3.model.dualdpt",
    "depth_anything_3.model.dpt",
    "depth_anything_3.model.cam_enc",
    "depth_anything_3.model.cam_dec",
    "depth_anything_3.model.gsdpt",
    "depth_anything_3.model.gs_adapter",
    "uvicorn.logging", "uvicorn.loops.asyncio", "uvicorn.protocols.http.h11_impl",
    "uvicorn.lifespan.on",
]
analysis = Analysis(
    [str(root / "desktop.py")],
    pathex=[str(root)],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["pytest", "IPython", "notebook", "tkinter", "PyQt5", "PyQt6", "PySide6"],
    # Gradio inspects component source. DA3 and e3nn use TorchScript.
    module_collection_mode={"gradio": "pyz+py", "depth_anything_3": "pyz+py", "e3nn": "pyz+py"},
    hooksconfig={"matplotlib": {"backends": ["Agg"]}},
)
archive = PYZ(analysis.pure)
windows_options = {}
if windows:
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo,
    )

    match = re.match(r"v?(\d+)\.(\d+)\.(\d+)", version)
    file_version = (*map(int, match.groups()), 0) if match else (0, 0, 0, 0)
    windows_options["version"] = VSVersionInfo(
        ffi=FixedFileInfo(filevers=file_version, prodvers=file_version, mask=0x3F, OS=0x40004, fileType=1),
        kids=[
            StringFileInfo([StringTable("040904B0", [
                StringStruct("FileDescription", "Cam2Coords"),
                StringStruct("FileVersion", version),
                StringStruct("ProductName", "Cam2Coords"),
                StringStruct("ProductVersion", version),
                StringStruct("OriginalFilename", "Cam2Coords.exe"),
            ])]),
            VarFileInfo([VarStruct("Translation", [1033, 1200])]),
        ],
    )

exe = EXE(
    archive, analysis.scripts, [],
    exclude_binaries=True,
    name="Cam2Coords",
    console=not (windows and os.getenv("CAM2COORDS_WINDOWED") == "1"),
    upx=False,
    **windows_options,
)
bundle = COLLECT(exe, analysis.binaries, analysis.datas, name="Cam2Coords", upx=False)
