"""Archive a native bundle, split large assets and write SHA256 sums."""

import argparse
import hashlib
from pathlib import Path
import re
import tarfile
import zipfile

PART_BYTES = 1900 * 1024**2


def archive_bundle(bundle: Path, path: Path, platform_name: str) -> None:
    if platform_name == "linux":
        with tarfile.open(path, "w:gz", compresslevel=6) as archive:
            archive.add(bundle, arcname="Cam2Coords")
    else:
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for file in sorted(bundle.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(bundle.parent))


def release_files(archive: Path, part_bytes: int) -> list[Path]:
    size = archive.stat().st_size
    if size <= part_bytes:
        return [archive]
    count = (size + part_bytes - 1) // part_bytes
    if count > 999:
        raise ValueError("The archive needs more than 999 parts. Increase --part-bytes.")
    parts = []
    with archive.open("rb") as source:
        for index in range(1, count + 1):
            part = archive.with_name(f"{archive.name}.part{index:03}")
            with part.open("wb") as destination:
                remaining = part_bytes
                while remaining and (block := source.read(min(remaining, 8 * 1024**2))):
                    destination.write(block)
                    remaining -= len(block)
            parts.append(part)
    archive.unlink()
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("windows", "linux"), required=True)
    parser.add_argument("--variant", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--part-bytes", type=int, default=PART_BYTES)
    parser.add_argument("--bundle", type=Path, default=Path("dist/Cam2Coords"))
    parser.add_argument("--output", type=Path, default=Path("build/release"))
    args = parser.parse_args()
    if not re.fullmatch(r"dev|v\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?", args.version):
        parser.error("Invalid release version.")
    if not 1 <= args.part_bytes <= PART_BYTES:
        parser.error(f"Part size must be between 1 and {PART_BYTES} bytes.")
    executable = args.bundle / ("Cam2Coords.exe" if args.platform == "windows" else "Cam2Coords")
    if not executable.is_file():
        parser.error(f"Missing built executable {executable}")
    args.output.mkdir(parents=True, exist_ok=True)
    stem = f"cam2coords-{args.version}-{args.platform}-x64-{args.variant}"
    extension = "zip" if args.platform == "windows" else "tar.gz"
    path = args.output / f"{stem}.{extension}"
    if any(args.output.glob(f"{stem}.*")):
        parser.error(f"Release assets already exist for {stem}. Use an empty output directory.")
    archive_bundle(args.bundle, path, args.platform)
    print(f"{path.name}: {path.stat().st_size} bytes")
    checksums = []
    for asset in release_files(path, args.part_bytes):
        if not 0 < asset.stat().st_size < 2 * 1024**3:
            raise RuntimeError(f"{asset.name} exceeds the GitHub asset limit.")
        with asset.open("rb") as file:
            checksums.append(f"{hashlib.file_digest(file, 'sha256').hexdigest()}  {asset.name}\n")
    (args.output / f"{stem}.sha256").write_text("".join(checksums), encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
