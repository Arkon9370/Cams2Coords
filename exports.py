"""Temporary per-download paths for the Gradio file components."""

from pathlib import Path
from tempfile import NamedTemporaryFile


def write_export(content: str, extension: str, directory: str | Path | None = None) -> str:
    if directory is not None:
        Path(directory).mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", prefix="cam2coords-", suffix=extension, dir=directory, delete=False
    ) as output:
        output.write(content)
    return str(Path(output.name).resolve())
