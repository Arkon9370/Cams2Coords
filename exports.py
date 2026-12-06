"""Temporary per-download paths for the Gradio file components."""

from pathlib import Path
from tempfile import NamedTemporaryFile


def write_export(content: str, extension: str) -> str:
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", prefix="cam2coords-", suffix=extension, delete=False
    ) as output:
        output.write(content)
    return str(Path(output.name).resolve())
