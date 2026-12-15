"""Loopback-only launcher for the standalone Cam2Coords distribution."""

from __future__ import annotations

import argparse
import errno
import logging
from logging.handlers import RotatingFileHandler
import multiprocessing
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
from urllib.request import urlopen
import webbrowser

import config
from resources import resource_path

log = logging.getLogger("cam2coords")
HOST = "127.0.0.1"


def user_directory() -> Path:
    if os.name == "nt":
        base = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return writable_directory(base / "Cam2Coords")


def writable_directory(path: Path) -> Path:
    directory = path.expanduser().resolve()
    if getattr(sys, "frozen", False) and directory.is_relative_to(Path(sys.executable).resolve().parent):
        raise ValueError("Choose a data or model cache directory outside the standalone bundle.")
    return directory


def listening_socket(port: int) -> socket.socket:
    listener = socket.socket()
    try:
        try:
            listener.bind((HOST, port))
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE and getattr(exc, "winerror", None) != 10048:
                raise
            listener.bind((HOST, 0))
        listener.listen()
    except OSError:
        listener.close()
        raise
    return listener


def check_http(url: str, server) -> None:
    deadline = time.monotonic() + 45
    while not server.started:
        if server.should_exit or time.monotonic() >= deadline:
            raise RuntimeError("The local server did not start.")
        time.sleep(0.05)
    for route, content in (("/health", b'"ok"'), ("/", b"Cam2Coords"), ("/theme.css", b"--")):
        with urlopen(url + route, timeout=5) as response:
            body = response.read()
            if content not in body:
                raise RuntimeError(f"Unexpected HTTP response for {route}")
            if route == "/":
                script = re.search(rb'<script type="module"[^>]+src="(?:\./|/)?(assets/[^"<>]+\.js)"', body)
                if script is None:
                    raise RuntimeError("The Gradio HTML has no bundled JavaScript entry point.")
                with urlopen(f"{url}/{script[1].decode('ascii')}", timeout=5) as asset:
                    if not asset.read(1) or "javascript" not in asset.headers.get("Content-Type", ""):
                        raise RuntimeError("Could not serve the Gradio JavaScript entry point.")


def open_browser(url: str, server) -> None:
    try:
        check_http(url, server)
        if sys.platform.startswith("linux") and getattr(sys, "frozen", False):
            environment = os.environ.copy()
            original = environment.pop("LD_LIBRARY_PATH_ORIG", None)
            environment.pop("LD_LIBRARY_PATH", None)
            if original:
                environment["LD_LIBRARY_PATH"] = original
            subprocess.Popen(["xdg-open", url], env=environment)
        elif not webbrowser.open(url):
            log.warning("Open %s in a browser.", url)
    except (OSError, RuntimeError):
        log.warning("Open %s in a browser.", url)


def check_inference() -> None:
    """Check installed native libraries and exercise the mock photo pipeline offline."""
    import torch
    import torchvision
    from depth_anything_3.api import MODEL_REGISTRY
    from depth_anything_3.cfg import import_item, load_config
    from omegaconf import OmegaConf
    from PIL import Image

    from app import process_image
    from map_preview import render_map
    from model import FakeDepthEstimator
    from pipeline import choose_intrinsics, locate

    if torchvision.ops.nms(torch.zeros((1, 4)), torch.ones(1), 0.5).item() != 0:
        raise RuntimeError("Torchvision CPU self-test failed.")

    def check_objects(node):
        if isinstance(node, dict):
            if "__object__" in node:
                target = node["__object__"]
                import_item(target["path"], target["name"])
            for child in node.values():
                check_objects(child)
        elif isinstance(node, list):
            for child in node:
                check_objects(child)

    model_config = load_config(str(MODEL_REGISTRY["da3nested-giant-large"]))
    check_objects(OmegaConf.to_container(model_config, resolve=True))
    with TemporaryDirectory(prefix="selftest-", dir=user_directory()) as temp:
        photo = Path(temp) / "test.png"
        Image.new("RGB", (32, 32)).save(photo)
        prepared, _, _, _ = process_image(photo, FakeDepthEstimator())
    point = locate(choose_intrinsics(prepared), (16, 16), 0, 0, 0, "Self-test")
    if point.latitude <= 0 or "<iframe" not in render_map((point,)):
        raise RuntimeError("Synthetic depth or map self-test failed.")


def main() -> int:
    version_file = resource_path("BUILD_VERSION")
    version = version_file.read_text(encoding="utf-8").strip() if version_file.is_file() else "dev"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"Cam2Coords {version}")
    parser.add_argument("--device", choices=config.DA3_DEVICES, default=os.getenv("CAM2COORDS_DEVICE", "auto"))
    parser.add_argument("--port", type=int, help="Preferred local port (default: 8000, 0 selects a free port).")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--selftest", action="store_true", help="Check HTTP, native libraries and synthetic depth.")
    parser.add_argument("--mock", action="store_true", help="Use synthetic depth offline.")
    parser.add_argument("--models-dir", type=Path, help="Set the checkpoint cache directory.")
    parser.add_argument("--checkpoint-dir", type=Path, help="Use an existing config.json and model.safetensors.")
    parser.add_argument("--resolution", type=int, help="DA3 longest-side resolution (default: 504 pixels).")
    args = parser.parse_args()
    try:
        port = args.port if args.port is not None else int(os.getenv("CAM2COORDS_PORT", "8000"))
        if not 0 <= port <= 65535:
            raise ValueError("Port must be between 0 and 65535.")
        if args.device not in config.DA3_DEVICES:
            raise ValueError("Device must be auto, cpu, or cuda.")
    except ValueError as exc:
        parser.error(str(exc))

    try:
        data = user_directory()
        data.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(level=logging.INFO, handlers=[
            logging.StreamHandler(),
            RotatingFileHandler(data / "cam2coords.log", maxBytes=2_000_000, backupCount=2, encoding="utf-8"),
        ])
        logging.getLogger("httpx").setLevel(logging.WARNING)
        return serve(args, port)
    except Exception:
        log.exception("Cam2Coords could not complete %s.", "the self-test" if args.selftest else "startup")
        return 1


def serve(args, port: int) -> int:
    data = user_directory()
    models = writable_directory(args.models_dir or data / "models")
    if not (args.mock or args.selftest or args.checkpoint_dir):
        models.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        GRADIO_TEMP_DIR=str(data / "uploads"), HF_HOME=str(data / "huggingface"),
        MPLCONFIGDIR=str(data / "matplotlib"), GRADIO_ANALYTICS_ENABLED="False",
    )
    sys.dont_write_bytecode = True

    import gradio
    from fastapi import FastAPI
    import uvicorn

    from app import build_demo

    mock = args.mock or args.selftest
    estimator = None
    if mock:
        log.info("Device: cpu (synthetic depth)")
    else:
        import torch

        from desktop_models import DesktopEstimator
        from model import ModelError

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            reason = "CUDA available" if device == "cuda" else "CUDA unavailable"
        else:
            reason = "explicit selection"
        if device == "cuda" and not torch.cuda.is_available():
            raise ModelError("CUDA is unavailable. Use --device cpu or install a compatible NVIDIA driver and CUDA build.")
        log.info("Device: %s (%s)", device, reason)
        estimator = DesktopEstimator(
            device=device, process_resolution=args.resolution, checkpoint_dir=args.checkpoint_dir, models_dir=models,
        )

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @api.get("/health")
    def health():
        return {"status": "ok"}

    with listening_socket(0 if args.selftest else port) as listener:
        active_port = listener.getsockname()[1]
        url = f"http://{HOST}:{active_port}"
        gradio.mount_gradio_app(
            api, build_demo(estimator, mock=mock), "/", server_name=HOST, server_port=active_port,
            show_api=False, ssr_mode=False, blocked_paths=[str(resource_path())] if getattr(sys, "frozen", False) else [],
        )
        server = uvicorn.Server(uvicorn.Config(
            api, host=HOST, port=active_port, loop="asyncio", http="h11", ws="none",
            access_log=False, timeout_graceful_shutdown=3,
        ))
        if args.selftest:
            worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
            worker.start()
            try:
                check_http(url, server)
                check_inference()
            finally:
                server.should_exit = True
                worker.join(timeout=10)
            log.info("Self-test passed (HTTP and offline CPU checks).")
            return 0
        log.info("Cam2Coords is available at %s", url)
        if not args.no_browser:
            Thread(target=open_browser, args=(url, server), daemon=True).start()
        server.run(sockets=[listener])
        return 0 if server.started else 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
