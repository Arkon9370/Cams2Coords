"""Official DA3 inference and a deterministic offline estimator."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Protocol

import numpy as np

import config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    def scaled(self, source: tuple[int, int], target: tuple[int, int]) -> Intrinsics:
        sx, sy = target[0] / source[0], target[1] / source[1]
        return Intrinsics(self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy)


@dataclass(frozen=True)
class DepthResult:
    depth_metres: np.ndarray
    image: np.ndarray
    sky_mask: np.ndarray
    intrinsics: Intrinsics
    intrinsics_source: str
    # DA3 metric depth is proportional to the focal length used to scale it.
    depth_scales_with_focal: bool = False

    @property
    def size(self) -> tuple[int, int]:
        height, width = self.depth_metres.shape
        return width, height


class Estimator(Protocol):
    def infer(self, image_np: np.ndarray) -> DepthResult: ...


class ModelError(RuntimeError):
    """An actionable inference failure."""


def focal_from_35mm(equivalent: float, size: tuple[int, int]) -> float:
    """Convert a 35 mm equivalent focal length to pixels using the frame diagonal."""
    return equivalent * math.hypot(*size) / math.hypot(36, 24)


def _adapt_metric_prediction(prediction, sky: np.ndarray | None) -> DepthResult:
    """Scale the single-branch metric network with an assumed focal length.

    This network returns no intrinsics. choose_intrinsics rescales the depth when the
    photo or the user supplies a focal length.
    """
    raw = np.asarray(prediction.depth[0], dtype=np.float32)
    image = prediction.processed_images[0]
    if sky is None or sky.shape != raw.shape or image.shape[:2] != raw.shape:
        raise ModelError("DA3 did not return aligned image, depth and sky data. Check the pinned DA3 installation.")
    height, width = raw.shape
    focal = focal_from_35mm(config.ASSUMED_FOCAL_35MM, (width, height))
    return DepthResult(
        raw * np.float32(focal / config.DA3_CANONICAL_FOCAL), image, sky.astype(bool, copy=False),
        Intrinsics(focal, focal, width / 2, height / 2),
        f"Assumed {config.ASSUMED_FOCAL_35MM:g} mm phone lens", depth_scales_with_focal=True,
    )


def _adapt_prediction(prediction, branch_sky: np.ndarray | None) -> DepthResult:
    if prediction.is_metric != 1:
        raise ModelError("DA3 did not return metric depth. Check the installed checkpoint and package.")
    depth = np.asarray(prediction.depth[0], dtype=np.float32)
    image = prediction.processed_images[0]
    sky = branch_sky if branch_sky is not None else (
        prediction.sky[0] if prediction.sky is not None else None
    )
    if sky is None or sky.shape != depth.shape or image.shape[:2] != depth.shape:
        raise ModelError("DA3 did not return aligned image, depth and sky data. Check the pinned DA3 installation.")
    if prediction.intrinsics is None:
        raise ModelError("DA3 did not return predicted intrinsics. Check the installed checkpoint and package.")
    k = prediction.intrinsics[0]
    intrinsics = Intrinsics(float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]))
    return DepthResult(depth, image, sky.astype(bool, copy=False), intrinsics, "DA3 prediction", True)


class DepthEstimator:
    def __init__(
        self,
        model_key: str | None = None,
        device: str | None = None,
        process_resolution: int | None = None,
        checkpoint_dir: Path | None = None,
    ):
        model_key = model_key or os.getenv("CAM2COORDS_MODEL", config.DEFAULT_MODEL)
        if model_key not in config.MODELS:
            raise ValueError(f"Model must be one of: {', '.join(config.MODELS)}.")
        self.spec = config.MODELS[model_key]
        self.device = str(device) if device is not None else os.getenv("CAM2COORDS_DEVICE", "auto")
        if self.device not in config.DA3_DEVICES and not self.device.startswith("cuda:"):
            raise ValueError("DA3 device must be auto, cpu, or cuda.")
        if process_resolution is None:
            process_resolution = int(os.getenv("CAM2COORDS_DA3_RESOLUTION", str(config.DA3_PROCESS_RESOLUTION)))
        self.process_resolution = process_resolution
        if self.process_resolution < 56 or self.process_resolution % 14:
            raise ValueError("DA3 resolution must be a multiple of 14 and at least 56 pixels.")
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        if self.checkpoint_dir is not None and not all(
            (self.checkpoint_dir / filename).is_file() for filename in ("config.json", "model.safetensors")
        ):
            raise ValueError("Checkpoint directory must contain config.json and model.safetensors.")
        self._model = None
        self._lock = Lock()

    def weight_bytes(self) -> int:
        if self.checkpoint_dir is not None:
            return (self.checkpoint_dir / "model.safetensors").stat().st_size
        return self.spec.weight_bytes

    def resolve_device(self, torch) -> str:
        """Select a device that can hold the weights. Auto mode falls back to CPU."""
        device = self.device
        if device == "cpu":
            return device
        if not torch.cuda.is_available():
            if device == "auto":
                return "cpu"
            raise ModelError(
                "CUDA is unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch installation, "
                "or restart with --device cpu or --mock."
            )
        device = "cuda" if device == "auto" else device
        gpu = torch.device(device)
        if gpu.index is not None and gpu.index >= torch.cuda.device_count():
            raise ModelError(f"CUDA device {gpu.index} is unavailable. Select an installed CUDA device.")
        if torch.cuda.get_device_properties(gpu).total_memory < self.weight_bytes():
            size = f"{self.weight_bytes() / 2**30:.2f} GiB"
            if self.device == "auto":
                log.warning("The GPU cannot hold the %s checkpoint weights. Using the CPU.", size)
                return "cpu"
            raise ModelError(
                f"This GPU has less than the {size} required by the checkpoint weights alone. "
                "Use --model da3metric-large, --device cpu with enough system RAM, or --mock."
            )
        return device

    def _load(self, torch):
        device = self.resolve_device(torch)
        try:
            from depth_anything_3.api import DepthAnything3
        except ImportError as exc:
            raise ModelError("DA3 is unavailable. Install the inference dependencies from the README.") from exc

        class InferenceModel(DepthAnything3):
            @torch.inference_mode()
            def forward(self, image, *args, **kwargs):
                # Upstream also enables autocast on CPU. Keep CPU and the DA3 heads
                # in FP32, and use FP16 autocast for CUDA backbone operations.
                with torch.autocast(
                    device_type=image.device.type,
                    enabled=image.device.type == "cuda",
                    dtype=torch.float16,
                ):
                    return self.model(image, *args, **kwargs)

        try:
            source = str(self.checkpoint_dir) if self.checkpoint_dir else self.spec.repo_id
            model = InferenceModel.from_pretrained(source, revision=self.spec.revision)
            log.info("Loaded %s on %s", source, device)
            return model.to(device=device, dtype=torch.float32).eval()
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:
            raise ModelError("Could not load the DA3 checkpoint. Check your network, disk space and installation.") from exc

    def infer(self, image_np: np.ndarray) -> DepthResult:
        if image_np.ndim != 3 or image_np.shape[2] != 3 or image_np.dtype != np.uint8 or not image_np.size:
            raise ValueError("Expected a non-empty uint8 RGB image.")
        height, width = image_np.shape[:2]
        if round(min(height, width) * self.process_resolution / max(height, width)) < 7:
            raise ValueError("This image is too narrow at the selected DA3 resolution. Try a less elongated crop.")
        try:
            import torch
        except ImportError as exc:
            raise ModelError("PyTorch is unavailable. Install the inference dependencies from the README.") from exc

        with self._lock:
            try:
                if self._model is None:
                    self._model = self._load(torch)
                branch_sky = None

                def capture_sky(_module, _inputs, output):
                    nonlocal branch_sky
                    branch_sky = (output.sky[0, 0] >= 0.3).cpu().numpy()

                # The nested network has a metric branch. The metric-only network is that branch.
                network = self._model.model
                nested = hasattr(network, "da3_metric")
                metric_branch = network.da3_metric if nested else network
                hook = metric_branch.register_forward_hook(capture_sky)
                try:
                    prediction = self._model.inference(
                        [image_np], process_res=self.process_resolution, process_res_method="upper_bound_resize"
                    )
                finally:
                    hook.remove()
                return (_adapt_prediction if nested else _adapt_metric_prediction)(prediction, branch_sky)
            except torch.OutOfMemoryError as exc:
                raise ModelError(
                    "DA3 ran out of memory. Close other GPU workloads or restart with a lower "
                    "--resolution (for example 336). If loading fails, use a device with more memory."
                ) from exc
            except AssertionError as exc:
                if str(exc) == "Insufficient non-sky pixels for alignment":
                    raise ModelError("DA3 found too little non-sky content. Try a photo with more visible ground.") from exc
                raise


class FakeDepthEstimator:
    """A plane with an optional x/y ramp in metres per pixel."""

    def __init__(self, depth_m: float = 30.0, ramp: tuple[float, float] = (0.0, 0.0)):
        self.depth_m = depth_m
        self.ramp = ramp

    def infer(self, image_np: np.ndarray) -> DepthResult:
        height, width = image_np.shape[:2]
        x, y = np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
        depth = self.depth_m + self.ramp[0] * x[None, :] + self.ramp[1] * y[:, None]
        intrinsics = Intrinsics(float(width), float(width), width / 2, height / 2)
        return DepthResult(depth, image_np, np.zeros_like(depth, dtype=bool), intrinsics, "Synthetic camera")
