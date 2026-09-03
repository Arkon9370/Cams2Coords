"""
model.py — Depth Anything V3 loading and metric depth inference.

Keeps the raw float32 metric depth map throughout (never normalized to
uint8) — this was a documented bug in the original notebook that has been
fixed and is preserved here.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from PIL import Image

import config

log = logging.getLogger("cam2coords.model")


@dataclass
class DepthResult:
    """Output of a depth-model inference pass."""

    depth_metres: np.ndarray  # float32, shape (H, W), metric depth in metres
    focal_length_px: float
    image_width: int
    image_height: int


class DepthEstimator:
    """
    Thin wrapper around a HuggingFace `AutoModelForDepthEstimation` checkpoint.

    Loaded once and reused across requests — do not re-instantiate per call,
    model loading is the most expensive part of the pipeline.
    """

    def __init__(self, model_name: str = config.MODEL_NAME, device: Optional[torch.device] = None):
        self.model_name = model_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        log.info("Loading depth model '%s' on %s ...", self.model_name, self.device)
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(self.model_name, torch_dtype=self.dtype)
            .to(self.device)
            .eval()
        )
        log.info("Depth model loaded successfully.")

    @torch.inference_mode()
    def infer(self, image_np: np.ndarray) -> DepthResult:
        """
        Run inference on a uint8 RGB image (H, W, 3) and return metric depth.

        Raises ValueError if the model output contains no usable depth.
        """
        if image_np is None or image_np.ndim != 3 or image_np.shape[2] != 3:
            raise ValueError("Expected a uint8 RGB image array of shape (H, W, 3).")

        h, w = image_np.shape[:2]
        pil_image = Image.fromarray(image_np)

        inputs = self.processor(images=pil_image, return_tensors="pt").to(
            self.device, dtype=self.dtype
        )
        outputs = self.model(**inputs)

        post = self.processor.post_process_depth_estimation(outputs, target_sizes=[(h, w)])[0]

        depth_metres = post["predicted_depth"].float().cpu().numpy()
        if not np.isfinite(depth_metres).any():
            raise ValueError("Depth model returned no finite depth values.")

        # focal_length is reported as a fraction of image width; convert to px.
        focal_length_norm = float(post.get("focal_length", w / (2 * math.pi)))
        focal_length_px = focal_length_norm * w

        log.info(
            "Depth map: min=%.2f m max=%.2f m focal_length=%.1f px",
            np.nanmin(depth_metres), np.nanmax(depth_metres), focal_length_px,
        )

        return DepthResult(
            depth_metres=depth_metres,
            focal_length_px=focal_length_px,
            image_width=w,
            image_height=h,
        )
