"""
utils.py — image I/O helpers, depth visualization, and input validation.

Nothing here touches the metric depth values used for geometry — only
copies made for on-screen display.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

import config

log = logging.getLogger("cam2coords.utils")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_image(image_np: Optional[np.ndarray]) -> Optional[str]:
    """Return an error string, or None if the image is usable."""
    if image_np is None:
        return "Please upload an image first."
    if image_np.ndim != 3 or image_np.shape[2] not in (3, 4):
        return "Unsupported image format — please upload a standard RGB JPEG or PNG."
    h, w = image_np.shape[:2]
    if min(h, w) < config.MIN_IMAGE_DIMENSION:
        return f"Image is too small (minimum {config.MIN_IMAGE_DIMENSION}px on each side)."
    return None


def validate_azimuth(azimuth: float) -> Optional[str]:
    if not (config.AZIMUTH_MIN <= azimuth <= config.AZIMUTH_MAX):
        return f"Azimuth must be between {config.AZIMUTH_MIN} and {config.AZIMUTH_MAX} degrees."
    return None


def clamp_pixel(px: float, py: float, width: int, height: int) -> Tuple[int, int]:
    """Clamp a (possibly float, possibly out-of-range) pixel to valid indices."""
    col = int(np.clip(round(px), 0, width - 1))
    row = int(np.clip(round(py), 0, height - 1))
    return col, row


def downscale_if_needed(image_np: np.ndarray) -> np.ndarray:
    """Downscale an image so its longest side is <= MAX_IMAGE_DIMENSION."""
    h, w = image_np.shape[:2]
    longest = max(h, w)
    if longest <= config.MAX_IMAGE_DIMENSION:
        return image_np

    from PIL import Image

    scale = config.MAX_IMAGE_DIMENSION / longest
    new_size = (int(w * scale), int(h * scale))
    log.info("Downscaling image from (%d, %d) to %s", w, h, new_size)
    resized = Image.fromarray(image_np).resize(new_size, Image.LANCZOS)
    return np.array(resized)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def depth_to_rgb(depth_metres: np.ndarray) -> np.ndarray:
    """
    Convert a float32 metric depth array to a plasma-colourised uint8 RGB
    image for *display only*. The source array is never mutated.
    """
    import matplotlib.pyplot as plt

    finite = depth_metres[np.isfinite(depth_metres)]
    if finite.size == 0:
        raise ValueError("Depth map contains no finite values to visualize.")

    d_min, d_max = float(finite.min()), float(finite.max())
    normalised = (depth_metres - d_min) / max(d_max - d_min, 1e-6)
    normalised = np.clip(normalised, 0.0, 1.0)

    cmap = plt.get_cmap("plasma")
    rgba = cmap(normalised)
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    return rgb


def overlay_pixel(
    image_np: np.ndarray,
    px: int,
    py: int,
    radius: int = config.CROSSHAIR_RADIUS_PX,
    color: Tuple[int, int, int] = config.CROSSHAIR_COLOR,
) -> np.ndarray:
    """Draw a crosshair marker on a copy of image_np at (px, py)."""
    out = image_np.copy()
    h, w = out.shape[:2]
    px = int(np.clip(px, 0, w - 1))
    py = int(np.clip(py, 0, h - 1))

    x0, x1 = max(0, px - radius), min(w - 1, px + radius)
    out[py, x0:x1] = color
    y0, y1 = max(0, py - radius), min(h - 1, py + radius)
    out[y0:y1, px] = color
    return out
