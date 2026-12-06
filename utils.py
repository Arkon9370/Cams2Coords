"""Upload normalization, input validation and display-only image helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config


def load_image(path: str | Path | None) -> tuple[np.ndarray, float | None]:
    if path is None:
        raise ValueError("Upload an image first.")
    try:
        with Image.open(path) as source:
            # EXIF 41989 is FocalLengthIn35mmFilm, commonly in the Exif IFD.
            exif = source.getexif()
            equivalent = exif.get_ifd(34665).get(41989, exif.get(41989))
            image = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("Could not read the upload. Choose a readable JPEG, PNG or WebP image.") from exc
    if min(image.shape[:2]) < config.MIN_IMAGE_DIMENSION:
        raise ValueError(f"Both image sides must be at least {config.MIN_IMAGE_DIMENSION} pixels.")
    try:
        focal_35mm = float(equivalent)
    except (TypeError, ValueError, OverflowError):
        focal_35mm = None
    return image, focal_35mm


def validate_azimuth(azimuth: float | None) -> str | None:
    if azimuth is None or not config.AZIMUTH_MIN <= azimuth <= config.AZIMUTH_MAX:
        return "Azimuth must be between 0 and 360 degrees."
    return None


def downscale_if_needed(image_np: np.ndarray) -> np.ndarray:
    height, width = image_np.shape[:2]
    longest = max(height, width)
    if longest <= config.MAX_IMAGE_DIMENSION:
        return image_np
    scale = config.MAX_IMAGE_DIMENSION / longest
    size = max(1, round(width * scale)), max(1, round(height * scale))
    return np.asarray(Image.fromarray(image_np).resize(size, Image.Resampling.LANCZOS))


def depth_preview(depth: np.ndarray, sky: np.ndarray) -> tuple[np.ndarray, str]:
    from matplotlib import colormaps

    valid = np.isfinite(depth) & (depth > 0) & ~sky
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if not valid.any():
        return rgb, "No usable non-sky depths in this image."
    low, high = float(depth[valid].min()), float(depth[valid].max())
    span = high - low or 1.0
    rgb[valid] = colormaps["plasma"]((depth[valid] - low) / span, bytes=True)[:, :3]
    legend = f"{low:.2f} m (purple)"
    if low != high:
        legend += f" to {high:.2f} m (yellow)"
    return rgb, f"Depth legend · {legend}. Black marks sky or missing depth."
