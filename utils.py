"""Upload normalization, input validation and display-only image helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

import config


@dataclass(frozen=True)
class PhotoPose:
    """Camera position and bearing stored by the phone or camera. Missing values are None."""

    latitude: float | None = None
    longitude: float | None = None
    bearing: float | None = None
    magnetic: bool = False


def read_pose(path: str | Path | None) -> PhotoPose:
    """Read GPS EXIF tags, ignoring absent or malformed values."""
    if path is None:
        return PhotoPose()
    try:
        with Image.open(path) as source:
            gps = source.getexif().get_ifd(34853)
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError, SyntaxError, ValueError):
        return PhotoPose()

    def degrees(value_tag: int, reference_tag: int, negative: str, limit: float) -> float | None:
        try:
            whole, minutes, seconds = (float(part) for part in gps[value_tag])
            reference = str(gps[reference_tag]).strip("\0 ").upper()
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return None
        value = whole + minutes / 60 + seconds / 3600
        if not reference or not 0 <= value <= limit:  # Also rejects NaN.
            return None
        return -value if reference == negative else value

    latitude, longitude = degrees(2, 1, "S", 90), degrees(4, 3, "W", 180)
    if latitude is None or longitude is None or latitude == longitude == 0:
        latitude = longitude = None  # Cameras without a fix can write 0, 0.
    try:
        bearing = float(gps[17])
        bearing = bearing % 360 if math.isfinite(bearing) else None
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        bearing = None
    magnetic = bearing is not None and str(gps.get(16, "")).strip("\0 ").upper() == "M"
    return PhotoPose(latitude, longitude, bearing, magnetic)


def to_rgb(image: Image.Image) -> Image.Image:
    """Convert to 8-bit RGB. Pillow clips 16-bit greyscale instead of scaling it."""
    if image.mode.startswith("I"):
        values = np.clip(np.asarray(image).astype(np.int64), 0, 65535)
        image = Image.fromarray((values // 257).astype(np.uint8))
    elif image.mode == "F":
        raise ValueError("Floating-point images are not supported. Export the photo as an 8-bit JPEG or PNG.")
    return image.convert("RGB")


def load_image(path: str | Path | None) -> tuple[np.ndarray, float | None]:
    if path is None:
        raise ValueError("Upload an image first.")
    try:
        with Image.open(path) as source:
            # EXIF 41989 is FocalLengthIn35mmFilm, commonly in the Exif IFD.
            exif = source.getexif()
            equivalent = exif.get_ifd(34665).get(41989, exif.get(41989))
            image = np.asarray(to_rgb(ImageOps.exif_transpose(source)))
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
    if azimuth is None:
        return "Enter the camera azimuth."
    if not config.AZIMUTH_MIN <= azimuth <= config.AZIMUTH_MAX:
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


def mark_targets(
    image: np.ndarray, targets: tuple[tuple[int, int], ...] = (), selected: tuple[int, int] | None = None
) -> np.ndarray:
    """Draw numbered target pins and a crosshair for the current selection."""
    if not targets and selected is None:
        return image
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    # Scale marks with the photo because the browser shrinks large images to fit.
    radius = max(5, round(max(canvas.size) / 56))
    line = max(2, radius // 4)
    font = ImageFont.load_default(size=radius * 2.6)

    def ring(x: int, y: int, colour: str) -> None:
        for width, fill in ((line * 2 + 1, "white"), (line, colour)):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=fill, width=width)

    for index, (x, y) in enumerate(targets, start=1):
        ring(x, y, "#a92040")
        # Keep the label inside the frame near the right and top edges.
        text_x = x + radius * 1.5 if x < canvas.width - radius * 5 else x - radius * 1.5
        anchor = "lm" if text_x > x else "rm"
        draw.text((text_x, min(max(y, radius), canvas.height - radius)), str(index), fill="#a92040",
                  font=font, anchor=anchor, stroke_width=max(1, line - 1), stroke_fill="white")
    if selected is not None and selected not in targets:
        x, y = selected
        ring(x, y, "#ea580c")
        reach = radius * 2
        for width, fill in ((line * 2 + 1, "white"), (line, "#ea580c")):
            draw.line((x - reach, y, x + reach, y), fill=fill, width=width)
            draw.line((x, y - reach, x, y + reach), fill=fill, width=width)
    return np.asarray(canvas)
