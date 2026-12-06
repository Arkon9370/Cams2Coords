"""Shared photo preparation and geolocation for Gradio and evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path


from geometry import pixel_to_ned
from gps import GeoPoint, ned_to_wgs84, validate_lat_lon
from model import DepthResult, Estimator, Intrinsics
from utils import downscale_if_needed, load_image, validate_azimuth


@dataclass(frozen=True)
class PreparedPhoto:
    depth: DepthResult
    source_size: tuple[int, int]
    exif_focal_35mm: float | None


def prepare_photo(path: str | Path | None, estimator: Estimator) -> PreparedPhoto:
    image, equivalent = load_image(path)
    height, width = image.shape[:2]
    return PreparedPhoto(estimator.infer(downscale_if_needed(image)), (width, height), equivalent)


def choose_intrinsics(
    photo: PreparedPhoto,
    focal_px: float | None = None,
    hfov_deg: float | None = None,
    use_exif: bool = False,
) -> DepthResult:
    result = photo.depth
    width, height = photo.source_size
    source = result.intrinsics_source
    equivalent = photo.exif_focal_35mm
    if focal_px is not None:
        source = "Manual focal length"
    elif hfov_deg is not None:
        if not 0 < hfov_deg < 180:
            raise ValueError("Horizontal field of view must be between 0 and 180 degrees (exclusive).")
        focal_px = width / (2 * math.tan(math.radians(hfov_deg) / 2))
        source = "Manual horizontal FOV"
    elif use_exif and equivalent is not None and math.isfinite(equivalent) and equivalent > 0:
        focal_px = equivalent * math.hypot(width, height) / math.hypot(36, 24)
        source = "EXIF 35 mm equivalent"

    if focal_px is not None:
        if not math.isfinite(focal_px) or focal_px <= 0:
            raise ValueError("Focal length must be a finite positive number of pixels.")
        k = Intrinsics(focal_px, focal_px, width / 2, height / 2).scaled(photo.source_size, result.size)
        result = replace(result, intrinsics=k, intrinsics_source=source)
    k = result.intrinsics
    if not all(math.isfinite(value) for value in (k.fx, k.fy, k.cx, k.cy)) or min(k.fx, k.fy) <= 0:
        raise ValueError("Predicted intrinsics are invalid. Enter a focal length or horizontal field of view.")
    return result


def intrinsics_status(result: DepthResult) -> str:
    k = result.intrinsics
    hfov = math.degrees(math.atan2(result.size[0] - k.cx, k.fx) + math.atan2(k.cx, k.fx))
    status = f"Focal length {k.fx:.1f} × {k.fy:.1f} px ({result.intrinsics_source}). Horizontal FOV {hfov:.1f}°."
    if not 20 <= hfov <= 140:
        status += " The field of view is outside the expected 20–140° range. Check the intrinsics."
    return status


def locate(
    result: DepthResult,
    pixel: tuple[int, int],
    lat: float | None,
    lon: float | None,
    azimuth: float | None,
    label: str = "Target 1",
) -> GeoPoint:
    error = validate_lat_lon(lat, lon) or validate_azimuth(azimuth)
    if error:
        raise ValueError(error)
    x, y = pixel
    width, height = result.size
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Click a pixel inside the processed image.")
    if result.sky_mask[y, x]:
        raise ValueError("That pixel is classified as sky. Choose a visible object or ground point.")
    depth = float(result.depth_metres[y, x])
    if not math.isfinite(depth) or depth <= 0:
        raise ValueError("Depth is undefined at that pixel. Try a nearby surface.")
    k = result.intrinsics
    offset = pixel_to_ned(x, y, depth, k.cx, k.cy, k.fx, math.radians(azimuth), focal_y_px=k.fy)
    target_lat, target_lon = ned_to_wgs84(lat, lon, offset)
    return GeoPoint(
        target_lat, target_lon, depth, label,
        camera_lat=lat, camera_lon=lon, azimuth_deg=azimuth % 360,
        distance_m=math.hypot(offset.north, offset.east),
        range_m=math.hypot(offset.north, offset.east, offset.down),
        focal_source=result.intrinsics_source,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
