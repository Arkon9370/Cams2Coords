"""Shared photo preparation and geolocation for Gradio and evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import config
from geometry import pixel_to_ned
from gps import GeoPoint, ned_to_wgs84, validate_lat_lon
from model import DepthResult, Estimator, Intrinsics, focal_from_35mm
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
        half_angle = math.radians(hfov_deg) / 2
        if half_angle == 0:
            raise ValueError("Horizontal field of view is too small to calculate the focal length.")
        focal_px = width / (2 * math.tan(half_angle))
        source = "Manual horizontal FOV"
    elif use_exif and equivalent is not None and math.isfinite(equivalent) and equivalent > 0:
        focal_px = focal_from_35mm(equivalent, (width, height))
        source = "EXIF 35 mm equivalent"

    if focal_px is not None:
        if not math.isfinite(focal_px) or focal_px <= 0:
            raise ValueError("Focal length must be a finite positive number of pixels.")
        k = Intrinsics(focal_px, focal_px, width / 2, height / 2).scaled(photo.source_size, result.size)
        depth = result.depth_metres
        if result.depth_scales_with_focal:
            previous = result.intrinsics
            depth = depth * np.float32((k.fx + k.fy) / (previous.fx + previous.fy))
        result = replace(result, depth_metres=depth, intrinsics=k, intrinsics_source=source)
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
    if result.intrinsics_source.startswith("Assumed"):
        status += (
            "\n\n⚠️ **No focal length found in this photo.** Distances scale directly with it. Enter the focal "
            "length or field of view under **Lens settings** for a usable result."
        )
    return status


def locate(
    result: DepthResult,
    pixel: tuple[int, int],
    lat: float | None,
    lon: float | None,
    azimuth: float | None,
    label: str = "Target 1",
    *,
    pitch_deg: float | None = None,
    roll_deg: float | None = None,
    declination_deg: float | None = None,
    geodesy: str | None = None,
) -> GeoPoint:
    error = validate_lat_lon(lat, lon) or validate_azimuth(azimuth)
    if error:
        raise ValueError(error)
    pitch_deg = 0.0 if pitch_deg is None else pitch_deg
    roll_deg = 0.0 if roll_deg is None else roll_deg
    declination_deg = 0.0 if declination_deg is None else declination_deg
    if not -90 <= pitch_deg <= 90:
        raise ValueError("Pitch must be between −90° and 90°.")
    if not -180 <= roll_deg <= 180:
        raise ValueError("Roll must be between −180° and 180°.")
    if not -180 <= declination_deg <= 180:
        raise ValueError("Declination must be between −180° and 180°.")
    true_azimuth = (azimuth + declination_deg) % 360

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
    offset = pixel_to_ned(
        x, y, depth, k.cx, k.cy, k.fx, math.radians(true_azimuth), focal_y_px=k.fy,
        pitch_rad=math.radians(pitch_deg), roll_rad=math.radians(roll_deg),
    )
    target_lat, target_lon = ned_to_wgs84(lat, lon, offset, method=geodesy or config.GEODESY_METHOD)
    return GeoPoint(
        target_lat, target_lon, depth, label,
        camera_lat=lat, camera_lon=lon, azimuth_deg=true_azimuth, input_azimuth_deg=azimuth,
        declination_deg=declination_deg, pitch_deg=pitch_deg, roll_deg=roll_deg,
        distance_m=math.hypot(offset.north, offset.east),
        range_m=math.hypot(offset.north, offset.east, offset.down),
        focal_source=result.intrinsics_source,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
