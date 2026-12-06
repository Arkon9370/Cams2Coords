"""Pinhole unprojection from camera right/down/forward to North-East-Down."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CameraPoint:
    """A 3-D point expressed in the camera's own coordinate frame (metres)."""

    x: float  # right
    y: float  # down
    z: float  # forward (== metric depth along the optical axis)


@dataclass(frozen=True)
class NEDOffset:
    """A 3-D offset expressed in the world NED frame (metres)."""

    north: float
    east: float
    down: float


def pixel_to_camera_point(
    pixel_x: float,
    pixel_y: float,
    depth_m: float,
    principal_x: float,
    principal_y: float,
    focal_length_px: float,
    *,
    focal_y_px: float | None = None,
) -> CameraPoint:
    """
    Unproject a pixel + its metric depth into a 3-D point in the camera frame
    using the pinhole camera model.

        Z_c = depth_m
        X_c = (x - cx) * Z_c / f
        Y_c = (y - cy) * Z_c / f

    Vertical focal length defaults to the horizontal focal length.
    """
    if focal_length_px <= 0:
        raise ValueError(f"focal_length_px must be positive, got {focal_length_px}")

    fy = focal_length_px if focal_y_px is None else focal_y_px
    if fy <= 0:
        raise ValueError("Vertical focal length must be positive.")

    x_c = (pixel_x - principal_x) * depth_m / focal_length_px
    y_c = (pixel_y - principal_y) * depth_m / fy
    return CameraPoint(x=x_c, y=y_c, z=depth_m)


def camera_point_to_ned(
    point: CameraPoint,
    azimuth_rad: float,
    *,
    pitch_rad: float = 0.0,
    roll_rad: float = 0.0,
) -> NEDOffset:
    """
    Rotate a camera-frame point into the world NED frame given the camera's
    azimuth (true bearing, radians, clockwise from North).

    Apply Rz(yaw) Ry(pitch) Rx(roll) to (forward, right, down).
    Positive pitch raises the optical axis. Positive roll lowers camera right.

    Level camera axes expressed in NED:
        forward (Z_cam) -> ( cos(az),  sin(az), 0)
        right   (X_cam) -> (-sin(az),  cos(az), 0)
        down    (Y_cam) -> ( 0,        0,       1)
    """
    if pitch_rad or roll_rad:
        cos_r, sin_r = math.cos(roll_rad), math.sin(roll_rad)
        right = point.x * cos_r - point.y * sin_r
        down = point.x * sin_r + point.y * cos_r
        cos_p, sin_p = math.cos(pitch_rad), math.sin(pitch_rad)
        point = CameraPoint(
            x=right,
            y=down * cos_p - point.z * sin_p,
            z=point.z * cos_p + down * sin_p,
        )
    cos_a, sin_a = math.cos(azimuth_rad), math.sin(azimuth_rad)

    north = point.z * cos_a - point.x * sin_a
    east = point.z * sin_a + point.x * cos_a
    down = point.y

    return NEDOffset(north=north, east=east, down=down)


def pixel_to_ned(
    pixel_x: float,
    pixel_y: float,
    depth_m: float,
    principal_x: float,
    principal_y: float,
    focal_length_px: float,
    azimuth_rad: float,
    *,
    focal_y_px: float | None = None,
    pitch_rad: float = 0.0,
    roll_rad: float = 0.0,
) -> NEDOffset:
    """Convenience wrapper: pixel + depth -> NED offset in one call."""
    cam_point = pixel_to_camera_point(
        pixel_x, pixel_y, depth_m, principal_x, principal_y, focal_length_px, focal_y_px=focal_y_px
    )
    return camera_point_to_ned(cam_point, azimuth_rad, pitch_rad=pitch_rad, roll_rad=roll_rad)
