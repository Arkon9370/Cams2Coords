import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from geometry import camera_point_to_ned, CameraPoint, pixel_to_camera_point, pixel_to_ned


def test_center_pixel_is_zero_offset():
    """A pixel exactly at the principal point has zero lateral offset."""
    p = pixel_to_camera_point(pixel_x=100, pixel_y=50, depth_m=20.0, principal_x=100, principal_y=50, focal_length_px=500)
    assert p.x == pytest.approx(0.0)
    assert p.y == pytest.approx(0.0)
    assert p.z == pytest.approx(20.0)


def test_pixel_right_of_center_gives_positive_x():
    p = pixel_to_camera_point(pixel_x=150, pixel_y=50, depth_m=10.0, principal_x=100, principal_y=50, focal_length_px=500)
    assert p.x > 0


def test_pixel_left_of_center_gives_negative_x():
    p = pixel_to_camera_point(pixel_x=50, pixel_y=50, depth_m=10.0, principal_x=100, principal_y=50, focal_length_px=500)
    assert p.x < 0


def test_zero_azimuth_forward_is_north():
    """Facing due North (azimuth=0), straight-ahead depth becomes pure North offset."""
    point = CameraPoint(x=0.0, y=0.0, z=50.0)
    ned = camera_point_to_ned(point, azimuth_rad=0.0)
    assert ned.north == pytest.approx(50.0)
    assert ned.east == pytest.approx(0.0, abs=1e-9)


def test_90_degree_azimuth_forward_is_east():
    """Facing due East (azimuth=90deg), straight-ahead depth becomes pure East offset."""
    point = CameraPoint(x=0.0, y=0.0, z=50.0)
    ned = camera_point_to_ned(point, azimuth_rad=math.radians(90))
    assert ned.north == pytest.approx(0.0, abs=1e-9)
    assert ned.east == pytest.approx(50.0)


def test_180_degree_azimuth_forward_is_south():
    point = CameraPoint(x=0.0, y=0.0, z=50.0)
    ned = camera_point_to_ned(point, azimuth_rad=math.radians(180))
    assert ned.north == pytest.approx(-50.0)
    assert ned.east == pytest.approx(0.0, abs=1e-9)


def test_camera_right_axis_at_zero_azimuth_is_east():
    """Facing North, a point purely to the camera's right should offset East."""
    point = CameraPoint(x=10.0, y=0.0, z=0.0)
    ned = camera_point_to_ned(point, azimuth_rad=0.0)
    assert ned.east == pytest.approx(10.0)
    assert ned.north == pytest.approx(0.0, abs=1e-9)


def test_down_passes_through_unchanged():
    point = CameraPoint(x=0.0, y=3.5, z=10.0)
    ned = camera_point_to_ned(point, azimuth_rad=math.radians(37))
    assert ned.down == pytest.approx(3.5)


def test_pixel_to_ned_end_to_end_matches_components():
    ned = pixel_to_ned(
        pixel_x=100, pixel_y=50, depth_m=20.0,
        principal_x=100, principal_y=50, focal_length_px=500,
        azimuth_rad=0.0,
    )
    # center pixel -> pure forward vector -> pure North at azimuth 0
    assert ned.north == pytest.approx(20.0)
    assert ned.east == pytest.approx(0.0, abs=1e-9)


def test_zero_focal_length_raises():
    with pytest.raises(ValueError):
        pixel_to_camera_point(0, 0, 10.0, 0, 0, focal_length_px=0)
