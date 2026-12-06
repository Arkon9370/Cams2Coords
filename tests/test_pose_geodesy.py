import math

import numpy as np
import pytest

from geometry import CameraPoint, NEDOffset, camera_point_to_ned
from gps import haversine_distance_m, ned_to_wgs84
from model import FakeDepthEstimator
from pipeline import locate


def test_zero_tilt_is_exact():
    point = CameraPoint(42.7, -2.5, 32.1)
    azimuth = 0.23
    expected = NEDOffset(
        point.z * math.cos(azimuth) - point.x * math.sin(azimuth),
        point.z * math.sin(azimuth) + point.x * math.cos(azimuth),
        point.y,
    )
    assert camera_point_to_ned(point, azimuth, pitch_rad=0, roll_rad=0) == expected


def test_upward_pitch_shortens_forward_ground_distance():
    result = camera_point_to_ned(CameraPoint(0, 0, 20), math.pi / 2, pitch_rad=math.pi / 3)
    assert (result.north, result.east, result.down) == pytest.approx((0, 10, -10 * math.sqrt(3)), abs=1e-10)


def test_positive_roll_moves_camera_right_toward_down():
    result = camera_point_to_ned(CameraPoint(10, 0, 0), 0, roll_rad=math.pi / 2)
    assert (result.north, result.east, result.down) == pytest.approx((0, 0, 10), abs=1e-10)


def test_true_bearing_wraps_with_declination():
    result = FakeDepthEstimator().infer(np.zeros((60, 80, 3), np.uint8))
    point = locate(result, (40, 30), 0, 0, 355, declination_deg=5)
    assert point.azimuth_deg == 0
    assert point.declination_deg == 5
    assert point.latitude > 0
    assert point.longitude == 0


@pytest.mark.parametrize("latitude", [-80, -40, 0, 40, 80])
@pytest.mark.parametrize("bearing", range(0, 360, 45))
def test_fast_path_agrees_with_geodesic_within_six_metres_under_one_km(latitude, bearing):
    rads = math.radians(bearing)
    offset = NEDOffset(999 * math.cos(rads), 999 * math.sin(rads), 0)
    approximate = ned_to_wgs84(latitude, 179.999, offset, method="spherical")
    accurate = ned_to_wgs84(latitude, 179.999, offset, method="geodesic")
    assert haversine_distance_m(*approximate, *accurate) < 6


def test_wgs84_known_equatorial_degree_and_polar_crossing():
    result = ned_to_wgs84(0, 0, NEDOffset(0, 111_319.490793, 0), method="geodesic")
    assert result == pytest.approx((0, 1), abs=1e-10)
    assert ned_to_wgs84(89.999, 0, NEDOffset(500, 0, 0), method="geodesic")[1] == 180
