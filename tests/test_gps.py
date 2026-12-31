import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from geometry import NEDOffset
from gps import (
    GeoPoint,
    haversine_distance_m,
    metres_per_degree_longitude,
    ned_to_wgs84,
    points_to_csv,
    points_to_geojson,
    validate_lat_lon,
)


def test_metres_per_degree_longitude_at_equator():
    assert metres_per_degree_longitude(0.0) == pytest.approx(111_111.0, rel=1e-6)


def test_metres_per_degree_longitude_shrinks_toward_poles():
    assert metres_per_degree_longitude(60.0) < metres_per_degree_longitude(0.0)


def test_zero_offset_returns_origin():
    lat, lon = ned_to_wgs84(28.6139, 77.2090, NEDOffset(north=0, east=0, down=0))
    assert lat == pytest.approx(28.6139)
    assert lon == pytest.approx(77.2090)


def test_north_offset_increases_latitude():
    lat, lon = ned_to_wgs84(0.0, 0.0, NEDOffset(north=111_111.0, east=0, down=0))
    assert lat == pytest.approx(1.0, abs=1e-4)
    assert lon == pytest.approx(0.0, abs=1e-9)


def test_east_offset_increases_longitude_at_equator():
    lat, lon = ned_to_wgs84(0.0, 0.0, NEDOffset(north=0, east=111_111.0, down=0))
    assert lon == pytest.approx(1.0, abs=1e-4)


def test_negative_north_decreases_latitude():
    lat, _ = ned_to_wgs84(10.0, 10.0, NEDOffset(north=-111_111.0, east=0, down=0))
    assert lat == pytest.approx(9.0, abs=1e-4)


def test_validate_lat_lon_accepts_valid():
    assert validate_lat_lon(28.6, 77.2) is None


def test_validate_lat_lon_rejects_out_of_range_lat():
    assert validate_lat_lon(120.0, 0.0) is not None


def test_validate_lat_lon_rejects_out_of_range_lon():
    assert validate_lat_lon(0.0, 250.0) is not None


def test_haversine_zero_distance():
    assert haversine_distance_m(10, 10, 10, 10) == pytest.approx(0.0, abs=1e-6)


def test_haversine_one_degree_latitude_roughly_111km():
    d = haversine_distance_m(0.0, 0.0, 1.0, 0.0)
    assert d == pytest.approx(111_195, rel=0.01)


def test_geojson_export_shape():
    points = [GeoPoint(latitude=28.6, longitude=77.2, depth_m=12.3, label="target")]
    text = points_to_geojson(points)
    assert '"type": "FeatureCollection"' in text
    assert '"coordinates": [\n          77.2,\n          28.6\n        ]' in text or "77.2" in text


def test_csv_export_has_header_and_row():
    points = [GeoPoint(latitude=28.6, longitude=77.2, depth_m=12.3, label="target")]
    text = points_to_csv(points)
    lines = text.strip().splitlines()
    assert lines[0] == "label,latitude,longitude,depth_m"
    assert lines[1].startswith("target,28.6")


def test_blank_location_asks_for_it():
    assert "Enter" in validate_lat_lon(None, 10)
    assert "None" not in validate_lat_lon(10, None)
