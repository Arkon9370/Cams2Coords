import csv
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gps import haversine_distance_m
from model import FakeDepthEstimator
from pipeline import locate, prepare_photo
from scripts.benchmark import benchmark


@pytest.mark.parametrize(("azimuth", "north", "east"), [
    (0, 50, 12.5),
    (90, -12.5, 50),
    (180, -50, -12.5),
    (270, 12.5, -50),
])
@pytest.mark.parametrize("camera_lat", [0, 79])
def test_plane_recovers_analytic_coordinates(tmp_path, azimuth, north, east, camera_lat):
    path = tmp_path / "scene.png"
    Image.new("RGB", (200, 100)).save(path)
    result = prepare_photo(path, FakeDepthEstimator(50)).depth
    camera_lon = 23
    target = locate(result, (150, 75), camera_lat, camera_lon, azimuth, geodesy="spherical")
    assert target.latitude == pytest.approx(camera_lat + north / 111_111, abs=1e-11)
    assert target.longitude == pytest.approx(
        camera_lon + east / (111_111 * math.cos(math.radians(camera_lat))), abs=1e-11,
    )
    assert target.depth_m == 50
    assert target.range_m == pytest.approx(np.linalg.norm([north, east, 6.25]))

    # Analytic first-order displacements using the meridional and prime
    # vertical radii of curvature of the WGS84 reference ellipsoid.
    phi = math.radians(camera_lat)
    eccentricity_squared = 6.6943799901413165e-3
    curvature = 1 - eccentricity_squared * math.sin(phi) ** 2
    meridional_radius = 6_378_137 * (1 - eccentricity_squared) / curvature ** 1.5
    transverse_radius = 6_378_137 / math.sqrt(curvature)
    expected = (
        camera_lat + math.degrees(north / meridional_radius),
        camera_lon + math.degrees(east / (transverse_radius * math.cos(phi))),
    )
    geodesic = locate(result, (150, 75), camera_lat, camera_lon, azimuth, geodesy="geodesic")
    assert haversine_distance_m(geodesic.latitude, geodesic.longitude, *expected) < 0.003


def test_benchmark_template_and_one_synthetic_case(tmp_path):
    header = Path("examples/benchmark_template.csv").read_text().splitlines()[0]
    output = tmp_path / "results"
    assert benchmark(Path("examples/benchmark_template.csv"), output, FakeDepthEstimator(), mock=True) == 0
    assert "No cases" in output.with_suffix(".md").read_text()

    Image.new("RGB", (100, 100)).save(tmp_path / "image.png")
    cases = tmp_path / "cases.csv"
    cases.write_text(f"{header}\nimage.png,0,0,0,50,50,{30 / 111_111},0,,,30\n")
    assert benchmark(cases, output, FakeDepthEstimator(), mock=True) == 0
    with output.with_suffix(".csv").open(newline="") as source:
        row = next(csv.DictReader(source))
    assert float(row["horizontal_error_m"]) < 0.2
    assert float(row["depth_error_m"]) == 0
    assert "P90" in output.with_suffix(".md").read_text()


def test_benchmark_will_not_overwrite_its_reference_data(tmp_path):
    cases = tmp_path / "cases.csv"
    cases.write_text("reference data")
    with pytest.raises(ValueError, match="different from the input"):
        benchmark(cases, cases, FakeDepthEstimator(), mock=True)
    assert cases.read_text() == "reference data"
