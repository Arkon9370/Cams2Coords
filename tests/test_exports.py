import csv
import io
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from exports import write_export
from gps import GeoPoint, points_to_csv, points_to_geojson, points_to_kml
from map_preview import render_map
from model import FakeDepthEstimator
from pipeline import locate


def test_multi_point_export_has_metadata_and_correct_axis_order(tmp_path):
    depth = FakeDepthEstimator().infer(np.zeros((80, 120, 3), dtype=np.uint8))
    first = locate(depth, (60, 40), 28.6, 77.2, 11, label="A & B")
    second = locate(depth, (90, 30), 28.6, 77.2, 11, label="Second")
    points = [first, second]
    fc = json.loads(points_to_geojson(points))
    assert len(fc["features"]) == 2
    assert fc["features"][0]["geometry"]["coordinates"] == [first.longitude, first.latitude]
    properties = fc["features"][0]["properties"]
    assert properties["camera_lat"] == 28.6
    assert properties["azimuth_deg"] == 11
    assert properties["distance_m"] == 30
    assert properties["focal_source"] == "Synthetic camera"
    assert properties["timestamp"].endswith("+00:00")

    rows = list(csv.DictReader(io.StringIO(points_to_csv(points))))
    assert len(rows) == 2 and rows[0]["label"] == "A & B"
    assert float(rows[0]["azimuth_deg"]) == 11

    kml = points_to_kml(points)
    root = ET.fromstring(kml)
    ns = {"k": "http://www.opengis.net/kml/2.2"}
    markers = root.findall(".//k:Placemark", ns)
    assert len(markers) == 2
    assert markers[0].findtext("k:name", namespaces=ns) == "A & B"
    assert markers[0].findtext(".//k:coordinates", namespaces=ns) == f"{first.longitude:.7f},{first.latitude:.7f}"
    path = Path(write_export(kml, ".kml", tmp_path))
    assert path != Path(write_export(kml, ".kml", tmp_path))
    assert path.read_text() == kml

    frame = render_map(tuple(points))
    assert "Camera and targets map" in frame and "North ↑" in frame
    assert "\\u003c" in render_map((locate(depth, (60, 40), 0, 0, 0, label="<tag>"),))


def test_empty_kml_is_valid():
    root = ET.fromstring(points_to_kml([]))
    assert root.tag == "{http://www.opengis.net/kml/2.2}kml"
    assert render_map(()) == ""
    assert "coordinates" in points_to_kml([GeoPoint(1, 2, 3)])
