"""Geodetic projection, distance, and GIS serialization."""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from xml.etree import ElementTree as ET

from config import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, METRES_PER_DEGREE_LATITUDE
from geometry import NEDOffset


@dataclass(frozen=True)
class GeoPoint:
    """A resolved GPS point plus the metadata needed to explain it."""

    latitude: float
    longitude: float
    depth_m: float
    label: str = "point"
    camera_lat: float | None = None
    camera_lon: float | None = None
    azimuth_deg: float | None = None
    input_azimuth_deg: float | None = None
    declination_deg: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None
    distance_m: float | None = None
    range_m: float | None = None
    focal_source: str | None = None
    timestamp: str | None = None

    def properties(self) -> dict:
        props = asdict(self)
        del props["latitude"], props["longitude"]
        return {key: value for key, value in props.items() if value is not None}


def metres_per_degree_longitude(latitude_deg: float) -> float:
    """1 degree of longitude in metres, at the given latitude."""
    return METRES_PER_DEGREE_LATITUDE * math.cos(math.radians(latitude_deg))


@lru_cache(maxsize=1)
def wgs84_geod():
    from pyproj import Geod

    return Geod(ellps="WGS84")


def ned_to_wgs84(
    origin_lat: float, origin_lon: float, offset: NEDOffset, *, method: str = "spherical"
) -> tuple[float, float]:
    """Project a horizontal NED offset on the ellipsoid or approximate it locally."""
    if method == "geodesic":
        distance = math.hypot(offset.north, offset.east)
        if not distance:
            return origin_lat, origin_lon
        azimuth = math.degrees(math.atan2(offset.east, offset.north))
        lon, lat, _ = wgs84_geod().fwd(origin_lon, origin_lat, azimuth, distance)
        return lat, lon
    if method != "spherical":
        raise ValueError("Geodesy method must be 'geodesic' or 'spherical'.")
    m_per_deg_lon = metres_per_degree_longitude(origin_lat)
    if abs(m_per_deg_lon) < 1e-6:
        raise ValueError("Use WGS84 geodesic mode near the poles.")
    lat = origin_lat + offset.north / METRES_PER_DEGREE_LATITUDE
    if abs(lat) > 90:
        raise ValueError("Use WGS84 geodesic mode for offsets crossing a pole.")
    lon = origin_lon + offset.east / m_per_deg_lon
    if abs(lon) > 180:
        lon = (lon + 180) % 360 - 180
    return lat, lon


def validate_lat_lon(lat: float | None, lon: float | None) -> str | None:
    """Return a human-readable error string, or None if valid."""
    if lat is None or lon is None:
        return "Enter the camera latitude and longitude."
    if not (LAT_MIN <= lat <= LAT_MAX):
        return f"Latitude must be between {LAT_MIN} and {LAT_MAX} (got {lat})."
    if not (LON_MIN <= lon <= LON_MAX):
        return f"Longitude must be between {LON_MIN} and {LON_MAX} (got {lon})."
    return None


def google_maps_link(lat: float, lon: float) -> str:
    """Build a Google Maps URL for a decimal-degree coordinate."""
    return f"https://www.google.com/maps?q={lat:.7f},{lon:.7f}"


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 points, in metres."""
    r = 6_371_000.0  # mean Earth radius, m
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


# ---------------------------------------------------------------------------
# GIS export
# ---------------------------------------------------------------------------

def points_to_geojson(points: list[GeoPoint]) -> str:
    """Serialize a list of GeoPoint into a GeoJSON FeatureCollection string."""
    features = [
        {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [p.longitude, p.latitude],
            },
            "properties": p.properties(),
        }
        for p in points
    ]
    fc = {"type": "FeatureCollection", "features": features}
    return json.dumps(fc, indent=2, allow_nan=False)


def points_to_csv(points: list[GeoPoint]) -> str:
    """Serialize a list of GeoPoint into CSV text."""
    buf = io.StringIO()
    columns = ["label", "latitude", "longitude", "depth_m"]
    metadata = dict.fromkeys(key for point in points for key in point.properties() if key not in columns)
    writer = csv.DictWriter(buf, fieldnames=[*columns, *metadata])
    writer.writeheader()
    for p in points:
        writer.writerow({
            **p.properties(), "latitude": f"{p.latitude:.7f}", "longitude": f"{p.longitude:.7f}",
            "depth_m": f"{p.depth_m:.3f}",
        })
    return buf.getvalue()


def points_to_kml(points: list[GeoPoint]) -> str:
    """Serialize target markers and metadata to OGC KML 2.2."""
    kml = ET.Element("kml", xmlns="http://www.opengis.net/kml/2.2")
    document = ET.SubElement(kml, "Document")
    for point in points:
        placemark = ET.SubElement(document, "Placemark")
        ET.SubElement(placemark, "name").text = point.label
        extended = ET.SubElement(placemark, "ExtendedData")
        for key, value in point.properties().items():
            entry = ET.SubElement(extended, "Data", name=key)
            ET.SubElement(entry, "value").text = str(value)
        position = ET.SubElement(placemark, "Point")
        ET.SubElement(position, "coordinates").text = f"{point.longitude:.7f},{point.latitude:.7f}"
    return ET.tostring(kml, encoding="unicode", xml_declaration=True)
