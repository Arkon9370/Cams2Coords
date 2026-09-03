"""
gps.py — NED offset -> WGS84 conversion, Google Maps links, and
lightweight GIS export helpers (GeoJSON / CSV).

Uses a spherical-Earth approximation (introduces <0.3% error within 10 km,
per the original project's documented limitations). Good enough for a
single-photo geolocation demo; not surveying-grade.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field
from typing import Optional

from config import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, METRES_PER_DEGREE_LATITUDE
from geometry import NEDOffset


@dataclass(frozen=True)
class GeoPoint:
    """A resolved GPS point plus the metadata needed to explain it."""

    latitude: float
    longitude: float
    depth_m: float
    label: str = "point"


def metres_per_degree_longitude(latitude_deg: float) -> float:
    """1 degree of longitude in metres, at the given latitude."""
    return METRES_PER_DEGREE_LATITUDE * math.cos(math.radians(latitude_deg))


def ned_to_wgs84(
    origin_lat: float, origin_lon: float, offset: NEDOffset
) -> tuple[float, float]:
    """
    Convert a NED offset (metres) relative to (origin_lat, origin_lon) into
    absolute WGS84 decimal degrees.

        dlat = north / 111_111
        dlon = east  / (111_111 * cos(origin_lat))
    """
    m_per_deg_lon = metres_per_degree_longitude(origin_lat)
    if abs(m_per_deg_lon) < 1e-6:
        raise ValueError("Cannot convert longitude offset near the poles.")

    lat = origin_lat + offset.north / METRES_PER_DEGREE_LATITUDE
    lon = origin_lon + offset.east / m_per_deg_lon
    return lat, lon


def validate_lat_lon(lat: float, lon: float) -> Optional[str]:
    """Return a human-readable error string, or None if valid."""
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
    return 2 * r * math.asin(math.sqrt(a))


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
            "properties": {"label": p.label, "depth_m": p.depth_m},
        }
        for p in points
    ]
    fc = {"type": "FeatureCollection", "features": features}
    return json.dumps(fc, indent=2)


def points_to_csv(points: list[GeoPoint]) -> str:
    """Serialize a list of GeoPoint into CSV text."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["label", "latitude", "longitude", "depth_m"])
    for p in points:
        writer.writerow([p.label, f"{p.latitude:.7f}", f"{p.longitude:.7f}", f"{p.depth_m:.3f}"])
    return buf.getvalue()
