"""Render an offline, north-up Leaflet map of local metre offsets."""

import math
from functools import lru_cache
from html import escape
from json import dumps

from gps import GeoPoint, wgs84_geod
from resources import resource_path

LEAFLET = resource_path("assets", "leaflet")


@lru_cache(maxsize=1)
def _leaflet_assets() -> tuple[str, str]:
    return tuple((LEAFLET / f"leaflet.{ext}").read_text(encoding="utf-8") for ext in ("css", "js"))


def render_map(points: tuple[GeoPoint, ...]) -> str:
    if not points:
        return ""
    origin = points[0]
    markers = []
    for point in points:
        bearing, _, distance = wgs84_geod().inv(
            origin.camera_lon, origin.camera_lat, point.longitude, point.latitude,
        )
        angle = math.radians(bearing)
        markers.append({
            "label": point.label,
            "local": [distance * math.cos(angle), distance * math.sin(angle)],
            "coordinates": f"{point.latitude:.7f}, {point.longitude:.7f}",
        })

    heading = math.radians(origin.azimuth_deg)
    length = max(5, max(point.distance_m for point in points) * 0.7)
    scene = {
        "targets": markers,
        "camera": f"{origin.camera_lat:.7f}, {origin.camera_lon:.7f}",
        "view": [length * math.cos(heading), length * math.sin(heading)],
        "bearing": origin.azimuth_deg,
    }
    data = dumps(scene, allow_nan=False).replace("<", "\\u003c")
    css, script = _leaflet_assets()
    document = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Local target map</title><style>'
        + css + """
        html, body, #map {height:100%; margin:0}
        #map {background:#e9eef3}
        .map-key {background:white; color:#172134; padding:6px 10px; border-radius:5px}
        </style><div id="map" aria-label="North-up map of camera and targets"></div><script>
        """ + script + "\n</script><script>const scene = " + data + """

        const map = L.map("map", {crs: L.CRS.Simple, minZoom: -24, maxZoom: 7, attributionControl: false});
        const camera = L.circleMarker([0, 0], {radius: 7, color: "#163c83", fillOpacity: 1}).addTo(map);
        camera.bindTooltip("Camera · " + scene.camera);
        const direction = L.polyline([[0, 0], scene.view], {color: "#163c83", dashArray: "5 5"}).addTo(map);
        direction.bindTooltip("View direction " + scene.bearing.toFixed(1) + "°");
        const end = L.circleMarker(scene.view, {radius: 4, color: "#163c83", fillOpacity: 1}).addTo(map);
        end.bindTooltip("At " + scene.bearing.toFixed(1) + "° true");
        for (const target of scene.targets) {
            const label = document.createElement("span");
            label.textContent = target.label + " · " + target.coordinates;
            L.circleMarker(target.local, {radius: 6, color: "#a92040", fillOpacity: 1})
                .addTo(map).bindTooltip(label, {permanent: true, direction: "right"});
        }
        const legend = L.control({position: "bottomleft"});
        legend.onAdd = () => {
            const element = L.DomUtil.create("div", "map-key");
            element.textContent = "North ↑ · Camera and heading (blue) · Targets (red)";
            return element;
        };
        legend.addTo(map);
        map.fitBounds([[0, 0], scene.view, ...scene.targets.map(target => target.local)], {padding: [48, 48]});
        </script></html>"""
    )
    return (
        '<iframe title="Camera and targets map" sandbox="allow-scripts" '
        'style="width:100%;height:340px;border:0;border-radius:8px" srcdoc="'
        + escape(document, quote=True) + '"></iframe>'
    )
