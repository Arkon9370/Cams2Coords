"""
app.py — Cam2Coords Gradio application.

Wires together model.py (depth inference), geometry.py (pinhole + NED),
and gps.py (WGS84 conversion, export) behind a click-to-select UI.

Run directly:
    python app.py
or from the Colab notebook (see cam2coords_colab.ipynb).
"""

from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

import gradio as gr
import numpy as np

import config
import utils
from geometry import pixel_to_ned
from gps import (
    GeoPoint,
    google_maps_link,
    haversine_distance_m,
    ned_to_wgs84,
    points_to_csv,
    points_to_geojson,
    validate_lat_lon,
)
from model import DepthEstimator, DepthResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("cam2coords.app")

# Model is loaded once, at import time, and reused for every request.
_estimator: Optional[DepthEstimator] = None


def get_estimator() -> DepthEstimator:
    global _estimator
    if _estimator is None:
        _estimator = DepthEstimator()
    return _estimator


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

def process_image(image_np, lat, lon, azimuth):
    """Run depth estimation. Returns (depth_rgb, status, depth_result, image_np)."""
    err = utils.validate_image(image_np)
    if err:
        return None, f"⚠️ {err}", None, None

    latlon_err = validate_lat_lon(lat, lon)
    if latlon_err:
        return None, f"⚠️ {latlon_err}", None, None

    az_err = utils.validate_azimuth(azimuth)
    if az_err:
        return None, f"⚠️ {az_err}", None, None

    try:
        image_np = utils.downscale_if_needed(image_np)
        estimator = get_estimator()
        depth_result: DepthResult = estimator.infer(image_np)
        depth_rgb = utils.depth_to_rgb(depth_result.depth_metres)

        status = (
            f"✓ Depth map ready — range: {np.nanmin(depth_result.depth_metres):.1f}–"
            f"{np.nanmax(depth_result.depth_metres):.1f} m | "
            f"focal length: {depth_result.focal_length_px:.0f} px\n"
            f"Click on the image below to select a target point."
        )
        return depth_rgb, status, depth_result, image_np
    except Exception as exc:
        log.exception("Depth estimation failed")
        return None, f"❌ Could not process this image: {exc}", None, None


def on_pixel_select(evt: gr.SelectData):
    x, y = evt.index
    return int(x), int(y), f"Selected point: ({x}, {y})"


def calculate_gps(
    lat: float,
    lon: float,
    azimuth: float,
    pixel_x: Optional[int],
    pixel_y: Optional[int],
    depth_result: Optional[DepthResult],
    image_np: Optional[np.ndarray],
):
    if depth_result is None:
        return None, "⚠️ Run **Process Image** first.", None
    if pixel_x is None or pixel_y is None:
        return None, "⚠️ Click the image to select a target point.", None

    try:
        w, h = depth_result.image_width, depth_result.image_height
        cx, cy = w / 2.0, h / 2.0
        az_rad = math.radians(azimuth)

        col, row = utils.clamp_pixel(pixel_x, pixel_y, w, h)
        depth_at_target = float(depth_result.depth_metres[row, col])
        if not math.isfinite(depth_at_target) or depth_at_target <= 0:
            return None, "⚠️ Depth is undefined at that point (try a different pixel — avoid sky/reflective surfaces).", None

        col_c, row_c = utils.clamp_pixel(cx, cy, w, h)
        depth_at_center = float(depth_result.depth_metres[row_c, col_c])

        target_ned = pixel_to_ned(pixel_x, pixel_y, depth_at_target, cx, cy, depth_result.focal_length_px, az_rad)
        center_ned = pixel_to_ned(cx, cy, depth_at_center, cx, cy, depth_result.focal_length_px, az_rad)

        target_lat, target_lon = ned_to_wgs84(lat, lon, target_ned)
        center_lat, center_lon = ned_to_wgs84(lat, lon, center_ned)

        distance_m = haversine_distance_m(lat, lon, target_lat, target_lon)
        bearing_deg = azimuth % 360

        annotated = utils.overlay_pixel(image_np, pixel_x, pixel_y)

        results_md = f"""\
### Results

| | Latitude | Longitude | Depth (m) |
|---|---|---|---|
| **Camera position** | `{lat:.7f}` | `{lon:.7f}` | — |
| **Image centre** | `{center_lat:.7f}` | `{center_lon:.7f}` | `{depth_at_center:.2f}` |
| **Target point ({pixel_x}, {pixel_y})** | `{target_lat:.7f}` | `{target_lon:.7f}` | `{depth_at_target:.2f}` |

**Distance from camera:** ~{distance_m:.1f} m &nbsp;&nbsp; **Bearing used:** {bearing_deg:.1f}°

[📍 Open target point in Google Maps]({google_maps_link(target_lat, target_lon)})
[📍 Open image centre in Google Maps]({google_maps_link(center_lat, center_lon)})

> Estimated accuracy depends on depth-model uncertainty (typically ±10–30%), azimuth accuracy,
> and camera level/tilt. This is not centimeter-accurate GPS — see README limitations.
"""
        geo_point = GeoPoint(latitude=target_lat, longitude=target_lon, depth_m=depth_at_target, label="target")
        return annotated, results_md, geo_point

    except Exception as exc:
        log.exception("GPS calculation failed")
        return None, f"❌ Could not calculate GPS: {exc}", None


def export_geojson(geo_point: Optional[GeoPoint]):
    if geo_point is None:
        return None
    text = points_to_geojson([geo_point])
    path = "/tmp/cam2coords_point.geojson"
    with open(path, "w") as f:
        f.write(text)
    return path


def export_csv(geo_point: Optional[GeoPoint]):
    if geo_point is None:
        return None
    text = points_to_csv([geo_point])
    path = "/tmp/cam2coords_point.csv"
    with open(path, "w") as f:
        f.write(text)
    return path


# ---------------------------------------------------------------------------
# UI layout
# ---------------------------------------------------------------------------

CSS = """
.title { font-size: 2rem; font-weight: 700; }
.subtitle { color: #666; margin-top: -0.5rem; }
.status-box { font-family: monospace; background: #f5f5f5; border-radius: 6px; padding: 8px; }
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Cam2Coords", css=CSS, theme=gr.themes.Soft()) as demo:
        depth_state = gr.State(None)
        image_np_state = gr.State(None)
        pixel_x_state = gr.State(None)
        pixel_y_state = gr.State(None)
        geo_point_state = gr.State(None)

        gr.Markdown("# 🛰️ Cam2Coords", elem_classes="title")
        gr.Markdown(
            "AI-powered GPS coordinate estimation from a single image — powered by Depth Anything V3.",
            elem_classes="subtitle",
        )
        gr.Markdown(
            "⚠️ Estimated GPS accuracy depends on depth-model uncertainty, camera level, and azimuth "
            "accuracy. This is a research/demo tool, not survey-grade positioning."
        )

        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("### Step 1 — Upload & Configure")
                image_input = gr.Image(label="Camera Image", type="numpy", image_mode="RGB", height=350)
                with gr.Row():
                    lat_input = gr.Number(label="Latitude (°)", value=config.DEFAULT_LATITUDE, precision=7)
                    lon_input = gr.Number(label="Longitude (°)", value=config.DEFAULT_LONGITUDE, precision=7)
                azimuth_input = gr.Slider(
                    minimum=config.AZIMUTH_MIN, maximum=config.AZIMUTH_MAX, step=0.5,
                    value=config.DEFAULT_AZIMUTH, label="Camera Azimuth (°)",
                    info="True bearing from North, clockwise (0°=N, 90°=E)",
                )
                process_btn = gr.Button("⚙️ Process Image", variant="primary")
                reset_btn = gr.Button("↺ Reset")
                status_box = gr.Markdown("Upload an image and press **Process Image**.", elem_classes="status-box")

            with gr.Column(scale=2):
                gr.Markdown("### Step 2 — Depth Map")
                depth_display = gr.Image(label="Predicted Depth Map", type="numpy", height=350, interactive=False)

        gr.Markdown("### Step 3 — Click to Select a Target Point")
        with gr.Row():
            with gr.Column(scale=3):
                click_image = gr.Image(label="Click to Select Point", type="numpy", interactive=False, height=450)
            with gr.Column(scale=1):
                pixel_x_box = gr.Number(label="Selected X (col)", interactive=False)
                pixel_y_box = gr.Number(label="Selected Y (row)", interactive=False)
                pixel_status = gr.Markdown("*No point selected yet.*")
                calculate_btn = gr.Button("📍 Calculate GPS", variant="primary")

        gr.Markdown("### Step 4 — Results")
        with gr.Row():
            annotated_display = gr.Image(label="Annotated Image", type="numpy", interactive=False, height=400)
            results_md = gr.Markdown("*Results will appear here.*")

        with gr.Row():
            geojson_btn = gr.Button("⬇️ Export GeoJSON")
            csv_btn = gr.Button("⬇️ Export CSV")
        geojson_file = gr.File(label="GeoJSON", visible=True)
        csv_file = gr.File(label="CSV", visible=True)

        process_btn.click(
            fn=process_image,
            inputs=[image_input, lat_input, lon_input, azimuth_input],
            outputs=[depth_display, status_box, depth_state, image_np_state],
        ).then(fn=lambda img: img, inputs=[image_input], outputs=[click_image])

        click_image.select(fn=on_pixel_select, outputs=[pixel_x_state, pixel_y_state, pixel_status]).then(
            fn=lambda x, y: (x, y), inputs=[pixel_x_state, pixel_y_state], outputs=[pixel_x_box, pixel_y_box]
        )

        calculate_btn.click(
            fn=calculate_gps,
            inputs=[lat_input, lon_input, azimuth_input, pixel_x_state, pixel_y_state, depth_state, image_np_state],
            outputs=[annotated_display, results_md, geo_point_state],
        )

        geojson_btn.click(fn=export_geojson, inputs=[geo_point_state], outputs=[geojson_file])
        csv_btn.click(fn=export_csv, inputs=[geo_point_state], outputs=[csv_file])

        reset_btn.click(
            fn=lambda: (None, None, None, None, None, None, None, "Upload an image and press **Process Image**.", "*No point selected yet.*", "*Results will appear here.*"),
            outputs=[image_input, depth_display, click_image, annotated_display, depth_state, image_np_state, geo_point_state, status_box, pixel_status, results_md],
        )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(share=True, debug=False)
