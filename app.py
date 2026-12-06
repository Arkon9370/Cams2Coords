"""Gradio interface for Cam2Coords."""

from __future__ import annotations

import argparse
import logging
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from exports import write_export
from gps import google_maps_link, points_to_csv, points_to_geojson
from model import DepthEstimator, Estimator, FakeDepthEstimator, ModelError
from pipeline import choose_intrinsics, intrinsics_status, locate, prepare_photo
from utils import depth_preview

log = logging.getLogger(__name__)
UPLOAD_PROMPT = "Upload a photo and select **Process Image**."


def process_image(path, estimator: Estimator):
    photo = prepare_photo(path, estimator)
    rgb, legend = depth_preview(photo.depth.depth_metres, photo.depth.sky_mask)
    return photo, photo.depth.image, rgb, legend


def on_pixel_select(evt: gr.SelectData):
    x, y = evt.index
    return (int(x), int(y)), f"Selected pixel ({x}, {y})"


def build_demo(estimator: Estimator | None = None, *, mock: bool = False) -> gr.Blocks:
    estimator = estimator or (FakeDepthEstimator(ramp=(0.01, 0.02)) if mock else DepthEstimator())

    with gr.Blocks(title="Cam2Coords", delete_cache=(3600, 3600)) as demo:
        photo = gr.State()
        pixel = gr.State()
        target = gr.State()
        gr.Markdown("# Cam2Coords")
        if mock:
            gr.Markdown("**Mock mode** · Coordinates use synthetic depth.")
        gr.Markdown("Estimate a target’s coordinates from a photo, camera location and bearing.")

        with gr.Row():
            upload = gr.File(label="Camera photo", file_types=["image"], type="filepath")
            with gr.Column():
                lat = gr.Number(label="Camera latitude (°)", value=0)
                lon = gr.Number(label="Camera longitude (°)", value=0)
                azimuth = gr.Number(label="Camera azimuth clockwise from north (°)", value=0)
        with gr.Accordion("Camera attitude and declination", open=False), gr.Row():
            pitch = gr.Number(label="Pitch (°)", value=0, info="Positive tilts the lens up.")
            roll = gr.Number(label="Roll (°)", value=0, info="Positive tilts camera right down.")
            declination = gr.Number(label="Magnetic declination (°)", value=0, info="East positive. Use zero for true bearings.")
        with gr.Accordion("Advanced: override intrinsics", open=False):
            with gr.Row():
                focal = gr.Number(label="Focal length (px)", info="Pixels in the original, upright photo.")
                hfov = gr.Number(label="Horizontal field of view (°)")
                use_exif = gr.Checkbox(label="Use 35 mm equivalent EXIF focal length when available")

        process = gr.Button("Process Image", variant="primary")
        status = gr.Markdown(UPLOAD_PROMPT, elem_id="depth-status")
        with gr.Row():
            click_image = gr.Image(label="Processed photo · click to select", interactive=False, height=400,
                                   elem_id="click-image", format="png", show_fullscreen_button=False, show_download_button=False)
            preview = gr.Image(label="Metric depth", interactive=False, height=400, format="png")
        selected = gr.Markdown("Click the processed photo.", elem_id="selected-pixel")
        calculate = gr.Button("Calculate GPS", variant="primary")
        result = gr.Markdown(elem_id="gps-result")
        with gr.Row():
            geojson = gr.Button("Export GeoJSON")
            csv = gr.Button("Export CSV")
        exported_file = gr.File(label="Download export")

        def show_intrinsics(prepared, focal_px, field_of_view, exif):
            try:
                chosen = choose_intrinsics(prepared, focal_px, field_of_view, exif)
                return intrinsics_status(chosen)
            except ValueError as exc:
                return str(exc)

        def process_upload(path, focal_px, field_of_view, exif):
            try:
                prepared, image, rgb, legend = process_image(path, estimator)
                message = legend + "\n\n" + show_intrinsics(prepared, focal_px, field_of_view, exif)
            except (ValueError, ModelError) as exc:
                prepared = image = rgb = None
                message = str(exc)
            except Exception:
                log.exception("Image processing failed")
                prepared = image = rgb = None
                message = "Depth estimation failed. See the server log for details."
            return prepared, image, rgb, message, None, "Click the processed photo.", None, "", None

        cleared = [photo, click_image, preview, status, pixel, selected, target, result, exported_file]
        process.click(process_upload, [upload, focal, hfov, use_exif], cleared)
        upload.change(
            lambda: (None, None, None, UPLOAD_PROMPT, None, "Click the processed photo.", None, "", None),
            outputs=cleared,
        )
        click_image.select(on_pixel_select, outputs=[pixel, selected])

        def calculate_target(
            prepared, xy, latitude, longitude, az, focal_px, field_of_view, exif, pitch_deg, roll_deg, declination_deg
        ):
            if prepared is None:
                return None, "Process a photo first.", None
            if xy is None:
                return None, "Click the processed photo to select a point.", None
            try:
                chosen = choose_intrinsics(prepared, focal_px, field_of_view, exif)
                point = locate(chosen, xy, latitude, longitude, az, pitch_deg=pitch_deg,
                               roll_deg=roll_deg, declination_deg=declination_deg)
            except ValueError as exc:
                return None, str(exc), None
            maps = google_maps_link(point.latitude, point.longitude)
            return point, (
                f"**{point.latitude:.7f}, {point.longitude:.7f}** · Depth {point.depth_m:.2f} m · "
                f"Horizontal distance {point.distance_m:.2f} m · True bearing {point.azimuth_deg:.1f}° "
                f"(declination {point.declination_deg:+.1f}°)\n\n"
                f"{intrinsics_status(chosen)}\n\n[Open in Google Maps]({maps})"
            ), None

        calculate.click(calculate_target, [photo, pixel, lat, lon, azimuth, focal, hfov, use_exif, pitch, roll, declination],
                        [target, result, exported_file])

        def export(point, serialize, suffix):
            if point is None:
                raise gr.Error("Calculate a target before exporting.")
            return write_export(serialize([point]), suffix)

        geojson.click(lambda point: export(point, points_to_geojson, ".geojson"), target, exported_file)
        csv.click(lambda point: export(point, points_to_csv, ".csv"), target, exported_file)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="Use synthetic depth without downloading a model.")
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link.")
    parser.add_argument("--host", default=os.getenv("CAM2COORDS_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("CAM2COORDS_PORT", "7860")))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    build_demo(mock=args.mock).launch(
        server_name=args.host, server_port=args.port, share=args.share,
        show_api=False,
    )


if __name__ == "__main__":
    main()
