"""Gradio interface for Cam2Coords."""

from __future__ import annotations

import argparse
import logging
import math
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

import config
from exports import write_export
from gps import google_maps_link, points_to_csv, points_to_geojson, points_to_kml
from map_preview import render_map
from model import DepthEstimator, Estimator, FakeDepthEstimator, ModelError
from pipeline import choose_intrinsics, intrinsics_status, locate, prepare_photo
from utils import depth_preview, mark_targets, read_pose

log = logging.getLogger(__name__)
UPLOAD_PROMPT = "Upload a photo and select **Process Image**."
CLICK_PROMPT = "Click the processed photo."
# Values for target_pixels, targets, used_settings, stale, result, table, map_preview and exported_file.
NO_TARGETS = ((), (), None, gr.update(visible=False), "", [], "", None)


def process_image(path, estimator: Estimator):
    photo = prepare_photo(path, estimator)
    rgb, legend = depth_preview(photo.depth.depth_metres, photo.depth.sky_mask)
    return photo, photo.depth.image, rgb, legend


def on_pixel_select(prepared, saved_pixels, evt: gr.SelectData):
    if prepared is None:
        return None, None, CLICK_PROMPT
    x, y = map(int, evt.index)
    return mark_targets(prepared.depth.image, saved_pixels, (x, y)), (x, y), f"Selected pixel ({x}, {y})"


def reject(message: str, title: str = "Check your input"):
    """Show a message and leave every output as it was. gr.Error would cover them all."""
    gr.Warning(message, title=title)
    return gr.skip()


def autofill_pose(path, current, filled):
    """Copy the photo's GPS tags into the camera fields.

    Values typed by the user stay when the new photo has no tags. Values copied from an
    earlier photo are cleared, because they describe a different camera position.
    """
    pose = read_pose(path)
    found = (pose.latitude, pose.longitude, pose.bearing)
    values = tuple(
        new if new is not None else None if old is not None and value == old else value
        for new, value, old in zip(found, current, filled)
    )
    names = [name for name, value in (("location", pose.latitude), ("bearing", pose.bearing)) if value is not None]
    message = f"Filled in the camera {' and '.join(names)} from this photo." if names else ""
    if pose.magnetic:
        message += " The bearing is magnetic. Add your local declination under **Camera tilt and declination**."
    return values, found, message


def optional_number(value: float | None) -> float | None:
    return None if value is None or math.isnan(value) else value


def parse_override(text: str | None, label: str) -> float | None:
    if not text or not text.strip():
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"Enter {label} as a number.") from exc


def resolve_intrinsics(prepared, focal_text, hfov_text, use_exif):
    focal = parse_override(focal_text, "focal length")
    hfov = parse_override(hfov_text, "horizontal field of view") if focal is None else None
    return choose_intrinsics(prepared, focal, hfov, use_exif)


def build_demo(estimator: Estimator | None = None, *, mock: bool = False) -> gr.Blocks:
    estimator = estimator or (FakeDepthEstimator(ramp=(0.01, 0.02)) if mock else DepthEstimator())

    with gr.Blocks(title="Cam2Coords", delete_cache=(3600, 3600)) as demo:
        photo = gr.State()
        pixel = gr.State()
        target_pixels = gr.State(())
        used_settings = gr.State()
        filled_pose = gr.State((None, None, None))
        targets = gr.State(())
        gr.Markdown("# Cam2Coords")
        if mock:
            gr.Markdown("**Mock mode** · Coordinates use synthetic depth.")
        gr.Markdown("Estimate target coordinates from a photo, camera location and bearing.")

        with gr.Row():
            upload = gr.File(label="Camera photo", file_types=["image"], type="filepath")
            with gr.Column():
                default = 0 if mock else None
                lat = gr.Number(label="Camera latitude (°)", value=default, placeholder="−90 to 90")
                lon = gr.Number(label="Camera longitude (°)", value=default, placeholder="−180 to 180")
                azimuth = gr.Number(
                    label="Camera azimuth clockwise from north (°)", value=default, placeholder="0 to 360"
                )
        with gr.Accordion("Camera tilt and declination", open=False), gr.Row():
            pitch = gr.Number(label="Pitch (°)", value=0, info="Positive tilts the lens up.")
            roll = gr.Number(label="Roll (°)", value=0, info="Positive tilts camera right down.")
            declination = gr.Number(label="Magnetic declination (°)", value=0, info="East positive. Use zero for true bearings.")
        with gr.Accordion("Lens settings", open=False), gr.Row():
            focal = gr.Textbox(label="Focal length (px)", info="Pixels in the original, upright photo.")
            hfov = gr.Textbox(label="Horizontal field of view (°)")
            use_exif = gr.Checkbox(
                label="Use the photo's focal length", value=True, info="Turn this off for cropped or edited photos.",
            )

        pose_note = gr.Markdown(elem_id="pose-note")
        process = gr.Button("Process Image", variant="primary")
        status = gr.Markdown(UPLOAD_PROMPT, elem_id="depth-status")
        with gr.Row():
            click_image = gr.Image(
                label="Processed photo · click to select", interactive=False, height=400,
                elem_id="click-image", format="png", show_fullscreen_button=False, show_download_button=False,
            )
            preview = gr.Image(label="Metric depth", interactive=False, height=400, format="png")
        selected = gr.Markdown(CLICK_PROMPT, elem_id="selected-pixel")
        with gr.Row():
            calculate = gr.Button("Calculate GPS & Add Target", variant="primary")
            clear_targets = gr.Button("Clear targets")
        with gr.Row(visible=False) as stale:
            gr.Markdown(
                "⚠️ **Camera or lens settings changed.** The targets below still use the earlier values.",
                elem_id="stale-note",
            )
            update_targets = gr.Button("Update targets", size="sm")
        result = gr.Markdown(elem_id="gps-result")
        table = gr.Dataframe(
            headers=["Target", "Pixel", "Latitude", "Longitude", "Depth (m)", "Horizontal distance (m)"],
            datatype=["str", "str", "str", "str", "str", "str"], value=[], interactive=False,
            label="Targets", elem_id="target-table", column_widths=["13%", "15%", "18%", "18%", "14%", "22%"],
        )
        map_preview = gr.HTML(elem_id="target-map")
        with gr.Row():
            geojson = gr.Button("Export GeoJSON")
            csv = gr.Button("Export CSV")
            kml = gr.Button("Export KML")
        exported_file = gr.File(label="Download export", elem_id="download-export")

        def photo_status(prepared, focal_px, field_of_view, exif):
            if prepared is None:
                return UPLOAD_PROMPT
            try:
                chosen = resolve_intrinsics(prepared, focal_px, field_of_view, exif)
            except ValueError as exc:
                return f"⚠️ {exc}"
            _, legend = depth_preview(chosen.depth_metres, chosen.sky_mask)
            return legend + "\n\n" + intrinsics_status(chosen)

        def process_upload(path, focal_px, field_of_view, exif):
            try:
                prepared, image, rgb, _ = process_image(path, estimator)
                message = photo_status(prepared, focal_px, field_of_view, exif)
            except (ValueError, ModelError) as exc:
                prepared = image = rgb = None
                message = f"⚠️ {exc}"
            except Exception:
                log.exception("Image processing failed")
                prepared = image = rgb = None
                message = "⚠️ Depth estimation failed. See the server log for details."
            return prepared, image, rgb, message, None, CLICK_PROMPT, *NO_TARGETS

        target_outputs = [target_pixels, targets, used_settings, stale, result, table, map_preview, exported_file]
        cleared = [photo, click_image, preview, status, pixel, selected, *target_outputs]
        lens = [focal, hfov, use_exif]
        settings = [lat, lon, azimuth, *lens, pitch, roll, declination]
        # Upload, selection and target updates share a queue so an earlier inference
        # cannot overwrite a later upload, or two calculations race on target state.
        queue = {"concurrency_id": "photo-workflow", "concurrency_limit": 1}
        process.click(process_upload, [upload, *lens], cleared, **queue)

        def new_upload(path, latitude, longitude, bearing, filled):
            values, found, message = autofill_pose(path, (latitude, longitude, bearing), filled)
            return None, None, None, UPLOAD_PROMPT, None, CLICK_PROMPT, *NO_TARGETS, *values, found, message

        upload.change(
            new_upload, [upload, lat, lon, azimuth, filled_pose],
            [*cleared, lat, lon, azimuth, filled_pose, pose_note], **queue,
        )
        click_image.select(on_pixel_select, [photo, target_pixels], [click_image, pixel, selected], **queue)

        def clear(prepared, xy):
            image = None if prepared is None else mark_targets(prepared.depth.image, (), xy)
            return image, *NO_TARGETS

        clear_targets.click(clear, [photo, pixel], [click_image, *target_outputs], **queue)

        def normalised(values):
            return tuple(None if v in (None, "") or v != v else v for v in values)  # NaN differs from itself.

        def check_stale(used, *current):
            return gr.update(visible=used is not None and normalised(current) != used)

        gr.on([field.change for field in settings], check_stale, [used_settings, *settings], stale,
              show_progress="hidden", **queue)
        gr.on([field.change for field in lens], photo_status, [photo, *lens], status,
              show_progress="hidden", **queue)

        def calculate_target(prepared, xy, saved_pixels, saved_targets, used, add, *current):
            if prepared is None:
                return reject("Process a photo first.")
            if add and xy is None:
                return reject("Click the processed photo to select a point.")
            latitude, longitude, bearing, focal_px, field_of_view, exif, pitch_deg, roll_deg, declination_deg = current
            pixels = (*saved_pixels, xy) if add and xy not in saved_pixels else saved_pixels
            if not pixels:
                return reject("Add a target first.")
            try:
                chosen = resolve_intrinsics(prepared, focal_px, field_of_view, exif)
                located = tuple(
                    locate(chosen, position, latitude, longitude, bearing, f"Target {index}",
                           pitch_deg=optional_number(pitch_deg), roll_deg=optional_number(roll_deg),
                           declination_deg=optional_number(declination_deg))
                    for index, position in enumerate(pixels, start=1)
                )
            except ValueError as exc:
                return reject(str(exc))

            rows = [
                [point.label, f"({x}, {y})", f"{point.latitude:.7f}", f"{point.longitude:.7f}",
                 f"{point.depth_m:.2f}", f"{point.distance_m:.2f}"]
                for point, (x, y) in zip(located, pixels)
            ]
            point = located[pixels.index(xy) if xy in pixels else -1]
            maps = google_maps_link(point.latitude, point.longitude)
            details = (
                f"**{point.label}** · {point.latitude:.7f}, {point.longitude:.7f} · "
                f"[Open in Google Maps]({maps})\n\n"
                f"True camera bearing {point.azimuth_deg:.1f}° (declination {point.declination_deg:+.1f}°). "
                f"{intrinsics_status(chosen)}"
            )
            settings_used = normalised(current)
            if saved_targets and used != settings_used:
                count = len(saved_targets)
                details += f"\n\nMoved {count} earlier target{'s' * (count > 1)} to match the new settings."
            return (
                mark_targets(prepared.depth.image, pixels, xy), pixels, located, settings_used,
                gr.update(visible=False), details, rows, render_map(located), None,
            )

        for button, add in ((calculate, True), (update_targets, False)):
            button.click(
                calculate_target,
                [photo, pixel, target_pixels, targets, used_settings, gr.State(add), *settings],
                [click_image, *target_outputs], **queue,
            )

        def export(points, serialize, suffix):
            if not points:
                return reject("Calculate a target before exporting.")
            return write_export(serialize(list(points)), suffix, exported_file.GRADIO_CACHE)

        geojson.click(lambda points: export(points, points_to_geojson, ".geojson"), targets, exported_file, **queue)
        csv.click(lambda points: export(points, points_to_csv, ".csv"), targets, exported_file, **queue)
        kml.click(lambda points: export(points, points_to_kml, ".kml"), targets, exported_file, **queue)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="Use synthetic depth without downloading a model.")
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link.")
    parser.add_argument("--model", choices=config.MODELS, help=f"DA3 checkpoint (default: {config.DEFAULT_MODEL}).")
    parser.add_argument("--device", choices=config.DA3_DEVICES, help="DA3 compute device (default: auto).")
    parser.add_argument("--resolution", type=int, help="DA3 longest-side resolution (default: 504 pixels).")
    parser.add_argument("--checkpoint-dir", type=Path, help="Load the DA3 checkpoint from this local directory.")
    parser.add_argument("--host", default=os.getenv("CAM2COORDS_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("CAM2COORDS_PORT", "7860")))
    args = parser.parse_args()
    try:
        estimator = None if args.mock else DepthEstimator(
            args.model, device=args.device, process_resolution=args.resolution, checkpoint_dir=args.checkpoint_dir,
        )
    except ValueError as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO)
    build_demo(estimator, mock=args.mock).launch(
        server_name=args.host, server_port=args.port, share=args.share, show_api=False,
    )


if __name__ == "__main__":
    main()
