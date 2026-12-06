"""Evaluate Cam2Coords against photographed targets with reference coordinates."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gps import haversine_distance_m, validate_lat_lon
from model import DepthEstimator, Estimator, FakeDepthEstimator, ModelError
from pipeline import choose_intrinsics, locate, prepare_photo

REQUIRED = ("image_path", "cam_lat", "cam_lon", "azimuth_deg", "px", "py", "true_lat", "true_lon")
METRICS = ("horizontal_error_m", "range_error_m", "depth_error_m")
OUTPUT_FIELDS = (
    *REQUIRED, "focal_px", "hfov_deg", "true_range_m", "estimated_lat", "estimated_lon",
    "depth_m", "range_m", "focal_source", *METRICS, "error",
)


def optional_float(row: dict, key: str) -> float | None:
    value = (row.get(key) or "").strip()
    return float(value) if value else None


def evaluate(row: dict, directory: Path, estimator: Estimator) -> dict:
    image_path = row["image_path"].strip()
    if not image_path:
        raise ValueError("image_path is required.")
    true_lat, true_lon = float(row["true_lat"]), float(row["true_lon"])
    if error := validate_lat_lon(true_lat, true_lon):
        raise ValueError(f"Invalid reference coordinate. {error}")
    reference_range = optional_float(row, "true_range_m")
    if reference_range is not None and (not math.isfinite(reference_range) or reference_range <= 0):
        raise ValueError("true_range_m must be a positive distance in metres.")

    photo = prepare_photo(directory / image_path, estimator)
    result = choose_intrinsics(photo, optional_float(row, "focal_px"), optional_float(row, "hfov_deg"))
    x, y = int(row["px"]), int(row["py"])
    width, height = photo.source_size
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Reference pixel is outside the original upright photo.")
    processed_width, processed_height = result.size
    pixel = int((x + 0.5) * processed_width / width), int((y + 0.5) * processed_height / height)
    point = locate(result, pixel, float(row["cam_lat"]), float(row["cam_lon"]), float(row["azimuth_deg"]))
    measured = {
        "estimated_lat": point.latitude, "estimated_lon": point.longitude,
        "depth_m": point.depth_m, "range_m": point.range_m, "focal_source": point.focal_source,
        "horizontal_error_m": haversine_distance_m(true_lat, true_lon, point.latitude, point.longitude),
    }
    if reference_range is not None:
        reference_depth = reference_range * point.depth_m / point.range_m
        measured.update(
            range_error_m=abs(point.range_m - reference_range),
            depth_error_m=abs(point.depth_m - reference_depth),
        )
    return measured


def benchmark(cases: Path, output: Path, estimator: Estimator, *, mock: bool = False) -> int:
    csv_output = output.with_suffix(".csv")
    summary_output = output.with_suffix(".md")
    if cases.resolve() in (csv_output.resolve(), summary_output.resolve()):
        raise ValueError("Choose an output path different from the input CSV.")
    with cases.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(line for line in source if line.strip() and not line.lstrip().startswith("#"))
        missing = set(REQUIRED) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    results = []
    failed = 0
    for row in rows:
        record = {field: row.get(field) for field in OUTPUT_FIELDS}
        try:
            record.update(evaluate(row, cases.parent, estimator))
        except (ValueError, TypeError, ModelError) as exc:
            record["error"] = str(exc)
            failed += 1
        results.append(record)

    output.parent.mkdir(parents=True, exist_ok=True)
    with csv_output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(results)

    mode = "Synthetic mock estimator" if mock else "DA3 Nested Giant Large 1.1"
    summary = [
        "# Cam2Coords benchmark", "", f"Estimator · {mode}", "",
        f"Evaluated **{len(results) - failed}** of **{len(results)}** cases. Failed cases **{failed}**.", "",
    ]
    if not results:
        summary.append("No cases in the input. Uncomment or add rows to evaluate photographed targets.")
    elif len(results) > failed:
        summary.extend(["| Metric (m) | Count | Mean | Median | P90 |", "| --- | ---: | ---: | ---: | ---: |"])
        for metric in METRICS:
            values = [row[metric] for row in results if row[metric] is not None]
            if values:
                summary.append(
                    f"| {metric} | {len(values)} | {np.mean(values):.3f} | "
                    f"{np.median(values):.3f} | {np.percentile(values, 90):.3f} |"
                )
    summary_output.write_text("\n".join(summary) + "\n", encoding="utf-8")
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results"))
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    estimator = FakeDepthEstimator() if args.mock else DepthEstimator()
    try:
        failures = benchmark(args.cases, args.output, estimator, mock=args.mock)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {args.output.with_suffix('.csv')} and {args.output.with_suffix('.md')}.")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
