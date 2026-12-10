# Accuracy benchmark

## Purpose

Describe how to collect reference observations, run the evaluator, and interpret the reports.

## Table of contents

1. [Collect reference observations](#collect-reference-observations)
2. [Prepare the CSV](#prepare-the-csv)
3. [Run the benchmark](#run-the-benchmark)
4. [Read the reports](#read-the-reports)
5. [Related documents](#related-documents)

## Collect reference observations

1. Place the camera at an independently measured point and keep it level. Record the camera coordinates and their measurement accuracy if known.
2. Photograph a clearly identifiable target. Obtain its reference position from a surveyed coordinate or a point you can verify in Google Maps. Record the expected accuracy and match the selected pixel to that physical point.
3. Record the optical axis heading clockwise from north. If the compass reports magnetic north, add east-positive declination to obtain true north.
4. Record a measured slant range in metres if available.

## Prepare the CSV

Copy the [benchmark template](../examples/benchmark_template.csv). Use one row per target. Relative image paths are resolved from the CSV’s directory. Pixel positions are zero-based in the original upright photo after EXIF orientation.

| Field | Required | Meaning |
| --- | --- | --- |
| `image_path` | Yes | Relative or absolute path to a readable photo. |
| `cam_lat`, `cam_lon` | Yes | Camera coordinates in decimal degrees. |
| `azimuth_deg` | Yes | True camera heading clockwise from north. |
| `px`, `py` | Yes | Integer image coordinates, increasing right and down. |
| `true_lat`, `true_lon` | Yes | Independently measured target coordinates in decimal degrees. |
| `focal_px`, `hfov_deg` | No | Optional original-image focal length or horizontal field of view. Focal length takes precedence. |
| `true_range_m` | No | Independent slant range in metres. |

## Run the benchmark

1. Install the model environment for real observations or the base dependencies for mock mode.
2. Run the evaluator from the checkout root. Use `--mock` to check the pipeline with synthetic depth.

   ```bash
   python scripts/benchmark.py examples/benchmark_template.csv --output benchmark_results
   ```

3. Check the generated CSV and Markdown files. The shipped template contains no populated cases. Its verified mock report includes the following output.

   ```text
   Evaluated **0** of **0** cases. Failed cases **0**.

   No cases in the input. Uncomment or add rows to evaluate photographed targets.
   ```

## Read the reports

- The CSV records the selected coordinates, estimate, per-case horizontal haversine error, and any rejected-row explanation.
- A measured slant range enables absolute range error and optical-axis depth error. The script projects the reference slant range onto the selected ray, so this depth comparison depends on the chosen intrinsics.
- The Markdown summary reports mean, median, and 90th percentile for available metrics. Blank and commented lines are skipped.

Real-photo benchmark results are **to be confirmed**. Synthetic cases verify the pipeline and reporting.

## Related documents

- [Benchmark template](../examples/benchmark_template.csv)
- [Projection conventions](ARCHITECTURE.md#coordinate-conventions)
- [Testing commands](../README.md#testing)
