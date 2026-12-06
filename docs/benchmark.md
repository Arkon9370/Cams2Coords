# Accuracy benchmark

Place the camera at a surveyed or otherwise independently measured point. Photograph a clearly identifiable target with a surveyed coordinate or a location you can verify on Google Maps. Record the accuracy of both reference coordinates and match the clicked pixel to the exact physical feature used for the reference. Keep the camera level. Record the optical axis heading clockwise from north. If the compass reports magnetic north, add local magnetic declination (east positive) to get true north.

Copy [the template](../examples/benchmark_template.csv) and add one row per target. Image paths are relative to the CSV. Pixel coordinates are zero-based in the original photo after EXIF orientation, with x increasing to the right and y down. The script maps them to the estimator frame. Optional focal length is in original upright image pixels, followed in priority by horizontal FOV in degrees. An optional independent slant range in metres enables absolute range error and absolute optical-axis depth error. The latter converts reference slant range to axial depth along the chosen pixel ray and thus depends on the selected intrinsics.

```bash
python scripts/benchmark.py examples/benchmark_template.csv --output benchmark_results
```

The CSV includes each estimate, haversine horizontal error and any rejected-row explanation. The Markdown report gives mean, median and 90th percentile for each available error metric. Blank and commented lines are ignored. Use `--mock` for a local pipeline check with synthetic depth.
