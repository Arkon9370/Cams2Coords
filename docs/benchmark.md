# Accuracy benchmark

## KITTI results

Run on 2026-12-23 with DA3METRIC-LARGE at 504 px on an RTX 4050 laptop GPU.

| Distance | Targets | Median error (m) | P90 error (m) | Median error / distance |
| --- | ---: | ---: | ---: | ---: |
| 5–10 m | 46 | 0.57 | 1.28 | 7.8% |
| 10–20 m | 60 | 1.55 | 3.61 | 10.2% |
| 20–40 m | 60 | 2.19 | 9.00 | 8.1% |
| 40–80 m | 60 | 6.04 | 18.19 | 11.6% |
| **All** | **226** | **1.78** | **9.77** | |

The mean is 4.07 m, because a few targets are badly wrong. The worst miss is 52.5 m. Estimates are about 6% too close (median). [Every target and its error](kitti_results.csv).

## Method

- **Photos.** Six evenly spaced photos from each of five KITTI raw drives (`2011_09_26_drive_0001`, `0035`, `0048`, `0052`, and `0095`).
- **Targets.** Two laser returns in each of four distance bands per photo, picked at random with seed 0. Fewer are used when a band has too few. Returns from the road surface and points hidden from the camera are skipped. No target was removed after seeing the results.
- **Inputs.** Camera position, bearing, and focal length come from KITTI. Tilt stays at zero, as for a casual user.
- **Error.** Horizontal distance between the estimate and the laser position.

**Check of the reference data.** Replacing the model's depth with the laser depth gives a median error of 0.02 m. The app assumes that the lens centre is the image centre. That is not quite true for KITTI, and it raises the figure to 0.31 m.

**What this does not measure.** The camera and target positions share the same GPS/IMU, so GPS and compass error cancel out. A phone adds both. KITTI is not among the training datasets listed in the [DA3 paper](https://arxiv.org/abs/2511.10647), but the photos are all daytime streets in one city.

## Reproduce it

Download the synced drives and the `2011_09_26` calibration from the [KITTI raw data page](https://www.cvlibs.net/datasets/kitti/raw_data.php), and extract them into one folder.

```bash
python scripts/kitti_cases.py path/to/2011_09_26/*_sync --output kitti_cases.csv
python scripts/benchmark.py kitti_cases.csv --output kitti_results
```

## Test your own photos

1. Find targets whose position you can verify, such as statues, signs, or lamp posts visible on a satellite map.
2. Take each photo from a spot you can also locate on the map. Hold the phone level.
3. Copy the [template](../examples/benchmark_template.csv) and add one row per target.
4. Run `python scripts/benchmark.py my_cases.csv --output my_results`.

| Field | Required | Meaning |
| --- | --- | --- |
| `image_path` | Yes | Photo path, relative to the CSV. |
| `cam_lat`, `cam_lon` | Yes | Camera position in decimal degrees. |
| `azimuth_deg` | Yes | Bearing clockwise from true north. |
| `px`, `py` | Yes | Target pixel in the upright, full-size photo. |
| `true_lat`, `true_lon` | Yes | Verified target position. |
| `focal_px`, `hfov_deg` | No | Overrides the focal length stored in the photo. |
| `true_range_m` | No | Measured distance. Adds range errors and the distance table. |
