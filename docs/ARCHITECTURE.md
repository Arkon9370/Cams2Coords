# Architecture

## Purpose

Describe the application boundaries, coordinate transforms, and deployment choices used by Cam2Coords.

## Table of contents

1. [Components](#components)
2. [Data flow](#data-flow)
3. [Design decisions](#design-decisions)
4. [Deployment](#deployment)
5. [Limitations](#limitations)
6. [Related documents](#related-documents)

## Components

| Component | Responsibility |
| --- | --- |
| [Gradio app](../app.py) | Accepts the upload and camera inputs. Stores the current photo, selected pixel, and targets in Gradio session state. |
| [Image helpers](../utils.py) | Read the photo and EXIF, apply orientation, convert to RGB, resize, and build a display-only depth preview. |
| [Estimator](../model.py) | Loads the configured checkpoint on first use and reuses the loaded model. Mock mode supplies deterministic synthetic depth. |
| [Shared pipeline](../pipeline.py) | Resolves intrinsics, validates clicks and camera settings, and passes the pixel to the projection components. The app and benchmark both use it. |
| [Camera geometry](../geometry.py) and [geodesy](../gps.py) | Convert camera coordinates to offsets and project them to geographic coordinates. |
| [Map preview](../map_preview.py) and [exports](../exports.py) | Render a local interactive map and write temporary GIS downloads. |

The app has no database. A new photo resets session targets. Exports are generated as uniquely named temporary files. See [the README diagrams](../README.md#architecture) for component relationships and callback order.

## Data flow

1. Read the original photo, retain the 35 mm equivalent focal metadata when available, and apply EXIF orientation. Limit the upload’s longest side to 2,048 pixels before passing it to the estimator.
2. Estimate depth and retain the processed image, the equal-sized depth grid, camera intrinsics, and a Boolean sky mask. Real mode stores depth as float32 metres. The preview uses separate display colours and masks invalid and sky pixels.
3. Read a zero-based click as `(x, y)` in the processed image. Reject an out-of-bounds click, classified sky, or non-finite or non-positive depth.
4. Unproject the pixel into the camera frame and rotate the point into North-East-Down, then project the horizontal offset onto WGS84.
5. Update the target set and create a map in local metres. GeoJSON and KML store longitude before latitude. The CSV provides named latitude and longitude columns.

### Coordinate conventions

For optical-axis depth `Z`, the camera coordinates are right `X = (x - cx) Z / fx`, down `Y = (y - cy) Z / fy`, and forward `Z`. A supplied horizontal field of view uses `f = (W / 2) / tan(HFOV / 2)`. Enabled EXIF 35 mm equivalent focal length uses the full-frame diagonal. Overrides use the original upright image centre before scaling the two image axes into the estimator frame.

Azimuth increases clockwise from north. East-positive magnetic declination is added to the input azimuth and wrapped to 360 degrees. Positive pitch raises the optical axis. Positive roll lowers camera-right. With attitude offsets, the conversion uses `Rz(yaw) Ry(pitch) Rx(roll)` on the forward, right, and down axes.

For a level camera at true azimuth `a`, the original equations are preserved.

```text
North = Z cos(a) - X sin(a)
East  = Z sin(a) + X cos(a)
Down  = Y
```

The default WGS84 calculation solves the direct geodesic problem using distance `hypot(North, East)` and bearing `atan2(East, North)`. The spherical path uses 111,111 metres per degree of latitude and a cosine correction for longitude. The tests compare the paths at 999 metres across eight bearings and latitudes from -80 to 80 degrees, with a six-metre tolerance. See [geodesy tests](../tests/test_pose_geodesy.py).

## Design decisions

| Design in the code | Technical effect |
| --- | --- |
| Show the estimator’s processed photo for pixel selection | Avoids mapping a browser click into a differently sized depth frame. |
| Keep float32 depth separate from the preview | Colour scaling cannot change the values used in projection. |
| Use a local Leaflet coordinate system and bundling | The map can pan and zoom in an offline browser without base tiles. |
| Defer model loading until the first real-mode request | The UI can start before checkpoint download. Mock mode runs without importing PyTorch for inference. |
| Store target lists in Gradio state | Keeps the selected photo and results associated with the browser session. |
| Use ellipsoidal geodesy by default | Uses WGS84 for the horizontal projection while keeping the original approximation available in configuration. |

## Deployment

| Target | What runs there | Verification |
| --- | --- | --- |
| Local Python | Gradio and either estimator | Mock browser workflow verified in WSL 2. Full-checkpoint CPU and CUDA runs are to be confirmed. |
| Docker | Gradio with CPU inference dependencies | The Linux image built and passed the mock browser workflow. |
| Google Colab | Notebook setup and optional Gradio app with a temporary share link | Notebook and its dependency requirements checked locally. Hosted GPU inference and the share link are to be confirmed. |
| Hugging Face Static Space | Static HTML and CSS landing page | The page rendered locally. Publication is to be confirmed. |

For a separate Hugging Face Docker Space, use a Docker SDK Space and set `sdk: docker` and `app_port: 7860` in that Space’s README metadata. Hardware must accommodate the chosen inference mode. Hugging Face lists creation of a Docker Space as a paid-plan feature. [Docker Space guide](https://huggingface.co/docs/hub/spaces-sdks-docker) and [Spaces overview](https://huggingface.co/docs/hub/spaces-overview).

## Limitations

- The source is one monocular image. Textureless, reflective, and transparent surfaces can produce unreliable depth or intrinsics. The current repository has no field error distribution.
- Pitch and roll default to zero. Position, bearing, and attitude estimates depend on the supplied camera measurements.
- The pinhole model assumes negligible lens distortion. The horizontal projection does not provide terrain elevation or a calibrated confidence interval.
- A local map displays offsets and orientation. The Google Maps link is an external viewer for an estimated coordinate.

## Related documents

- [Project README](../README.md)
- [Model integration and memory verification](model_notes.md)
- [Benchmark and reference measurements](benchmark.md)
- [Verification record](PROGRESS.md)
