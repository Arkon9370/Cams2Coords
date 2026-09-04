# Cam2Coords

**AI-powered GPS coordinate estimation from a single image.**

**Status**: **Active Development**
- core image-to-world projection pipeline implemented.
- accuracy benchmarking and persistent deployment ongoing.

## Overview

Upload a photo, provide the camera's GPS position and compass bearing, click on any object in the frame and Cam2Coords estimates that object's real-world latitude/longitude using metric monocular depth estimation and camera geometry.

---
## Problem Statement

Most "image 2 location" tools online do the opposite of what this project does — they try to guess where a photo was taken (geolocation of the camera) using visual landmarks. Cam2Coords instead solves the inverse and arguably more useful problem for fieldwork: the camera's position is already known (it's in your pocket), and what's missing is the position of what you're looking at.

But estimating where an object is, in absolute GPS terms, from a single 2-D photograph is an ill-posed problem: a picture alone has no depth. Cam2Coords resolves this by combining a modern metric monocular depth model with known camera geometry (position + heading) to recover the 3-D location of any pixel in the frame, then projects that 3-D offset onto the WGS84 coordinate system.

This project was built to demonstrate an end-to-end applied computer vision pipeline of a full chain of depth estimation, camera geometry, coordinate frame rotation, and geodetic conversion, wired into an interactive tool. This has practical value in geospatial fieldwork, remote asset inspection, photogrammetry-adjacent workflows, and rapid on-site geotagging without needing LiDAR or a stereo rig.

---
## Features

- **Single-image GPS estimation** — no phone sensors or additional hardware required
- **Metric monocular depth** via Depth Anything V3
- **Click-to-select** target pixel — no manual pixel-coordinate typing
- **Full pinhole-camera + NED + WGS84 pipeline** for geometrically accuracy
- **Depth-map visualization** for sanity-checking model output
- **Google Maps links** for both the selected point and the image centre
- **GeoJSON and CSV export** for direct use in GIS tools (QGIS, ArcGIS, etc.)
- **Bearing + distance** reported alongside the coordinate

---
## System Architecture

```
                 CAM2COORDS
       AI-Powered Image-to-GPS Geolocation

                       │
                       ▼
             ┌─────────────────┐
             │   GitHub Repo   │
             │  source + docs  │
             │  + tests        │
             └────────┬────────┘
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
┌───────────────────┐   ┌───────────────────┐
│ Hugging Face      │   │ Google Colab      │
│ Static Space      │   │                   │
│ (project landing  │   │ GPU inference +   │
│  page — no infer) │   │ Gradio demo       │
└───────────────────┘   └───────────────────┘
```

The Hugging Face component is a **static landing page only** (HTML/CSS/JS). Actual DA3 inference happens in Google Colab, where a free T4 GPU is available. This keeps the whole project on free-tier infrastructure.

---
## How It Works

```
Camera image
      │
      ▼
Depth Anything V3  ──►  metric depth map (float32, metres) + focal length (px)
      │
      ▼
Pinhole unprojection
  Z_c = depth[y, x]
  X_c = (x − cx) · Z_c / f
  Y_c = (y − cy) · Z_c / f
      │
      ▼
Camera → NED rotation (azimuth θ, level camera assumed)
  North = Z_c·cosθ − X_c·sinθ
  East  = Z_c·sinθ + X_c·cosθ
      │
      ▼
NED → WGS84
  Δlat = North / 111111
  Δlon = East  / (111111·cos(lat))
      │
      ▼
GPS (lat, lon) → Google Maps link / GeoJSON / CSV
```
---
## Mathematical Formulation

**1. Pinhole unprojection.** For a pixel `(x, y)` with metric depth `Z_c` along the
optical axis, principal point `(cx, cy)`, and focal length `f` (pixels):

```
X_c = (x − cx) · Z_c / f      # right, camera frame
Y_c = (y − cy) · Z_c / f      # down,  camera frame
```

This assumes a pinhole model with no lens distortion and `fx = fy = f`.

**2. Camera → NED rotation.** For a *level* camera (zero pitch/roll) with azimuth
`θ` (true bearing, clockwise from North):

```
forward (Z_c) → ( cosθ,  sinθ, 0)
right   (X_c) → (−sinθ,  cosθ, 0)
down    (Y_c) → ( 0,      0,   1)

North = Z_c·cosθ − X_c·sinθ
East  = Z_c·sinθ + X_c·cosθ
Down  = Y_c
```

**3. NED → WGS84**, spherical-Earth approximation:

```
Δlat = North / 111111
Δlon = East  / (111111 · cos(camera_lat))

target_lat = camera_lat + Δlat
target_lon = camera_lon + Δlon
```

This introduces <0.3% error within 10 km — acceptable for this application, but
not survey-grade.

All of the above is implemented in [`geometry.py`](geometry.py) and
[`gps.py`](gps.py).

---
## Usage — Google Colab (recommended)

1. Open [`cam2coords_colab.ipynb`](cam2coords_colab.ipynb)
2. Runtime → Change runtime type → **GPU (T4)**.
3. Runtime → **Run all**.
4. Open the Gradio link printed in the final cell's output.
5. Upload a photo, enter camera latitude/longitude/azimuth, click **Process Image**, click a point on the image, click **Calculate GPS**.

The `gradio.live` link is **temporary** — it only works while the Colab runtime stays connected (typically up to 72 hours), and is not a persistent deployment.

---
## Usage — Local

```bash
git clone YOUR_GITHUB_URL
cd cam2coords
pip install -r requirements.txt
python app.py
```
>Requires Python 3.10+. A CUDA GPU is strongly recommended but CPU inference works but is much slower.
>Opens a local Gradio server (and, with share=True as set by default, a temporary public link).

---
## Hugging Face Static Space

The [`hf-static/`](hf-static/) directory contains a self-contained HTML/CSS/JS landing page, deployable as a **free Hugging Face Static Space** (no Gradio/Docker Space required — those tiers are paid). It links out to this GitHub repo and the Colab notebook; it does not run any model itself.

---
## Example Workflow

1. Upload `examples/example1.jpg`.
2. Enter the camera's GPS position (e.g. `28.6139, 77.2090`) and azimuth using mobile compass.
3. Click **Process Image** — the depth map renders.
4. Click a ground-level object in the image (avoid sky/reflective surfaces).
5. Click **Calculate GPS** — get the target's lat/lon, depth, distance, and a Google Maps link.

---
## GIS Export

Results can be exported as GeoJSON (for QGIS, ArcGIS, geopandas, etc.) or CSV:

---
## Limitations & Assumptions

| Factor | Effect on accuracy |
|---|---|
| **Camera tilt (pitch/roll)** | The model assumes a level camera; any tilt shifts the result |
| **Lens distortion** | A perfect pinhole model is assumed; wide-angle/fisheye lenses add error |
| **Spherical Earth** | WGS84 conversion uses a sphere; <0.3% error within 10 km |
| **Depth accuracy** | DA3 metric depth has typical scene-level error of ±10–30%, worse on reflective/textureless surfaces |
| **Azimuth accuracy** | Error scales linearly with range — 1° azimuth error at 100 m ≈ 1.7 m lateral error |
| **Uncertainty calibration** | Not explicitly calibrated — no numeric confidence score is reported, to avoid implying false precision |

Cam2Coords does **not** produce centimeter-accurate GPS. Treat outputs as estimates, most reliable for ground-level objects photographed from a level, stable camera position with an accurate (declination-corrected) compass bearing.

---
## Tech Stack

- **PyTorch** / **Transformers** — model inference
- **Depth Anything V3** — metric monocular depth estimation
- **Gradio** — interactive web UI
- **NumPy** / **Matplotlib** — array math, depth visualization
- **Google Colab** — free GPU compute
- **Hugging Face Static Spaces** — free static hosting

---
## Future Improvements (as Planned)

- Automatic mobile GPS + compass (phone sensors) instead of manual entry
- Phone IMU integration for pitch/roll correction (removing the level-camera assumption)
- Camera intrinsic calibration and lens-distortion correction
- Object detection/segmentation to auto-select targets instead of manual clicks
- Multi-point selection and mapping in a single session
- AR-style live visualization
- Native/PWA mobile experience
- KML export
- Calibrated uncertainty/error-ellipse estimation
 ---
