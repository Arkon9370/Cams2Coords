# Cam2Coords

Estimate the latitude and longitude of a target selected in a single photograph using camera position, bearing, and monocular depth.

## Project status

**Overall stage** Research prototype with a verified local mock workflow, CPU Docker image, and Linux CPU standalone build. Real-checkpoint inference and hosted deployment are to be confirmed.

**Last updated** 2026-12-15.

| Feature | Status | Notes |
| --- | --- | --- |
| Local mock workflow | Completed | Chromium verified upload, depth preview, image clicks, and calculation for two targets. |
| Image preparation and coordinate calculation | Completed | Tests cover EXIF orientation, resize alignment, focal overrides, pitch, roll, declination, and WGS84 projection with synthetic inputs. |
| Offline map and GIS exports | Completed | The browser test exercised map zoom and verified GeoJSON, CSV, and KML downloads. |
| Benchmark command | Completed | The template and a populated synthetic case produced CSV and Markdown reports. |
| CPU Docker distribution | Completed | The image built and passed the mock browser workflow. Full-checkpoint inference in the container is to be confirmed. |
| Linux CPU standalone | Completed | The Ubuntu 22.04 build passed the offline self-test and the mock browser workflow. |
| Windows and CUDA standalone releases | In Progress | The release workflow defines the native build matrix. The Windows and CUDA builds and GitHub publishing are to be confirmed. |
| DA3 checkpoint inference | In Progress | The pinned package imports and its preprocessing and output conversion have been exercised. Full-checkpoint inference on CPU and CUDA is to be confirmed. |
| Google Colab notebook | In Progress | The notebook exists. Its dependencies require a Python 3.12 runtime on Colab. A hosted GPU run and public Gradio link are to be confirmed. |
| Hosted CI and Static Space | In Progress | The workflow and static page are present. Hosted CI for this code and the public Space URL are to be confirmed. |
| Field benchmark and live demo | Planned | Reference data and real-model screenshots are to be confirmed. See [verification details](docs/PROGRESS.md). |

## Table of contents

1. [Project status](#project-status)
2. [Overview](#overview)
3. [Key features](#key-features)
4. [Screenshots](#screenshots)
5. [Tech stack](#tech-stack)
6. [Architecture](#architecture)
7. [Project structure](#project-structure)
8. [Prerequisites](#prerequisites)
9. [Installation and setup](#installation-and-setup)
10. [Configuration](#configuration)
11. [Running the application](#running-the-application)
12. [User guide](#user-guide)
13. [API reference](#api-reference)
14. [Testing](#testing)
15. [Troubleshooting](#troubleshooting)
16. [Roadmap](#roadmap)
17. [Contributing, licence, and acknowledgements](#contributing-licence-and-acknowledgements)

## Overview

A pixel identifies a direction in a camera image. Estimating its geographic position also requires depth and the camera’s position and orientation. Cam2Coords estimates optical-axis depth and camera intrinsics with Depth Anything 3, unprojects a selected pixel into camera coordinates, and converts the horizontal offset into a WGS84 coordinate.

The workflow is relevant to geospatial and computer vision experiments where the photographer can supply the camera position and bearing. Each session processes one photo and can retain several target estimates. The app provides a local map and files suitable for GIS inspection.

The projection is two-dimensional and assumes a pinhole camera with negligible lens distortion. Pitch and roll default to zero. Reflective, transparent, and textureless surfaces can affect monocular estimates, and sky classification can be wrong. A one-degree bearing error at 100 metres produces approximately 1.7 metres of lateral error by geometry. Field error and confidence intervals are to be confirmed. See [the projection and its limitations](docs/ARCHITECTURE.md#limitations).

## Key features

- Process an upright RGB photo and display its depth preview alongside the corresponding click image.
- Use predicted intrinsics in real mode or supply a focal length, horizontal field of view, or 35 mm equivalent EXIF value.
- Calculate coordinates using camera bearing, optional pitch and roll, and optional magnetic declination.
- Add several targets, inspect them on a north-up local map, or open the selected target in Google Maps.
- Export the target set as GeoJSON, CSV, or KML with camera and projection metadata.
- Exercise the workflow offline in mock mode after installing dependencies.

## Screenshots

### Reference photo and depth map

| Original courtyard photograph | Matching depth visualisation |
| --- | --- |
| ![DIODE colour photograph of a snowy courtyard with stone arches and a foreground shrub](docs/images/diode-courtyard-rgb.jpg) | ![DIODE depth visualisation of the same courtyard, showing the foreground shrub and more distant stone arches](docs/images/diode-courtyard-depth.jpg) |

Both panels are published DIODE dataset images. A Cam2Coords result from a real photograph is to be confirmed. [Dataset page](https://diode-dataset.org/) and [MIT licence notice](docs/images/diode-LICENSE.txt).

### Application screenshots

The [mock walkthrough screenshots](docs/capture_demo.md#mock-screenshots) show the running application. The [user guide](#user-guide) links each image to the relevant step. [View the static landing page screenshot](docs/images/06-static-landing-page.png).

## Tech stack

The final column describes each tool’s technical role in this project.

### Application and inference

| Technology | Version | Used For | Why It Was Chosen |
| --- | --- | --- | --- |
| Python | 3.10 through 3.12 tested | Application, benchmark, and tests | Supports the pinned scientific and web dependencies and shares code across entry points. |
| Gradio | 5.49.1 | Browser UI, events, and session state | Provides image selection, server callbacks, and downloadable files. |
| Depth Anything 3 | Package 0.0.0, source revision `3d835ec` | Monocular depth and camera intrinsics | The selected nested checkpoint provides metric-scale depth and camera intrinsics together. |
| PyTorch and torchvision | 2.8.0 and 0.23.0 in Docker and the documented local install | DA3 model and image preprocessing dependencies | Matching packages provide CPU execution and platform-specific CUDA builds. |

### Image processing and geospatial output

| Technology | Version | Used For | Why It Was Chosen |
| --- | --- | --- | --- |
| NumPy | 1.26.4 | Image and depth arrays | Keeps the estimator output as aligned float32 depth values. |
| Pillow | 11.3.0 | Image decoding, EXIF orientation, and resizing | Preserves access to photo metadata and normalises uploads to RGB. |
| Matplotlib | 3.10.7 | Depth colour preview | Maps valid depth values to display colours while retaining the metric data separately. |
| pyproj | 3.6.1 on Python 3.10, 3.7.1 on Python 3.11 and 3.12 | WGS84 geodesic calculations | Solves the direct geodesic problem from a bearing and horizontal distance. |
| Leaflet | 1.9.4, bundled | Interactive local map | Provides pan and zoom with a local coordinate system and no external map tiles. |

### Packaging and verification

| Technology | Version | Used For | Why It Was Chosen |
| --- | --- | --- | --- |
| Docker | Python 3.12 slim Bookworm base image | CPU packaging | Installs the documented inference dependencies into an isolated runtime. |
| PyInstaller | 6.16.0 | Standalone Windows and Linux packaging | Bundles the application, Gradio assets and native Python dependencies in one directory. |
| pytest and Ruff | 8.4.2 and 0.14.2 | Tests and lint | Check geometry, data handling, and source conventions across the Python matrix. |
| Playwright | 1.55.0 | Chromium smoke test | Exercises real image clicks, callbacks, map controls, and downloads. |
| GitHub Actions | Checkout v4 and Setup Python v5 | Hosted tests and release builds | Runs source tests and builds release executables on their target operating systems. |

## Architecture

### System components

```mermaid
flowchart LR
    Browser["Browser with Gradio interface"] <--> App["Gradio application"]
    App --> Pipeline["Shared photo and target pipeline"]
    Pipeline --> Estimator["DA3 estimator or mock estimator"]
    Pipeline --> Geo["Camera geometry and WGS84 projection"]
    App --> Output["Target table, Leaflet map, and file downloads"]
    Benchmark["Benchmark CLI"] --> Pipeline
    Landing["Static landing page"] --> Notebook["Colab notebook"]
    Notebook --> App
```

The app and benchmark share the same photo preparation and projection code. The static page links to the notebook. The notebook can launch the app in its runtime.

### Data flow

```mermaid
flowchart LR
    Photo["Photo and EXIF metadata"] --> Prepare["Orient, convert to RGB, and resize"]
    Prepare --> Depth["Processed image, depth, sky mask, and intrinsics"]
    Depth --> Pixel["Select and validate a pixel"]
    Override["Optional intrinsics override"] --> Pixel
    Pixel --> Camera["Unproject to camera coordinates"]
    Pose["Camera position, bearing, and attitude"] --> NED["Rotate to North-East-Down"]
    Camera --> NED
    NED --> WGS["Project the horizontal offset onto WGS84"]
    WGS --> Targets["Session targets and GIS exports"]
```

The processed image and depth grid have matching dimensions. The app uses optical-axis depth in metres to unproject a click. Horizontal projection produces a latitude and longitude.

### Main request sequence

```mermaid
sequenceDiagram
    actor User
    participant App as Gradio
    participant Estimator as Depth estimator
    participant Projection as Projection pipeline
    User->>App: Upload photo and select Process Image
    App->>Estimator: Infer depth from prepared image
    Estimator-->>App: Return aligned image, depth, mask, and intrinsics
    App-->>User: Show the photo and depth preview
    User->>App: Click the photo and add a target
    App->>Projection: Resolve pixel and camera settings
    Projection-->>App: Return projected target
    App-->>User: Refresh the results table and map
    User->>App: Select an export format
    App-->>User: Return a download for the target set
```

One processing request prepares the photo for subsequent target calculations. Exports use the current target set. See [architecture details](docs/ARCHITECTURE.md).

## Project structure

| Path | Purpose |
| --- | --- |
| [`app.py`](app.py) | Gradio interface, session state, and launch options. |
| [`config.py`](config.py), [`model.py`](model.py) | Defaults, checkpoint selection, and estimator implementations. |
| [`pipeline.py`](pipeline.py), [`utils.py`](utils.py) | Photo preparation, intrinsics selection, and target calculation. |
| [`geometry.py`](geometry.py), [`gps.py`](gps.py) | Camera transforms, geodesy, and GIS serialisation. |
| [`map_preview.py`](map_preview.py), [`exports.py`](exports.py) | Offline map and temporary download files. |
| [`scripts/`](scripts/), [`tests/`](tests/) | Benchmark, demo image generation, browser automation, and tests. |
| [`examples/`](examples/), [`docs/`](docs/) | Synthetic inputs, benchmark template, and documentation. |
| [`notebook/`](notebook/), [`hf-static/`](hf-static/), [`Dockerfile`](Dockerfile) | Colab, static hosting, and CPU container entry points. |

## Prerequisites

- Python 3.10 through 3.12 and Git for a source installation. Mock mode needs no model weights or GPU.
- Docker Engine or Docker Desktop for container builds. The supplied Dockerfile installs CPU inference dependencies.
- Internet access for installation and the first real-mode checkpoint retrieval. The checkpoint file is about 6.30 GiB. Allow additional disk for dependencies and cache, and memory for weights and inference overhead. Measured peak requirements are to be confirmed. [Model notes](docs/model_notes.md#memory-and-verification)

## Installation and setup

The commands assume a checkout containing this README and its companion files. A fresh clone tracks the repository’s default branch. Through the audit, GitHub’s `main` still contained the earlier notebook.

```bash
git clone https://github.com/Arkon9370/Cams2Coords
cd Cams2Coords
```

| Platform | Native source installation | Docker |
| --- | --- | --- |
| Linux and Windows via WSL 2 | Linux commands verified in WSL 2 with Python 3.10, 3.11, and 3.12. | Built and smoke-tested with Docker Engine in WSL 2. |
| Windows native | PowerShell commands below. Native verification is to be confirmed. | Use Docker Desktop with Linux containers. Native Windows host verification is to be confirmed. |
| macOS | Use the POSIX commands below with a compatible Python. Native verification is to be confirmed. | Use Docker Desktop with Linux containers. macOS host verification is to be confirmed. |

### Source installation without Docker

1. On Linux, WSL 2, or macOS, run these commands in the checkout. Use a Python executable from the supported version range.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. On native Windows, use PowerShell from the checkout. The example selects Python 3.12 through the Python launcher.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. For real inference on Linux, WSL 2, or Windows with matching wheels available, install the CPU packages below. Use the virtual environment executable shown above for native Windows. For a compatible NVIDIA CUDA 12.8 installation, use the `cu128` wheel index instead of `cpu`. For macOS, use the Apple Silicon commands below if the wheels match your environment. [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/)

   ```bash
   python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
   python -m pip install -r requirements-model.txt
   python -m pip install --no-deps -r requirements-da3.txt
   ```

4. For real inference on Apple Silicon with Python 3.12, the pinned PyTorch and torchvision versions have macOS arm64 wheels. The pinned pycolmap wheel requires macOS 14 or later. Use the CPU mode for this setup. The full native install is to be confirmed. The same pinned releases have no Python 3.12 macOS Intel wheels for those packages. [PyTorch release](https://pypi.org/project/torch/2.8.0/#files), [torchvision release](https://pypi.org/project/torchvision/0.23.0/#files), and [pycolmap release](https://pypi.org/project/pycolmap/3.12.6/#files).

   ```bash
   python -m pip install torch==2.8.0 torchvision==0.23.0
   python -m pip install -r requirements-model.txt
   python -m pip install --no-deps -r requirements-da3.txt
   ```

The model requirements add DA3 runtime dependencies. The final command installs the pinned DA3 source while keeping those selected dependencies.

### Docker installation

1. Start Docker and build the image from the checkout. The Docker recipe installs the real-mode CPU dependencies even if you plan to use mock mode.

   ```bash
   docker build -t cam2coords .
   ```

2. Follow [the container launch commands](#running-the-application). Container build verification covers the Linux image on the WSL 2 host.

## Configuration

| Name | Required | Default | Description |
| --- | --- | --- | --- |
| `CAM2COORDS_HOST` | No | `127.0.0.1` | Local Gradio bind address. The Docker entry point passes `0.0.0.0`. |
| `CAM2COORDS_PORT` | No | `7860` | Local Gradio port. The Docker entry point passes `7860`. |
| `CAM2COORDS_DEVICE` | No | `auto` | Estimator device. Use `cpu` or `cuda` to select explicitly. |
| `CAM2COORDS_DA3_RESOLUTION` | No | `504` | DA3 longest-side processing resolution in pixels. Use a multiple of 14, at least 56. |
| `GRADIO_ANALYTICS_ENABLED` | No | `False` | Default analytics setting supplied before importing Gradio. |
| `HF_HOME` | No | Set by Hugging Face Hub locally. Docker sets `/home/cam2coords/.cache/huggingface`. | Cache location used by the model download. |

CLI flags override the corresponding `CAM2COORDS_*` values. In [`config.py`](config.py), `GEODESY_METHOD` defaults to `geodesic`. The available alternative is `spherical`. The Static Space URL is to be confirmed.

## Running the application

### Standalone executables

The [GitHub Releases page](https://github.com/Arkon9370/Cams2Coords/releases) is the download location once a tagged build is published. Choose the x64 build for your OS.

| Archive name ending | Use |
| --- | --- |
| `windows-x64-cpu.zip` or `linux-x64-cpu.tar.gz` | Use on supported x64 systems without an NVIDIA GPU, or to minimise download size. |
| `windows-x64-cuda.zip` or `linux-x64-cuda.tar.gz` | Use for NVIDIA CUDA acceleration. In `auto` mode the same build uses CPU when CUDA is unavailable. |

The release targets Windows 11 x64 and Ubuntu 22.04 x64 or newer compatible Linux distributions. The extracted package includes Python. For CUDA 12.6, use an NVIDIA driver at version **560.35.05** or newer on Linux and **561.17** or newer on Windows, based on NVIDIA's CUDA 12.6 Update 3 driver versions. The CUDA Toolkit is unnecessary on the target machine. DA3 requires about 6.30 GiB of VRAM for the weights alone, plus runtime overhead. Use CPU or mock mode on smaller GPUs. Peak system RAM and VRAM for real inference are to be confirmed. [NVIDIA CUDA 12.6 release notes](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-toolkit-release-notes/index.html), [model notes](docs/model_notes.md#memory-and-verification)

Allow disk space for the archive, the extracted directory, and the checkpoint (6.30 GiB for real mode). Download and verify the SHA256 of each archive or part listed in `SHA256SUMS.txt`. On Linux use `sha256sum --ignore-missing -c SHA256SUMS.txt` in the download directory and confirm every file you intend to use reports `OK`. On Windows run `Get-FileHash -Algorithm SHA256 -LiteralPath .\<downloaded-file>` and compare its hash with the matching line. If you downloaded numbered parts, follow the [reassembly commands](packaging/release-notes.md#standalone-downloads) before extracting.

The local Linux CPU archive was 509 MiB and used about 1.5 GiB when extracted. Its offline self-test ran in a minimal Ubuntu 22.04 container without Python or extra system packages. Windows and CUDA archive sizes are to be confirmed.

1. Extract the whole directory. Keep the executable and its `_internal` directory together.
2. Start `Cam2Coords.exe` on Windows or run `./Cam2Coords` on Linux. The app opens your browser at a local URL and logs the active port and device. If the browser does not open, copy the URL from the console.
3. For real inference, upload and process a photo to retrieve the official checkpoint. The console reports download and SHA256 verification progress. For offline use, point `--checkpoint-dir` to a complete checkpoint containing `config.json` and `model.safetensors`, or use `--mock` to try the interface with synthetic depth.

| Standalone option | Description |
| --- | --- |
| `--device {auto,cpu,cuda}` | Default `auto`. Uses CUDA if PyTorch detects it. `CAM2COORDS_DEVICE` changes the default. |
| `--port PORT` | Preferred loopback port. Defaults to `CAM2COORDS_PORT` or 8000. An occupied port, or port 0, selects a free port. |
| `--no-browser` | Start the server and print the URL without opening a browser. |
| `--models-dir PATH` | Override the cache directory for the official checkpoint. |
| `--checkpoint-dir PATH` | Load a checkpoint directory you already have and trust. |
| `--resolution PIXELS` | DA3 longest-side processing resolution. |
| `--mock` | Start with synthetic depth. |
| `--version` | Print the build version and exit. |
| `--selftest` | Check localhost HTTP and static UI, CPU native libraries, model imports and the offline synthetic depth pipeline, then exit. |

Uploads, temporary exports, and caches use `%LOCALAPPDATA%\Cam2Coords` on Windows or `$XDG_DATA_HOME/Cam2Coords` on Linux (by default `~/.local/share/Cam2Coords`). Logs appear in the console and rotate in `cam2coords.log` in that directory. Windows may warn about unsigned binaries through SmartScreen or antivirus; verify the checksum and publisher before running the download. On Linux, browser opening requires a configured desktop and `xdg-open`. See [RELEASING.md](RELEASING.md) for local builds and release verification.

### Local launch

1. Start mock mode for a reproducible demo.

   ```bash
   python app.py --mock
   ```

   In native Windows PowerShell, use `.\.venv\Scripts\python.exe app.py --mock` from the checkout.

2. With the model dependencies installed, choose a real-mode device if needed. The first photo starts checkpoint loading. A local checkpoint directory can supply `config.json` and `model.safetensors` from the selected model card.

   ```bash
   python app.py --device auto
   python app.py --device cpu --resolution 336
   python app.py --device cuda
   python app.py --device cpu --checkpoint-dir /path/to/checkpoint
   ```

3. Open `http://127.0.0.1:7860`. You can change the bind address and port with `--host` and `--port`. The optional `--share` requests a temporary public Gradio link. Use local mode for photos or camera coordinates you want to keep private.

### Container launch

Run one of the following commands after building the image. The second command uses a named volume for the checkpoint cache.

```bash
docker run --rm -p 127.0.0.1:7860:7860 cam2coords --mock
docker run --rm -p 127.0.0.1:7860:7860 -v cam2coords-models:/home/cam2coords/.cache/huggingface cam2coords --device cpu
```

### Colab and static hosting

1. Open the [repository notebook](notebook/cam2coords_colab.ipynb). The [public Colab link](https://colab.research.google.com/github/Arkon9370/Cams2Coords/blob/main/notebook/cam2coords_colab.ipynb) follows GitHub’s `main`.
2. Select a GPU if available, and choose the `2026.07` Python 3.12 runtime under **Runtime**, **Change runtime type**. The default Python 3.13 Colab environment is incompatible with the pinned project dependencies. [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html)
3. Run the installation and checks before the launch cell. The launch cell requests a temporary link. A successful hosted inference run is to be confirmed. Free managed Colab runtimes restrict use primarily through an external web interface. [Colab FAQ](https://research.google.com/colaboratory/faq.html)

For a landing page or persistent deployment, see [the Static Space guide](hf-static/README.md) and [deployment boundaries](docs/ARCHITECTURE.md#deployment).

## User guide

### Process a photo and add targets

1. Start mock mode and upload [the synthetic landscape](examples/synthetic-landscape.png). Keep the mock camera inputs at zero. For a real photo, supply the camera latitude, longitude, and clockwise bearing from north.

   ![Synthetic landscape uploaded beside camera latitude, longitude, and bearing fields](docs/images/01-upload-and-camera-settings.png)

2. Select **Process Image**, then click an object in the processed photo. Expect a depth preview, focal source, and a selected pixel coordinate. [View the processed photo and depth preview](docs/images/02-processed-photo-and-depth.png).

3. Select **Calculate GPS & Add Target**. Click another pixel and repeat. Expect one row per target and a local map showing the camera and both estimates. Use **Clear targets** to empty the table. Processing another photo also clears the target set. [View two targets and the local map](docs/images/04-target-results-and-map.png).

### Adjust camera and intrinsics options

1. Open **Camera attitude and declination**. Enter measured values if available. Positive pitch raises the lens, positive roll lowers camera-right, and magnetic declination is positive east. Use zero declination for a bearing already referenced to true north.
2. Open **Advanced: override intrinsics** only when you have an override. Priority is focal length in original upright image pixels, horizontal field of view, enabled 35 mm equivalent EXIF, then estimator intrinsics. Calculate again and check the focal source and corrected true bearing in the result.

   ![Expanded camera attitude and intrinsics override controls](docs/images/03-camera-and-intrinsics-options.png)

### Export a target set

1. Calculate at least one target, then select **Export GeoJSON**, **Export CSV**, or **Export KML**.
2. Download the resulting file. Expect all current targets and metadata including camera location, heading, optical-axis depth, horizontal distance, slant range, and a UTC timestamp. GeoJSON and KML use longitude before latitude.

   ![Local map and GIS export controls with a generated GeoJSON download](docs/images/05-gis-export.png)

### Run a benchmark

1. Copy [the benchmark template](examples/benchmark_template.csv) and enter independently measured coordinates.
2. Run the benchmark command in [the benchmark guide](docs/benchmark.md#run-the-benchmark). Expect a per-case CSV and a Markdown summary. The guide includes the observed empty-template output and explains how to collect field data.

## API reference

The project exposes Python integration functions and Gradio callbacks. The app hides Gradio’s API documentation page. A versioned HTTP API is to be confirmed.

| Interface | Contract |
| --- | --- |
| `app.build_demo(estimator=None, *, mock=False)` | Builds the Gradio interface with an optional custom estimator. |
| `model.DepthEstimator.infer(image_np)` | Accepts a non-empty RGB uint8 array and returns aligned processed RGB, float32 depth in metres, sky mask, and intrinsics in a `DepthResult`. |
| `pipeline.prepare_photo(path, estimator)` | Reads a file, applies EXIF orientation and downscaling, and returns a prepared photo with its estimator result. |
| `pipeline.choose_intrinsics(photo, focal_px=None, hfov_deg=None, use_exif=False)` | Resolves intrinsics in the processed image frame. |
| `pipeline.locate(result, pixel, lat, lon, azimuth, ...)` | Projects an integer pixel in `(x, y)` order to a `GeoPoint` with target coordinates and metadata. |
| `gps.points_to_geojson`, `gps.points_to_csv`, `gps.points_to_kml` | Serialize a list of points and their available metadata. |

Run `python app.py --help` or `python scripts/benchmark.py --help` for command-line arguments.

## Testing

1. Install the development requirements, then run the tests and lint.

   ```bash
   python -m pip install -r requirements-dev.txt
   pytest -q
   ruff check
   ```

2. To run the browser test, install Playwright and Chromium. If Chromium is already installed, pass its executable with `--chromium`.

   ```bash
   python -m pip install playwright==1.55.0
   python -m playwright install chromium
   python scripts/smoke_browser.py
   ```

The audit reran 92 passing tests, Ruff, and the Chromium mock workflow. The test matrix has passed locally on Python 3.10, 3.11, and 3.12. Browser requests to external hosts are blocked during the smoke test. The [CI workflow](.github/workflows/ci.yml) defines hosted checks for the same Python versions. Hosted results for this branch are to be confirmed.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| No image or unreadable image | Upload a readable JPEG, PNG, or WebP with each side at least 32 pixels. For an elongated image, try a less extreme crop. |
| Camera input rejected | Enter latitude from -90 to 90, longitude from -180 to 180, and azimuth from 0 to 360. |
| Selected pixel is sky or depth is undefined | Select a visible object or nearby surface and calculate again. |
| Reported field of view is outside the expected range | Check the focal source and supply a known focal length or field of view if available. |
| CUDA is unavailable | Check the NVIDIA driver and that PyTorch was installed with CUDA support. CPU and mock mode are separate launch options. |
| GPU memory error | Use a device that can hold the weights and runtime overhead. A lower resolution reduces activation memory. |
| Model fails to load | Check network access, disk and memory, the pinned dependencies, and both required files if you used `--checkpoint-dir`. |
| Colab dependency installation fails | Verify that the selected runtime uses Python 3.12. |
| Docker reports a Matplotlib cache warning | The tested image fell back to a temporary cache and completed the mock workflow. |

## Roadmap

| Item | Status | Evidence needed |
| --- | --- | --- |
| Full-checkpoint evaluation | In Progress | A reproducible real-photo run with CPU or CUDA, measured peak memory, and model output. |
| Hosted Colab and CI verification | In Progress | A hosted run and a CI result for the updated code. |
| Static Space publication | Planned | Public Space URL and confirmation of deployment. |
| Field benchmark and live demo capture | Planned | Reference photos with independently measured coordinates and approved real-model screenshots. |

## Contributing, licence, and acknowledgements

1. Read [the architecture guide](docs/ARCHITECTURE.md) and [verification record](docs/PROGRESS.md).
2. Run the tests and lint before submitting a change. Update the relevant guide when a command, behaviour, or supported environment changes.

Cam2Coords code and its generated examples are distributed under the [MIT licence](LICENSE). The [DA3 Nested Giant Large 1.1 checkpoint](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) is separately licensed CC BY-NC 4.0 for non-commercial use. Bundled Leaflet is covered by its [BSD 2-Clause licence](assets/leaflet/LICENSE).

Cam2Coords is credited to Arkon9370 and contributors. The DA3 model and inference package are from [ByteDance Seed’s Depth Anything 3 project](https://github.com/ByteDance-Seed/Depth-Anything-3). The offline map uses [Leaflet](https://leafletjs.com/).
