# Cam2Coords

[![CI](https://github.com/Arkon9370/Cams2Coords/actions/workflows/ci.yml/badge.svg)](https://github.com/Arkon9370/Cams2Coords/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arkon9370/Cams2Coords/blob/main/notebook/cam2coords_colab.ipynb)

Estimate the latitude and longitude of objects in a single photo. Supply the camera’s GPS position and compass bearing, then click the objects to locate. Depth Anything 3 estimates metric depth and camera intrinsics. Cam2Coords uses those estimates to project each clicked pixel onto WGS84.

## Run locally

Use Python 3.10–3.12 in a virtual environment. Mock mode runs on CPU with deterministic synthetic depth and works offline after dependency installation.

```bash
git clone https://github.com/Arkon9370/Cams2Coords
cd Cams2Coords
python -m pip install -r requirements.txt
python app.py --mock
```

Open `http://127.0.0.1:7860` and upload either [synthetic example](examples/). Click **Process Image**, click anywhere on the processed photo and select **Calculate GPS & Add Target**. Repeat for additional points. The result table, map and downloads use the current set of points. **Clear targets** empties the set. Processing a new photo starts a new set.

For real inference, install matched PyTorch and torchvision wheels for your machine before installing the pinned DA3 dependencies. The first command below uses the Linux/Windows CPU wheels. For NVIDIA CUDA 12.8, use the PyTorch `cu128` wheel index for the same versions. Check the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/) for other platforms.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-model.txt
python -m pip install --no-deps -r requirements-da3.txt
```

The DA3 requirements install the audited source revision and include the API’s runtime dependencies. The model downloads on the first **Process Image** request. Its FP32 checkpoint is approximately 6.30 GiB before runtime overhead. CUDA uses FP16 autocast and CPU uses FP32. See [model notes](docs/model_notes.md) for the verified API contract and hardware checks.

| Local setup | Command |
| --- | --- |
| Try the full UI without the checkpoint | `python app.py --mock` |
| Use CUDA when available, otherwise use CPU | `python app.py --device auto` |
| Run on CPU with a smaller inference image | `python app.py --device cpu --resolution 336` |
| Run on an NVIDIA GPU with CUDA-enabled PyTorch | `python app.py --device cuda` |
| Use a downloaded copy of the same checkpoint | `python app.py --device cpu --checkpoint-dir /path/to/checkpoint` |

A local checkpoint directory must contain `config.json` and `model.safetensors` from the model card. The app reports if the selected GPU is unavailable or has insufficient VRAM for the weights. CPU inference still needs enough system RAM. The default resolution is 504 pixels on the longest side. Lowering it reduces activation memory and may reduce depth detail.

Flags take precedence over `CAM2COORDS_DEVICE` (default `auto`) and `CAM2COORDS_DA3_RESOLUTION` (default `504`). Use `--host` and `--port` or set `CAM2COORDS_HOST` and `CAM2COORDS_PORT` to change the local server address. Use `--share` to request a temporary public Gradio URL.

## Deployment

- **Colab demo.** Open the [notebook](https://colab.research.google.com/github/Arkon9370/Cams2Coords/blob/main/notebook/cam2coords_colab.ipynb), select a T4 runtime if available and run all cells. It installs the pinned DA3 source, reports the GPU, runs the tests and starts Gradio. The public link is temporary. GPU availability varies, T4 peak memory is pending measurement, and free managed runtimes can terminate workloads that primarily use an external web UI. [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- **Static Hugging Face Space.** Publish the contents of [hf-static/](hf-static/) to a Static Space. The site links to this repository and Colab and runs no inference. Static Spaces are free per Hugging Face’s documentation checked on 2026-12-06. CPU Basic lists no hourly charge, but creating a new Gradio or Docker Space requires a paid plan. [Spaces overview](https://huggingface.co/docs/hub/spaces-overview)
- **Persistent self-hosting.** Build the CPU container with the commands below. For a Hugging Face Docker Space, push this repository to a Docker SDK Space and add a README front matter block containing `sdk: docker` and `app_port: 7860`. Select hardware with enough memory for the weights and inference. [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker)

```bash
docker build -t cam2coords .
docker run --rm -p 127.0.0.1:7860:7860 cam2coords --mock
docker run --rm -p 127.0.0.1:7860:7860 \
  -v cam2coords-models:/home/cam2coords/.cache/huggingface cam2coords
```

## Pipeline

```mermaid
flowchart LR
    A[Photo and EXIF] --> B[DA3 Nested Giant Large 1.1]
    B --> C[Processed RGB, metre depth, intrinsics, sky mask]
    C --> D[Clicked pixel and pinhole unprojection]
    D --> E[Camera to North-East-Down]
    F[Camera GPS, heading and optional attitude] --> E
    E --> G[WGS84 geodesic]
    G --> H[Target table, map, GIS exports]
```

The photo is oriented from EXIF, converted to RGB, and resized. The clickable photo matches the depth grid exactly. The depth array remains float32 metres. Its colour preview labels the usable depth interval and masks sky and missing values.

For depth `Z` at pixel `(x, y)`, the camera-frame point is `((x − cx)Z/fx, (y − cy)Z/fy, Z)`, in right/down/forward order. Automatic mode uses the DA3 focal lengths and principal point. The advanced overrides take precedence in this order.

1. **Focal length** in pixels of the original upright photo.
2. **Horizontal field of view** in degrees, with `f = (W/2) / tan(HFOV/2)`.
3. **EXIF 35 mm equivalent** if enabled and present. This uses the full-frame diagonal for the field-of-view estimate.
4. **DA3 prediction** with no camera calibration required.

Overrides use the original image centre and scale horizontally and vertically into the inference frame. The UI reports the focal lengths and source and flags an implied horizontal FOV outside 20–140°.

Angles use a clockwise heading from north, positive pitch up and positive roll camera-right down. Enter an east-positive magnetic declination if your compass reports magnetic north. With a level camera and true bearing `θ`, the original rotation gives `N = Z cos θ − X sin θ`, `E = Z sin θ + X cos θ`, and `D = Y`. With tilt, the camera-to-NED rotation is `Rz(yaw) Ry(pitch) Rx(roll)` on the forward/right/down axes.

WGS84 uses the geodesic direct problem with horizontal distance `hypot(N, E)` and bearing `atan2(E, N)`. Set `GEODESY_METHOD = "spherical"` in [config.py](config.py) for the legacy fast path, which uses 111,111 m per degree latitude and a cosine correction for longitude. It agrees within 6 m in tests at 999 m, across eight directions and latitudes from −80° to 80°. Use WGS84 near the poles or when projecting longer distances.

## Map and GIS export

The north-up local map supports zoom and pan and shows the camera, its true heading and all estimated targets. It uses bundled Leaflet with a local metre grid and no external map tiles. The most recently selected target also has a Google Maps link.

- **GeoJSON** exports a WGS84 FeatureCollection with longitude/latitude coordinate order.
- **CSV** exports one row per target, including its coordinates and depth.
- **KML** exports placemarks for Google Earth and compatible GIS tools.

All three formats include camera position, input azimuth, true bearing, declination, pitch, roll, optical-axis depth, horizontal distance, slant range, focal source and a UTC timestamp for each estimate.

## Evaluation

See [benchmark collection and CSV format](docs/benchmark.md). The evaluator reports per-case horizontal error, optional range and optical-axis depth errors, and mean, median and p90 across cases.

```bash
python scripts/benchmark.py examples/benchmark_template.csv --output benchmark_results
```

| Dataset | Horizontal mean / median / p90 |
| --- | --- |
| Reference photographs | Pending. Run `scripts/benchmark.py` on real data. |

Automated checks use a known-depth plane and cover cardinal headings, off-centre pixels, high latitudes, EXIF handling, intrinsics scaling and GIS exports. The Chromium smoke test exercises real Gradio click events and downloads with external browser requests blocked.

```bash
python -m pip install -r requirements-dev.txt
pytest -q
ruff check
python -m pip install playwright==1.55.0
python -m playwright install chromium
python scripts/smoke_browser.py
```

## Limitations

| Factor | Effect on accuracy |
| --- | --- |
| Monocular depth and intrinsics | Accuracy varies by scene. Textureless, transparent and reflective regions can give poor depth or focal estimates. Real-world error is unmeasured in this repository. |
| Sky | Classification can miss sky or mark valid surfaces as sky. A pixel classified as sky is rejected. |
| Camera pose and lens | Pitch and roll default to zero. Enter measured values for a tilted camera. The pinhole model assumes negligible lens distortion. |
| Camera position and bearing | An error in the camera coordinates shifts the estimate. At 100 m, a 1° heading error gives about 1.7 m of sideways error. |
| Horizontal projection | WGS84 output is two-dimensional. It uses the horizontal displacement and does not estimate terrain elevation. |
| Uncertainty | Outputs are point estimates without calibrated confidence intervals. Use independent measurements for survey work. |

## License

Cam2Coords code and generated example images are [MIT](LICENSE). The DA3 Nested Giant Large 1.1 checkpoint is [CC BY-NC 4.0](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1), for non-commercial use. Bundled Leaflet is distributed under its [BSD-2-Clause license](assets/leaflet/LICENSE).

See [demo capture steps](docs/capture_demo.md) for screenshots and a GIF from a real inference run.
