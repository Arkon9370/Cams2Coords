# Cam2Coords

**Click an object in a photo and get its GPS position.** Cam2Coords uses the camera's location and compass bearing, AI depth estimation, and camera geometry. It needs no LiDAR, stereo camera, or second photo.

![An iPhone photo is uploaded, its GPS position and bearing fill in automatically, and three clicked objects appear on a map](docs/images/demo.gif)

*Real output from an ordinary iPhone photo on a laptop RTX 4050. The location and bearing come from the photo's own GPS tags.*

## How accurate is it?

I tested it on **226 targets in 30 street photos** from the [KITTI dataset](https://www.cvlibs.net/datasets/kitti/raw_data.php), where a laser scanner gives the true position of each target. The **median error is 1.8 m**.

| Distance to target | Targets | Median error | 90% of targets within |
| --- | ---: | ---: | ---: |
| 5–10 m | 46 | 0.6 m | 1.3 m |
| 10–20 m | 60 | 1.6 m | 3.6 m |
| 20–40 m | 60 | 2.2 m | 9.0 m |
| 40–80 m | 60 | 6.0 m | 18.2 m |

These numbers use a survey-grade camera position and bearing, so they measure the depth model and the geometry. **With a phone, expect a larger error.** Phone GPS is often several metres off, and a 10° compass error moves a target 20 m away by about 3.5 m. In the demo photo above, the estimate is about 7 m from the statue's position on OpenStreetMap.

[Method, every individual result, and how to test your own photos](docs/benchmark.md)

## How it works

```mermaid
flowchart LR
    A[Photo] --> B[Depth Anything 3<br/>metres per pixel]
    B --> C[Clicked pixel<br/>to 3D point]
    D[GPS, bearing, tilt] --> E[Rotate to<br/>north / east]
    C --> E --> F[Latitude and<br/>longitude]
```

1. **Depth.** [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) estimates how far away each pixel is. Its scale depends on the lens, so the app reads the focal length from the photo.
2. **3D point.** The pinhole camera model turns the clicked pixel and its depth into a point in front of the camera.
3. **World position.** The camera's bearing and tilt rotate that point to north and east, and [pyproj](https://pyproj4.github.io/pyproj/) places it on the WGS84 ellipsoid.

With the true laser depth instead of the AI estimate, steps 2 and 3 land within **2 cm** (median) of the KITTI reference positions. Nearly all of the error comes from the depth estimate.

## Quick start

You need Python 3.10–3.12 and Git. The model is a 1.3 GB download on first use and needs about 2 GB of GPU memory. Without a suitable GPU it runs on the CPU.

```bash
git clone https://github.com/Arkon9370/Cams2Coords && cd Cams2Coords
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements-torch-cuda.txt   # No NVIDIA GPU: requirements-torch-cpu.txt
pip install -r requirements-model.txt
pip install --no-deps -r requirements-da3.txt
python app.py
```

Open `http://127.0.0.1:7860`, upload [the example photo](examples/lisbon-statue.jpg), select **Process Image**, and click something.

To try only the interface, install `requirements.txt` and run `python app.py --mock`. Mock mode uses made-up depth.

You can also [run it with Docker](DOCKER.md) or [in Colab](notebook/cam2coords_colab.ipynb) (the notebook is untested on a hosted runtime).

## Using your own photos

- **Use the original file.** Messaging apps often remove the GPS and lens data. Without it, enter the camera position, bearing, and focal length yourself.
- **Hold the phone level**, or enter the tilt under **Camera tilt and declination**.
- **Avoid cropped or zoomed-in edits.** They change the lens geometry.
- **Click solid objects.** Glass, water, and sky have no reliable depth. The app rejects sky.

Results export to GeoJSON, CSV, and KML for QGIS, ArcGIS, or Google Earth.

| Option | Use |
| --- | --- |
| `--model da3nested-giant-large-1.1` | Larger model that also predicts the focal length. Needs more than 6.3 GB of GPU memory. Non-commercial licence. I have not benchmarked it. |
| `--device cpu` | Skip the GPU. |
| `--resolution 336` | Use less memory. |
| `--checkpoint-dir PATH` | Use model files you already have. |

## Limits

- One photo cannot reveal true scale, so distances are estimates. Errors grow with distance.
- The app gives latitude and longitude, not height, and has no per-target confidence value yet.
- The benchmark covers daytime streets in one German city. Other scenes may behave differently.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q && ruff check
```

[`scripts/smoke_browser.py`](scripts/smoke_browser.py) also drives the interface in a real browser.

## More detail

[Architecture and coordinate conventions](docs/ARCHITECTURE.md) · [Model notes](docs/model_notes.md) · [Benchmark](docs/benchmark.md) · [Standalone builds](RELEASING.md)

## Licence and credits

The code is [MIT](LICENSE). The default [DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE) model is Apache 2.0, and the optional nested model is CC BY-NC 4.0. [Leaflet](https://leafletjs.com/) is [BSD 2-Clause](assets/leaflet/LICENSE). The example photo is a resized copy of a [CC0 image from Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Statue_of_Ant%C3%B3nio_Feliciano_de_Castilho_(Lisbon)_August_2014.jpg). The benchmark uses KITTI (Geiger et al., 2013), which is CC BY-NC-SA 3.0. Its photos are not included here.
