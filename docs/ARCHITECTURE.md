# Architecture

| File | Responsibility |
| --- | --- |
| [`app.py`](../app.py) | Gradio interface and session state. |
| [`pipeline.py`](../pipeline.py) | Prepares the photo, chooses the focal length, and turns a click into a `GeoPoint`. Shared by the app and the benchmark. |
| [`model.py`](../model.py) | Loads DA3 on first use. Also holds the mock estimator. |
| [`utils.py`](../utils.py) | Reads images and GPS tags. Draws the depth preview and target pins. |
| [`geometry.py`](../geometry.py), [`gps.py`](../gps.py) | Camera transforms, geodesy, and GIS formats. |
| [`map_preview.py`](../map_preview.py) | Offline Leaflet map in local metres. |
| [`desktop.py`](../desktop.py) | Launcher for the standalone builds. |

## Coordinate conventions

A pixel `(x, y)` with optical-axis depth `Z` becomes a camera-frame point.

```text
X = (x - cx) Z / fx     right
Y = (y - cy) Z / fy     down
```

The point then rotates to north, east, and down with `Rz(bearing) Ry(pitch) Rx(roll)`. For a level camera at true bearing `a`:

```text
North = Z cos(a) - X sin(a)
East  = Z sin(a) + X cos(a)
```

- Bearing increases clockwise from north. East-positive magnetic declination is added to it.
- Positive pitch raises the lens. Positive roll lowers the camera's right side.
- A 35 mm equivalent focal length is converted with the frame diagonal.
- GeoJSON and KML store longitude before latitude.

## Design decisions

- **Clicks use the processed photo.** It has the same size as the depth map, so no second coordinate mapping is needed.
- **One photo has one camera pose.** Changing a setting affects every target. The app marks existing results as out of date, and moves them when you select **Update targets** or add another target.
- **Input mistakes show a message and change nothing else.** Results already on the page stay visible.
- **GPS tags fill the form.** Values you typed are kept unless the new photo has its own tags. Values from an earlier photo are cleared.
- **The map works offline.** It draws local offsets and loads no map tiles.
- **Geodesy uses the WGS84 ellipsoid.** A simpler spherical method is available through `GEODESY_METHOD` in `config.py`.
