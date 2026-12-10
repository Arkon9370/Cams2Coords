# Screenshot and demo guide

## Purpose

Identify the reference images and verified mock screenshots and record how to capture and measure a real-model run when the required hardware and photo are available.

## Table of contents

1. [Temporary reference images](#temporary-reference-images)
2. [Mock screenshots](#mock-screenshots)
3. [Real-model capture](#real-model-capture)
4. [Record inference measurements](#record-inference-measurements)
5. [Related documents](#related-documents)

## Temporary reference images

The README uses a matched courtyard pair from the DIODE dataset by Vasiljevic and colleagues. Both images are the publisher’s 1024 × 768 previews for scene sample `00011_00105_outdoor_040_010`. Embedded EXIF and IPTC metadata were removed. The image pixels and published depth colours were retained.

| File | Source |
| --- | --- |
| [Courtyard photograph](images/diode-courtyard-rgb.jpg) | [Original colour preview](https://diode-dataset.org/images/full/00011_00105_outdoor_040_010.jpg) |
| [Courtyard depth visualisation](images/diode-courtyard-depth.jpg) | [Original depth preview](https://diode-dataset.org/images/full/00011_00105_outdoor_040_010_depth.jpg) |

DIODE distributes its dataset under the MIT licence. See the [dataset project and citation](https://diode-dataset.org/) and [licence text](images/diode-LICENSE.txt). Replace the README’s two image links, captions, and credit when a Cam2Coords photo and real depth result are ready.

## Mock screenshots

The documented screenshots were captured from a running browser at 1440 × 900 and compressed as PNGs. App screenshots use the bundled landscape illustration and zero-valued mock camera coordinates.

| Capture | Content |
| --- | --- |
| [Upload and camera settings](images/01-upload-and-camera-settings.png) | Mock upload and camera position fields. |
| [Processed photo and depth](images/02-processed-photo-and-depth.png) | Processed image, metric preview, and selected pixel. |
| [Camera and intrinsics options](images/03-camera-and-intrinsics-options.png) | Open attitude and override controls. |
| [Target results and map](images/04-target-results-and-map.png) | Two targets and their local map. |
| [GIS export](images/05-gis-export.png) | Export buttons and a generated GeoJSON download. |
| [Static landing page](images/06-static-landing-page.png) | The landing page rendered locally. |

## Real-model capture

1. Open the [repository notebook](../notebook/cam2coords_colab.ipynb) or the [public Colab notebook link](https://colab.research.google.com/github/Arkon9370/Cams2Coords/blob/main/notebook/cam2coords_colab.ipynb) after the updated code reaches `main`. Follow the [Colab runtime instructions](../README.md#colab-and-static-hosting).
2. Use a shareable photograph with a recognisable target and known camera position and true bearing. Record image provenance and whether the target reference position was independently measured. Remove private files, metadata, and coordinates from material intended for publication.
3. Wait for a successful real-mode inference. At 1440 × 900, capture the processed image and depth preview, two calculated targets on the results map, and a GIS download. Save compressed PNGs under [`docs/images/`](images/).
4. If a short GIF is available, keep it under [`assets/`](../assets/) with provenance. A static Space can use a corresponding copy in `hf-static/assets/` with descriptive alt text when published.

- Screenshot pending: Real-model processed photo and metric depth.
- Screenshot pending: Real-model target table and map.
- Screenshot pending: Real-model GIS download.

## Record inference measurements

Run this cell from the repository directory on a CUDA runtime. Use a shareable photo stored in the session.

```python
import time

import numpy as np
import torch

from model import DepthEstimator
from pipeline import prepare_photo

estimator = DepthEstimator(device="cuda")
photo_path = "/content/demo_photo.jpg"
prepare_photo(photo_path, estimator)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

started = time.perf_counter()
result = prepare_photo(photo_path, estimator).depth
torch.cuda.synchronize()
elapsed = time.perf_counter() - started

valid = result.depth_metres[
    ~result.sky_mask & np.isfinite(result.depth_metres) & (result.depth_metres > 0)
]
print("GPU", torch.cuda.get_device_name(0))
print("Warm processing seconds", elapsed)
print("Peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20)
print("Peak reserved MiB", torch.cuda.max_memory_reserved() / 2**20)
print("Processed size", result.size)
print("Intrinsics", result.intrinsics)
if valid.size:
    print("Non-sky depth interval in metres", valid.min(), valid.max())
```

The timing includes photo preparation and a warm inference call. Record the input size and runtime configuration alongside the observed values in [model notes](model_notes.md).

## Related documents

- [User guide](../README.md#user-guide)
- [Benchmark data collection](benchmark.md#collect-reference-observations)
- [Example inputs](../examples/README.md)
