# Capture a live demo

1. Open the [Colab notebook](https://colab.research.google.com/github/Arkon9370/Cams2Coords/blob/main/notebook/cam2coords_colab.ipynb) after the changes are on `main`. Select a GPU runtime and run the installation/test cells.
2. Use a real, shareable photograph of a recognizable target with known camera coordinates and true bearing. Strip sensitive metadata if you do not intend to show it publicly. Record camera position, azimuth and tilt for the demonstration.
3. Run the launch cell and open the temporary Gradio link. Upload the photo and process it. Wait for the first checkpoint download and inference to finish before recording.
4. At a readable browser size, record the photo and metric depth panel, click two visible targets, calculate each coordinate and show the results and interactive map. Demonstrate one GIS download.
5. Save a screenshot of the results and a short GIF alongside it in `assets/`. If adding either to the static Space, create `hf-static/assets/` and copy the corresponding file there and add it to `index.html` with alt text. Record photo provenance and whether the shown coordinates are independently measured.

To record GPU memory, foreground inference time and actual output values, run the following in a Python cell with the repo on the import path and a local copy of the photo.

```python
import time

import numpy as np
import torch

from model import DepthEstimator
from utils import load_image

image, _ = load_image("/content/demo_photo.jpg")
estimator = DepthEstimator()
estimator.infer(image)  # Warm up and download/load the weights if needed.
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
started = time.perf_counter()
result = estimator.infer(image)
torch.cuda.synchronize()
valid = result.depth_metres[~result.sky_mask & np.isfinite(result.depth_metres)]
print("Seconds:", time.perf_counter() - started)
print("Peak allocated/reserved MiB:", torch.cuda.max_memory_allocated() / 2**20,
      torch.cuda.max_memory_reserved() / 2**20)
print("GPU:", torch.cuda.get_device_name(0))
print("Depth range (m), processed size, intrinsics:", (valid.min(), valid.max()),
      result.size, result.intrinsics)
```

Add observed values and input size to [model notes](model_notes.md).
