# Progress

| Phase | Status |
| --- | --- |
| A · Correctness | Done. Verified the official DA3 API against pinned source and built its package wheel. The Chromium smoke test verified Gradio’s read-only image selection with real `(x, y)` events, calculation and file downloads. |
| B · Evaluation | Done. Benchmark CLI, CSV template, ground-truth instructions and synthetic end-to-end tests. |
| C · Geometry | Done. Optional pitch and roll, magnetic declination, and selectable WGS84 geodesic and spherical paths. |
| D · Product | Done. Session targets, offline Leaflet map, GeoJSON/CSV/KML, generated example images, Dockerfile, CI matrix, static landing page and documentation. |
| Real inference | Blocked locally. Checkpoint transfer did not complete and the local GPU has less VRAM than the model’s FP32 weights require. T4 verification remains open. |
| Deployment checks | Local browser flow and static page verified. All 92 tests and Ruff passed on Python 3.10, 3.11 and 3.12. Hosted Colab, the Gradio public tunnel, and the Docker image build remain unverified. |
| Owner input | Publish the Static Space and set `HF_SPACE_URL`. Collect reference photographs and coordinates for benchmarking. Capture the live demo after a successful real-model run. |

Phase E is deferred.
