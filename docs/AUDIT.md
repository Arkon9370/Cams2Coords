# Baseline audit

The worktree was clean on `Arka/development`. The shell had no `pytest`; after creating a virtual environment, all 23 original tests passed.

- The estimator used an unrelated Transformers interface and guessed the focal length. The official nested DA3 checkpoint already supplies metre depth and camera intrinsics in its processed frame. The adapter will use the official API and retain the model's sky classification.
- The displayed photo and depth array could have different dimensions. Upload handling also lost orientation and metadata. The UI will share one pixel frame with the geometry and preserve the original upload for EXIF.
- The existing click callback, fixed export paths and default public share need integration tests and safer defaults. The original pinhole and level-camera formulas can stay in place.
- The notebook, landing page and README contain broken paths and unsupported accuracy and deployment claims. Phases B–D will add evaluation, optional camera pose, WGS84 geodesics, multi-point GIS output, CI and deployment files.
