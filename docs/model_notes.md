# Depth Anything 3 integration

| | `da3metric-large` (default) | `da3nested-giant-large-1.1` |
| --- | --- | --- |
| Checkpoint | [DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE) | [DA3NESTED-GIANT-LARGE-1.1](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) |
| Weights | 1.24 GiB | 6.30 GiB |
| Licence | Apache 2.0 | CC BY-NC 4.0 |
| Focal length | From EXIF or the user | Predicted, or from EXIF or the user |
| Run on real photos | Yes, CPU and CUDA | No. It exceeds the memory of the development machine. |

Revisions and SHA256 hashes are pinned in [`config.py`](../config.py). The `depth-anything-3` package is pinned to source revision [`3d835ec`](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4).

## Focal length sets the scale

The metric network predicts depth for a camera with a 300 px focal length. Real depth is `prediction × focal / 300`, with the focal length in processed-image pixels. The nested model applies the same rule internally, using its own predicted focal length.

A new focal length must therefore rescale the depth as well as the viewing angle. `pipeline.choose_intrinsics` does both, for both models. If a photo has no focal length, the app assumes a 26 mm phone lens and shows a warning.

## Sky

Both models report a sky score. The app treats a score of 0.3 or more as sky, the threshold used inside DA3, and rejects clicks there. The score is read with a forward hook, because the nested model does not return it.

## Measured performance

DA3METRIC-LARGE at 504 px, including photo loading.

| Device | Time per photo | Peak memory |
| --- | ---: | ---: |
| RTX 4050 laptop, 6 GB | 0.22 s | 2.0 GiB VRAM |
| CPU, 6 container cores | 24 s | 2.5 GiB RAM |

The first photo also loads the model, which took about 40 s on the GPU. In `auto` mode the app uses the CPU when the GPU cannot hold the weights.
