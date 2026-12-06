# Depth Anything 3 integration

Source reviewed on 2026-12-06. The official `depth-anything-3` package declares version `0.0.0` at [upstream revision 3d835ec](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4). See the [Python API](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/docs/API.md) and [checkpoint card](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) for the 1.40B-parameter, CC BY-NC 4.0 model.

| Output | Verified behavior |
| --- | --- |
| `depth`, `is_metric` | `(N,H,W)` float depth along the optical axis in metres. The nested network internally rescales the metric branch using the predicted intrinsics and aligns depth and pose translation to it, then sets `is_metric=1`. The app applies no extra depth multiplier. |
| `intrinsics`, `processed_images` | `(N,3,3)` pinhole matrices in the processed `H×W` frame, and `(N,H,W,3)` RGB previews. The app uses one image and `upper_bound_resize`, which resizes without cropping and rounds dimensions to patch-size multiples. |
| `extrinsics` | World-to-camera `(N,3,4)` poses in DA3's reference frame. Camera GPS and attitude determine the geographic frame. |
| `conf` | `(N,H,W)` depth confidence. The nested model assigns high confidence to replaced sky depth, so confidence is unsuitable for sky detection or as calibrated geographic uncertainty. |
| `sky` | The public converter accepts a sky output, but the pinned nested network does not propagate the metric branch logits into the top-level result. The app captures the metric branch output during the same forward pass and applies the nested network's own threshold (sky score ≥ 0.3). |

See the pinned [network implementation](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src/depth_anything_3/model/da3.py) and [output converter](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src/depth_anything_3/utils/io/output_processor.py).

## Memory and hardware

The Hub reports a 6,759,558,100-byte safetensors file. Its header lists 6,759,382,076 bytes (~6.30 GiB) of FP32 tensors. The adapter keeps parameters and DA3 heads in FP32 and uses FP16 autocast for CUDA backbone operations. Peak VRAM also includes cast weights, activations, CUDA overhead and allocator reserves. CPU uses FP32 throughout. The first Process Image request downloads and loads the weights; the process reuses the model for later requests.

The local RTX 4050 reports 6,141 MiB of VRAM, below the stored tensor size alone. A free Colab T4 has a larger memory budget, but its peak memory, observed depth range, intrinsics and timing remain unmeasured on that runtime. If a forward pass runs out of memory, start a fresh runtime or lower the input resolution (e.g. `CAM2COORDS_DA3_RESOLUTION=336`). Lower resolution reduces activation memory; loading still requires memory for the model itself. `torch.cuda.empty_cache()` can release unused allocator blocks, but live weights still occupy memory.

## Verification status

The pinned source built a Python wheel locally and imports with PyTorch 2.8.0 and torchvision 0.23.0 CPU wheels. The official preprocessing and Prediction conversion paths passed a local smoke test with synthetic Torch outputs, including the adapter's sky hook. The official processor produced a 504 × 280 frame from the example landscape at the default resolution. The model-card config matches the pinned preset. The pose decoder uses a centered principal point for this preset; Cam2Coords reads `cx` and `cy` from the returned matrix. The upstream exporter also confirms the optical-axis convention by multiplying the pinhole ray `K⁻¹[u,v,1]` by depth before applying camera pose.

Full checkpoint inference remains blocked locally. The initial checkpoint transfer hit the temporary filesystem capacity, and retrying with byte ranges on a disk-backed path timed out. The available RTX 4050 is also too small for this adapter’s FP32 parameter storage. No real-image depth range, intrinsics, peak memory or inference time was measured. The Colab code cells passed local syntax validation. A fresh hosted Colab run and shared link still need verification.
