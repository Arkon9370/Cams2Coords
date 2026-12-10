# Depth Anything 3 integration

## Purpose

Record the model revision, verified output contract, memory requirements, and remaining inference tests.

## Table of contents

1. [Model and source](#model-and-source)
2. [Output contract](#output-contract)
3. [Memory and verification](#memory-and-verification)
4. [Related documents](#related-documents)

## Model and source

The official `depth-anything-3` package declares version `0.0.0` at its pinned source revision `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`. The Hub checkpoint is `depth-anything/DA3NESTED-GIANT-LARGE-1.1` at revision `b2359bdf726fb44ef62acca04d629dcf158053e7`. The model card lists 1.40 billion parameters and a CC BY-NC 4.0 licence. The source contract was first reviewed on 2026-12-06. [Pinned source](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4), [Python API](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/docs/API.md), and [checkpoint card](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1).

## Output contract

| Output | Behaviour checked |
| --- | --- |
| `depth`, `is_metric` | Depth is `(N, H, W)` in optical-axis metres. The nested network rescales and aligns depth and pose translation internally and sets `is_metric=1`. Cam2Coords adds no multiplier. |
| `intrinsics`, `processed_images` | Intrinsics are `(N, 3, 3)` matrices in the processed image frame. RGB previews are `(N, H, W, 3)`. The app uses one image and `upper_bound_resize`, which resizes without cropping and rounds dimensions to patch-size multiples. |
| `extrinsics` | World-to-camera `(N, 3, 4)` poses in the DA3 reference frame. The app uses the supplied geographic camera position and attitude to establish its geographic frame. |
| `conf` | Depth confidence at each processed pixel, with shape `(N, H, W)`. DA3 assigns high confidence to replacement sky depth. Cam2Coords rejects sky using a separate mask and exports no calibrated geographic uncertainty. |
| `sky` | The nested network does not pass metric-branch sky logits into the top-level result. The adapter captures the branch output during inference and uses DA3’s threshold of 0.3. |

The pose decoder uses a centred principal point for the pinned preset. Cam2Coords reads both principal-point values from the returned matrix. Upstream point export confirms the optical-axis convention by multiplying the pinhole ray `K⁻¹[u,v,1]` by depth. [Network source](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src/depth_anything_3/model/da3.py) and [output converter](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src/depth_anything_3/utils/io/output_processor.py).

## Memory and verification

| Item | Evidence |
| --- | --- |
| Checkpoint file | Hugging Face reports 6,759,558,100 bytes, approximately 6.30 GiB. |
| FP32 tensors | The checkpoint header lists 6,759,382,076 bytes of FP32 tensors. CUDA uses FP16 autocast for backbone operations, with FP32 parameters and heads. CPU inference uses FP32. |
| Runtime overhead | Inference also uses cast weights, activations, and allocator memory. A smaller resolution reduces activation memory. `torch.cuda.empty_cache()` can release unused allocator blocks while live weights still occupy memory. |
| Local GPU | The RTX 4050 reports 6,141 MiB of total VRAM. The app rejects a CUDA device below the required weight storage before loading. |
| Package verification | The source wheel built and imported with CPU PyTorch 2.8.0 and torchvision 0.23.0. Official preprocessing and output conversion passed with synthetic Torch outputs, including the adapter’s sky hook. Official preprocessing produced a 504 × 280 frame from the example landscape at the default resolution. |
| Full checkpoint | To be confirmed. The initial transfer hit temporary filesystem capacity. A retry using byte ranges on disk timed out. No real-image depth, intrinsics, timing, or peak memory was measured on CPU or a Colab T4. |

Weights download when the first real-mode photo is processed, unless available in the cache or an explicitly selected checkpoint directory. The app reuses a successfully loaded model for later requests.

## Related documents

- [Prerequisites and local setup](../README.md#prerequisites)
- [Architecture and coordinate conventions](ARCHITECTURE.md)
- [Real-model capture and measurement procedure](capture_demo.md)
