# Verification record

## Purpose

List the checks completed for the current implementation and the evidence still needed for release.

## Table of contents

1. [Verified locally](#verified-locally)
2. [To be confirmed](#to-be-confirmed)
3. [Related documents](#related-documents)

## Verified locally

| Area | Evidence |
| --- | --- |
| Tests and lint | 92 tests and Ruff passed. The matrix has passed locally on Python 3.10, 3.11, and 3.12 in WSL 2. |
| Browser workflow | Two targets, map zoom, intrinsics override, and GeoJSON, CSV, and KML downloads passed with external browser requests blocked. |
| CPU Docker image | The latest audited source built and passed the two-target browser workflow inside Docker. DA3 imported as the non-root user, and the Hugging Face cache was writable. Matplotlib fell back to a temporary cache. |
| Benchmark | Empty-template and populated synthetic cases generated CSV and Markdown reports. |
| DA3 integration | The pinned package built and imported locally. Official preprocessing and output conversion were exercised with synthetic Torch outputs. |
| Static page | Rendered locally. The CSS and public repository and notebook references were checked. |

## To be confirmed

| Area | Remaining evidence |
| --- | --- |
| Real CPU and CUDA inference | Load the full checkpoint and record the processed dimensions, actual depth interval, predicted intrinsics, runtime, and memory usage from a real photo. |
| Colab | Complete the notebook on a Python 3.12 hosted GPU runtime and verify the link if sharing is used. |
| Native Windows and macOS | Confirm dependency installation and browser startup on native systems. |
| Publication and hosted CI | Publish updated source where the public notebook points and verify the GitHub workflow on the published revision. |
| Static Space | Record the public Space URL after publication. |
| Accuracy and live demo | Supply reference photographs and independently measured positions. Capture approved real-model screenshots or a GIF. |

No full-checkpoint inference ran during the documentation audit. The local GPU has 6,141 MiB of VRAM and the checkpoint tensors alone require about 6.30 GiB in this adapter. The earlier full transfer did not finish. See [model notes](model_notes.md#memory-and-verification).

## Related documents

- [Project status](../README.md#project-status)
- [Baseline and documentation audit](AUDIT.md)
- [Benchmark guide](benchmark.md)
- [Screenshot and demo guide](capture_demo.md)
