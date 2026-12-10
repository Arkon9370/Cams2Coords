# Project audit

## Purpose

Record the baseline findings and the evidence used to update the documentation.

## Table of contents

1. [Baseline findings](#baseline-findings)
2. [Documentation audit](#documentation-audit)
3. [Related documents](#related-documents)

## Baseline findings

The original baseline on `Arka/development` passed all 23 tests after installing pytest in a virtual environment.

| Finding | Subsequent change |
| --- | --- |
| The earlier estimator used a Transformers interface and guessed the focal length. | The repository added an adapter for the official nested DA3 checkpoint and retains its camera intrinsics. |
| The displayed photo could differ in size from the depth map, and upload handling lost orientation and EXIF information. | The app displays the processed photo for selection and reads EXIF before processing. |
| Click selection, shared export paths, and automatic public sharing needed review. | Browser coverage now exercises clicks and downloads. Export paths are temporary and unique. Public sharing is an explicit option. |
| Deployment links and accuracy statements needed verification. | Links and benchmark tooling were added. Real-model and hosted verification remain open. |

## Documentation audit

The 2026-12-10 audit reviewed local commit `65bd5e3`. The local suite passed 92 tests, Ruff passed, and Chromium completed the offline mock workflow and checked all three download formats. The benchmark template generated an empty report as expected for a template with no reference rows. A prior run built the CPU Docker image and verified the same mock browser workflow inside it.

The audit found three documentation gaps. The Docker check was missing from the written progress record, the notebook’s launch guidance did not account for Colab’s Python version, and the public notebook still pointed to the earlier code on GitHub’s `main`. See [the current verification record](PROGRESS.md) for the remaining checks.

## Related documents

- [Project status](../README.md#project-status)
- [Verification record](PROGRESS.md)
- [Architecture](ARCHITECTURE.md)
