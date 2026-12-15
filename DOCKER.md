# Running Cam2Coords with Docker

## Prerequisites

- Docker Engine with the Compose plugin, or Docker Desktop running Linux containers.
- A checkout containing [the Compose files](compose.yaml). Run these commands from that checkout.
- Network access to build the image. Real mode downloads the checkpoint on the first photo unless a complete cached or mounted copy is available.
- For optional GPU inference, an NVIDIA GPU with sufficient VRAM, a compatible driver, and NVIDIA Container Toolkit. See [Docker’s Compose GPU guide](https://docs.docker.com/compose/how-tos/gpu-support/).

The Compose build uses Python 3.12.16 on Debian Bookworm slim and the existing pinned project requirements. Transitive dependencies are resolved by pip. The original Dockerfile and source installation remain available. See [the local setup guide](README.md#installation-and-setup).

## Build and start

1. Choose a free host port if 7860 is already in use. To customise settings, copy [`.env.example`](.env.example) to `.env` and edit the copy.
2. Build and start the default CPU service.

   ```bash
   docker compose build app
   docker compose up -d --wait --no-build app
   ```

3. Open `http://127.0.0.1:7860`, or use your chosen host port. The service binds to host loopback. The health check requests the local Gradio configuration and does not run inference.

For a lightweight demo, set `CAM2COORDS_BUILD_TARGET=mock` in `.env` before building and starting. The mock image omits PyTorch and DA3. Upload [the bundled example](examples/synthetic-landscape.png) from your browser and follow [the user guide](README.md#user-guide). If you already built the inference image, use its existing `--mock` option without a second build.

```bash
docker compose stop app
docker compose run --rm --service-ports app --mock
```

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `CAM2COORDS_HOST_PORT` | `7860` | Published host port. The internal port stays 7860. |
| `CAM2COORDS_BUILD_TARGET` | `inference` | Use `inference` for CPU mode or `mock` for a smaller synthetic demo. The GPU override selects `inference`. |
| `CAM2COORDS_DA3_RESOLUTION` | `504` | Longest-side DA3 processing resolution. Use a multiple of 14 and at least 56. |
| `CAM2COORDS_CACHE_VOLUME` | Compose project name followed by `-model-cache` | Name of the persistent Hugging Face cache volume. Set it explicitly to reuse a volume across checkouts or project names. |

The default service sets `CAM2COORDS_DEVICE=cpu`. The GPU override sets it to `cuda`.

## Storage and permissions

| Data | Location |
| --- | --- |
| Model cache | Named volume at `/home/cam2coords/.cache/huggingface`. It survives container replacement if the volume is retained. |
| Already downloaded checkpoint | Optional read-only host directory with `config.json` and `model.safetensors`. |
| Browser uploads and exports | Gradio’s temporary cache. Save GIS downloads on the host for long-term use. Open browser sessions reset when the app restarts. |
| Benchmark inputs and reports | Optional host directories mounted for the benchmark command. Mount input read-only and reports separately with write access. |

The app runs as UID 1000. The image creates a user-writable cache for the named volume. For host mounts, give UID 1000 read access to inputs and write access to the report directory. Use host paths readable by Docker or its VM.

To start with an existing checkpoint, stop the regular service first if it already uses the published port, then run the following from a POSIX shell.

```bash
checkpoint_dir=/absolute/path/to/checkpoint
docker compose stop app
docker compose run --rm --service-ports \
  --volume "$checkpoint_dir:/checkpoint:ro" \
  app --checkpoint-dir /checkpoint
```

To run a benchmark with an input CSV named `cases.csv`, use a separate writable output folder. Inside the CSV, use photo paths relative to the CSV or absolute paths valid inside the container. Add `--mock` for a synthetic benchmark.

```bash
data_dir=/absolute/path/to/benchmark-data
output_dir=/absolute/path/to/reports
docker compose run --rm --entrypoint python \
  --volume "$data_dir:/data:ro" \
  --volume "$output_dir:/reports" \
  app scripts/benchmark.py /data/cases.csv --output /reports/benchmark
```

## Optional NVIDIA GPU

The override builds a separate image using PyTorch 2.8.0 and torchvision 0.23.0 CUDA 12.8 wheels. The image may require several gigabytes to download. Stop the CPU service before switching if it uses the same port.

```bash
docker compose stop app
docker compose -f compose.yaml -f compose.gpu.yaml build app
docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait --no-build app
docker compose -f compose.yaml -f compose.gpu.yaml exec app \
  python -c "import torch; assert torch.cuda.is_available(); print(torch.version.cuda, torch.cuda.get_device_name(0))"
```

CUDA visibility verifies access to the GPU. DA3 also needs about 6.30 GiB of VRAM for weights alone, plus runtime overhead. The local RTX 4050 reports 6,141 MiB, which is below the app’s weight check. Lowering resolution reduces activation memory. The weights still require the same capacity.

## Logs and stopping

```bash
docker compose ps
docker compose logs -f app
docker compose restart app
docker compose stop app
```

Use the same Compose files and project name you used at launch. Keep the named volume to reuse the model cache. The service has no database or startup dependencies.

## Image sizes and verification

The base image’s Linux amd64 layers total about 45 MB compressed. A fresh CPU build was estimated to transfer 0.6–0.8 GB with dependencies. A CUDA build was estimated to transfer 3–4 GB and use 6–10 GB locally. These estimates exclude the roughly 6.30 GiB checkpoint and temporary build cache.

| Image | Disk usage reported by Docker | Compressed content |
| --- | --- | --- |
| CPU inference | 2.88 GB | 662 MB |
| Mock | 998 MB | 231 MB |

Image disk usage includes shared layers. Compressed content describes the built image. Building from source also retrieves dependency packages and base layers.

```bash
docker image ls 'cam2coords:*'
```

Verification used Ubuntu 26.04 under WSL 2 on x86-64 with Docker Engine 29.10.1 and Compose 5.8.1. Both images reached healthy status. The CPU image imported the pinned CPU PyTorch, torchvision and DA3 packages as UID 1000, and all 92 tests passed inside it. Both images passed a Chromium smoke test in mock mode covering two target selections, the map, and GeoJSON, CSV and KML downloads. The synthetic benchmark wrote both reports to a host bind mount, and a cache test file survived container replacement and restart. The GPU Compose configuration passed validation. The CUDA image and full-checkpoint inference were outside this verification run.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Port already allocated | Set `CAM2COORDS_HOST_PORT` to a free port and recreate the service. |
| Image is missing | Build the selected target before running `docker compose up --no-build`. |
| App is healthy but processing fails | Check the model directory, network, writable cache, and host RAM. The health check covers HTTP readiness. |
| Permission denied on a mount | Check Docker access to the host path and UID 1000 access to the mounted files. |
| CUDA is unavailable | Confirm that you used the GPU override, NVIDIA Container Toolkit is configured for Docker, and the container sees the GPU. |
| CUDA is visible but the app rejects the card | Check total VRAM against the checkpoint and runtime overhead. Use CPU mode on a machine with sufficient RAM or use mock mode. |
