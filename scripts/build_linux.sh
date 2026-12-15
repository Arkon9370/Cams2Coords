#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${CAM2COORDS_BUILD_PYTHON:-python3.12}" "$script_dir/build.py" "$@"
