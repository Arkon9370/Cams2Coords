"""
config.py — central configuration for Cam2Coords.

Keep all tunables here so nothing is hard-coded inside logic modules.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Depth model
# ---------------------------------------------------------------------------

# Default (highest-quality) checkpoint.
# NOTE: verify this checkpoint still exists on the HF Hub before each demo —
# model names on the Hub can change. If loading fails, try the fallback below
# or check https://huggingface.co/models?search=depth-anything for the
# current official Depth Anything V3 repo id.
MODEL_NAME_DEFAULT: str = "depth-anything/Depth-Anything-V3-Large-hf"

# Optional lighter checkpoint for slower/CPU environments or free-tier Colab
# instances that struggle with the Large variant. Swap MODEL_NAME below to
# use it.
MODEL_NAME_LIGHT: str = "depth-anything/Depth-Anything-V3-Small-hf"

# Active model used by model.py. Change this single line to switch variants.
MODEL_NAME: str = MODEL_NAME_DEFAULT

# ---------------------------------------------------------------------------
# Image handling
# ---------------------------------------------------------------------------

MAX_IMAGE_DIMENSION: int = 2048  # longest side, px — larger images are downscaled
MIN_IMAGE_DIMENSION: int = 32

# ---------------------------------------------------------------------------
# Geodesy constants
# ---------------------------------------------------------------------------

METRES_PER_DEGREE_LATITUDE: float = 111_111.0

# ---------------------------------------------------------------------------
# UI defaults
# ---------------------------------------------------------------------------

DEFAULT_LATITUDE: float = 0.0
DEFAULT_LONGITUDE: float = 0.0
DEFAULT_AZIMUTH: float = 0.0

CROSSHAIR_RADIUS_PX: int = 10
CROSSHAIR_COLOR: tuple[int, int, int] = (255, 50, 50)

# ---------------------------------------------------------------------------
# Validation bounds
# ---------------------------------------------------------------------------

LAT_MIN, LAT_MAX = -90.0, 90.0
LON_MIN, LON_MAX = -180.0, 180.0
AZIMUTH_MIN, AZIMUTH_MAX = 0.0, 360.0
