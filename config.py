"""Model, image, and geodesy settings."""

MODELS = {"da3nested-giant-large-1.1": "depth-anything/DA3NESTED-GIANT-LARGE-1.1"}
DEFAULT_MODEL = "da3nested-giant-large-1.1"
MODEL_REVISION = "b2359bdf726fb44ef62acca04d629dcf158053e7"
DA3_DEVICES = ("auto", "cpu", "cuda")
DA3_PROCESS_RESOLUTION = 504
DA3_WEIGHT_BYTES = 6_759_382_076  # FP32 tensors in MODEL_REVISION, before runtime overhead.

MAX_IMAGE_DIMENSION = 2048
MIN_IMAGE_DIMENSION = 32
GEODESY_METHOD = "geodesic"  # Set to "spherical" for the legacy local approximation.
METRES_PER_DEGREE_LATITUDE = 111_111.0
LAT_MIN, LAT_MAX = -90.0, 90.0
LON_MIN, LON_MAX = -180.0, 180.0
AZIMUTH_MIN, AZIMUTH_MAX = 0.0, 360.0

# TODO: Set the public Hugging Face Static Space URL after it is created.
HF_SPACE_URL = None
