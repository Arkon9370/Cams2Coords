"""Model, image, and geodesy settings."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    revision: str
    weight_bytes: int  # FP32 tensors, before runtime overhead.
    sha256: dict[str, str]


MODELS = {
    # Apache 2.0. Fits a laptop GPU or CPU. Needs a focal length from EXIF or the user.
    "da3metric-large": ModelSpec(
        "depth-anything/DA3METRIC-LARGE",
        "4010e39f3634a45bc60553321fb49fb760bd594e",
        1_336_734_448,
        {
            "config.json": "a336f3e76fe375aaae17a9aed9130c9f2aa061535d317ec57dcb2f1f02e1dd53",
            "model.safetensors": "bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776",
        },
    ),
    # CC BY-NC 4.0. Also predicts intrinsics. Weights alone need 6.30 GiB.
    "da3nested-giant-large-1.1": ModelSpec(
        "depth-anything/DA3NESTED-GIANT-LARGE-1.1",
        "b2359bdf726fb44ef62acca04d629dcf158053e7",
        6_759_382_076,
        {
            "config.json": "09adf89474017e717bc05aa86fd3a378708ba8914b036d61874eced328069468",
            "model.safetensors": "8ebe871a022ed58d2fc8fdfb2ebdb31d57b60fe39611c849095851a7b7c6020c",
        },
    ),
}
DEFAULT_MODEL = "da3metric-large"
DA3_DEVICES = ("auto", "cpu", "cuda")
DA3_PROCESS_RESOLUTION = 504
DA3_CANONICAL_FOCAL = 300.0  # The metric network predicts depth for a 300 px focal length.
ASSUMED_FOCAL_35MM = 26.0  # Typical phone main camera, used when a photo has no focal data.

MAX_IMAGE_DIMENSION = 2048
MIN_IMAGE_DIMENSION = 32
GEODESY_METHOD = "geodesic"  # Set to "spherical" for the legacy local approximation.
METRES_PER_DEGREE_LATITUDE = 111_111.0
LAT_MIN, LAT_MAX = -90.0, 90.0
LON_MIN, LON_MAX = -180.0, 180.0
AZIMUTH_MIN, AZIMUTH_MAX = 0.0, 360.0
