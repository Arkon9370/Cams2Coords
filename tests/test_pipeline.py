from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import config
from geometry import pixel_to_camera_point
from model import DepthEstimator, FakeDepthEstimator, Intrinsics, _adapt_prediction
from pipeline import choose_intrinsics, locate, prepare_photo
from utils import depth_preview, load_image


def test_click_uses_the_downscaled_estimator_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAX_IMAGE_DIMENSION", 100)
    path = tmp_path / "scene.png"
    Image.new("RGBA", (200, 120)).save(path)
    prepared = prepare_photo(path, FakeDepthEstimator(depth_m=2, ramp=(1, 2)))
    assert prepared.source_size == (200, 120)
    assert prepared.depth.image.shape == (60, 100, 3)
    point = locate(prepared.depth, (65, 20), 0, 0, 0)
    assert point.depth_m == 107
    assert prepared.depth.depth_metres.dtype == np.float32


def test_orientation_and_exif_are_preserved(tmp_path):
    path = tmp_path / "portrait.jpg"
    image = Image.new("L", (90, 60))
    exif = image.getexif()
    exif[274] = 6
    exif[41989] = 50
    image.save(path, exif=exif)
    rgb, focal = load_image(path)
    assert rgb.shape == (90, 60, 3)
    assert focal == 50


def test_intrinsics_scaling_and_priority(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAX_IMAGE_DIMENSION", 150)
    path = tmp_path / "scene.jpg"
    image = Image.new("RGB", (200, 101))
    exif = image.getexif()
    exif[41989] = 50
    image.save(path, exif=exif)
    photo = prepare_photo(path, FakeDepthEstimator())
    assert Intrinsics(100, 200, 80, 60).scaled((200, 120), (100, 30)) == Intrinsics(50, 50, 40, 15)
    assert choose_intrinsics(photo, 100, 90, True).intrinsics == Intrinsics(
        75, 100 * (76 / 101), 75, 38
    )
    assert choose_intrinsics(photo, hfov_deg=90, use_exif=True).intrinsics.fx == pytest.approx(75)
    assert choose_intrinsics(photo, use_exif=True).intrinsics_source.startswith("EXIF")
    assert choose_intrinsics(photo) is photo.depth


def test_distinct_focal_lengths():
    shared = pixel_to_camera_point(5, 5, 20, 3, 1, 4)
    separate = pixel_to_camera_point(5, 5, 20, 3, 1, 4, focal_y_px=8)
    assert (shared.x, shared.y, shared.z) == (10, 20, 20)
    assert (separate.x, separate.y, separate.z) == (10, 10, 20)


def test_da3_adapter_preserves_the_processed_frame_and_metric_values():
    depth = np.array([[2.4, 3.1]], dtype=np.float32)
    raw = SimpleNamespace(
        is_metric=1, depth=depth[None], processed_images=np.zeros((1, 1, 2, 3), np.uint8),
        sky=None, intrinsics=np.array([[[1.2, 0, 0.8], [0, 1.5, 0.3], [0, 0, 1]]]),
    )
    result = _adapt_prediction(raw, np.array([[True, False]]))
    assert result.intrinsics == Intrinsics(1.2, 1.5, 0.8, 0.3)
    assert np.array_equal(result.depth_metres, depth)
    assert result.size == (2, 1)
    rgb, legend = depth_preview(result.depth_metres, result.sky_mask)
    assert not rgb[0, 0].any()
    assert "3.10 m" in legend
    with pytest.raises(ValueError, match="sky"):
        locate(result, (0, 0), 0, 0, 0)
    undefined = replace(result, depth_metres=np.full_like(depth, np.nan))
    with pytest.raises(ValueError, match="undefined"):
        locate(undefined, (1, 0), 0, 0, 0)


def test_da3_rejects_invalid_image_before_loading():
    estimator = DepthEstimator(process_resolution=504)
    with pytest.raises(ValueError, match="uint8 RGB"):
        estimator.infer(np.zeros((100, 100), dtype=np.uint8))
    with pytest.raises(ValueError, match="too narrow"):
        estimator.infer(np.zeros((4, 1000, 3), dtype=np.uint8))
