import math

import numpy as np
import pytest
from PIL import Image

import app
from model import FakeDepthEstimator, _adapt_metric_prediction, focal_from_35mm
from pipeline import PreparedPhoto, choose_intrinsics, intrinsics_status, locate
from utils import PhotoPose, load_image, mark_targets, read_pose


def save_with_gps(path, gps):
    image = Image.new("RGB", (64, 48))
    exif = image.getexif()
    exif.get_ifd(34853).update(gps)
    image.save(path, exif=exif)
    return path


def test_gps_tags_are_read_with_hemisphere_and_magnetic_reference(tmp_path):
    path = save_with_gps(tmp_path / "a.jpg", {1: "S", 2: (28.0, 30.0, 36.0), 3: "W", 4: (77.0, 0.0, 0.0), 16: "M", 17: 371.5})
    pose = read_pose(path)
    assert (pose.latitude, pose.longitude) == pytest.approx((-28.51, -77))
    assert pose.bearing == pytest.approx(11.5)
    assert pose.magnetic


@pytest.mark.parametrize("gps", [
    {},
    {2: (28.0, 0.0, 0.0), 4: (77.0, 0.0, 0.0)},  # No hemisphere.
    {1: "N", 2: (0.0, 0.0, 0.0), 3: "E", 4: (0.0, 0.0, 0.0)},  # No GPS fix.
    {1: "N", 2: (99.0, 0.0, 0.0), 3: "E", 4: (77.0, 0.0, 0.0)},
])
def test_unusable_gps_tags_are_ignored(tmp_path, gps):
    assert read_pose(save_with_gps(tmp_path / "a.jpg", gps)) == PhotoPose()


def test_unreadable_file_has_no_pose(tmp_path):
    path = tmp_path / "fake.jpg"
    path.write_text("not an image")
    assert read_pose(path) == PhotoPose()
    assert read_pose(None) == PhotoPose()


def test_autofill_keeps_typed_values_and_clears_values_from_an_earlier_photo(tmp_path):
    tagged = save_with_gps(tmp_path / "a.jpg", {1: "N", 2: (28.0, 0.0, 0.0), 3: "E", 4: (77.0, 0.0, 0.0)})
    plain = save_with_gps(tmp_path / "b.jpg", {})
    values, filled, message = app.autofill_pose(tagged, (None, None, 45), (None, None, None))
    assert values == (28, 77, 45)
    assert "location" in message and "bearing" not in message
    assert app.autofill_pose(plain, values, filled)[0] == (None, None, 45)
    assert app.autofill_pose(plain, (10, 20, 45), (None, None, None))[0] == (10, 20, 45)


def test_sixteen_bit_greyscale_is_scaled_not_clipped(tmp_path):
    path = tmp_path / "scan.png"
    Image.fromarray(np.full((40, 40), 32768, np.uint16)).save(path)
    rgb, _ = load_image(path)
    assert rgb.dtype == np.uint8 and (rgb == 127).all()


def test_floating_point_images_are_rejected(tmp_path):
    path = tmp_path / "depth.tiff"
    Image.fromarray(np.ones((40, 40), np.float32)).save(path)
    with pytest.raises(ValueError, match="Floating-point"):
        load_image(path)


def test_markers_do_not_change_the_photo_used_for_depth():
    photo = np.zeros((100, 200, 3), np.uint8)
    marked = mark_targets(photo, ((199, 0),), (50, 50))
    assert not photo.any()
    assert marked.shape == photo.shape and marked[45:56, 45:56].any() and marked[:12, 185:].any()
    assert mark_targets(photo) is photo


class Prediction:
    depth = np.full((1, 30, 40), 6, np.float32)
    processed_images = np.zeros((1, 30, 40, 3), np.uint8)


def test_metric_model_depth_scales_with_the_chosen_focal_length():
    depth = _adapt_metric_prediction(Prediction, np.zeros((30, 40), bool))
    photo = PreparedPhoto(depth, (400, 300), None)
    assert "Assumed" in intrinsics_status(depth) and "No focal length" in intrinsics_status(depth)
    # 3000 px in the original photo is 300 px in the processed frame, the canonical focal length.
    chosen = choose_intrinsics(photo, focal_px=3000)
    assert chosen.depth_metres[0, 0] == pytest.approx(6)
    assert choose_intrinsics(photo, focal_px=6000).depth_metres[0, 0] == pytest.approx(12)
    assert "No focal length" not in intrinsics_status(chosen)
    # Repeated overrides start from the original prediction and do not accumulate.
    assert choose_intrinsics(photo, focal_px=3000).depth_metres[0, 0] == pytest.approx(6)

    exif = choose_intrinsics(PreparedPhoto(depth, (400, 300), 52), use_exif=True)
    assert exif.depth_metres[0, 0] == pytest.approx(6 * focal_from_35mm(52, (40, 30)) / 300)
    assert locate(chosen, (20, 15), 0, 0, 0).distance_m == pytest.approx(6)


def test_synthetic_depth_ignores_focal_length():
    depth = FakeDepthEstimator(30).infer(np.zeros((30, 40, 3), np.uint8))
    assert choose_intrinsics(PreparedPhoto(depth, (40, 30), None), focal_px=500).depth_metres[0, 0] == 30


def test_kitti_reference_pose_matches_the_projection():
    kitti = pytest.importorskip("scripts.kitti_cases")
    # Camera axes in East-North-Up: right is south, down is down, forward is east.
    rotation = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    assert kitti.bearing_degrees(rotation) == pytest.approx(90)
    lat, lon = kitti.offset_to_wgs84(48, 11, np.array([30.0, 40.0]))
    from gps import wgs84_geod
    azimuth, _, distance = wgs84_geod().inv(11, 48, lon, lat)
    assert distance == pytest.approx(50)
    assert azimuth == pytest.approx(math.degrees(math.atan2(30, 40)))
