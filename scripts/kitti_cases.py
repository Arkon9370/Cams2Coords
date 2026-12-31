"""Build benchmark cases from KITTI raw drives.

KITTI supplies street photos with the camera position and heading from an RTK GPS/IMU, and
laser scans that give the true position of what each pixel shows. This script picks
targets by a fixed rule and writes them in the benchmark CSV format.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geometry import NEDOffset
from gps import ned_to_wgs84

FIELDS = (
    "image_path", "cam_lat", "cam_lon", "azimuth_deg", "px", "py", "true_lat", "true_lon", "focal_px", "hfov_deg",
    "true_range_m",
)
RANGE_BINS = ((5, 10), (10, 20), (20, 40), (40, 80))
ROAD_LEVEL_M = 1.3  # The camera is about 1.65 m above the road. Skip returns from the road itself.


def read_calibration(path: Path) -> dict[str, np.ndarray]:
    values = {}
    for line in path.read_text().splitlines():
        key, _, numbers = line.partition(":")
        try:
            values[key] = np.array([float(number) for number in numbers.split()])
        except ValueError:
            continue  # calib_time holds a date.
    return values


def rigid(calibration: dict[str, np.ndarray]) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = calibration["R"].reshape(3, 3)
    matrix[:3, 3] = calibration["T"]
    return matrix


def imu_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """IMU axes (forward, left, up) in East-North-Up. KITTI yaw is counter-clockwise from east."""
    cr, sr, cp, sp, cy, sy = (f(a) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


def bearing_degrees(camera_to_enu: np.ndarray) -> float:
    """Clockwise bearing from north of the optical axis."""
    east, north, _ = camera_to_enu[:, 2]
    return math.degrees(math.atan2(east, north)) % 360


def offset_to_wgs84(lat: float, lon: float, enu: np.ndarray) -> tuple[float, float]:
    return ned_to_wgs84(lat, lon, NEDOffset(float(enu[1]), float(enu[0]), 0), method="geodesic")


def visible_points(points: np.ndarray, projection: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Project camera-frame points and drop those hidden behind something nearer.

    The laser sits above the camera, so it can see over objects that block the photo.
    """
    points = points[points[:, 2] > 1]
    homogeneous = points @ projection[:, :3].T + projection[:, 3]
    pixels = homogeneous[:, :2] / homogeneous[:, 2:]
    width, height = size
    inside = ((pixels >= 4) & (pixels < np.array([width - 4, height - 4]))).all(axis=1)
    points, pixels = points[inside], pixels[inside]
    nearest = np.full((height // 8 + 1, width // 8 + 1), np.inf)
    cells = (pixels // 8).astype(int)
    np.minimum.at(nearest, (cells[:, 1], cells[:, 0]), points[:, 2])
    padded = np.pad(nearest, 1, constant_values=np.inf)
    around = np.min([
        padded[1 + dy:padded.shape[0] - 1 + dy, 1 + dx:padded.shape[1] - 1 + dx]
        for dy in (-1, 0, 1) for dx in (-1, 0, 1)
    ], axis=0)
    clear = points[:, 2] <= around[cells[:, 1], cells[:, 0]] * 1.05
    return points[clear], pixels[clear]


def drive_cases(drive: Path, frames: int, per_bin: int, rng: np.random.Generator) -> list[dict]:
    date = drive.parent
    camera = read_calibration(date / "calib_cam_to_cam.txt")
    velo_to_cam = rigid(read_calibration(date / "calib_velo_to_cam.txt"))
    imu_to_velo = rigid(read_calibration(date / "calib_imu_to_velo.txt"))
    rectify = np.eye(4)
    rectify[:3, :3] = camera["R_rect_00"].reshape(3, 3)
    projection = camera["P_rect_02"].reshape(3, 4)
    # P_rect_02 includes the offset from camera 0. Move the origin to camera 2 itself.
    shift = np.eye(4)
    shift[:3, 3] = np.linalg.solve(projection[:, :3], projection[:, 3])
    velo_to_image = shift @ rectify @ velo_to_cam
    projection = np.column_stack([projection[:, :3], np.zeros(3)])
    camera_to_imu = np.linalg.inv(velo_to_image @ imu_to_velo)

    images = sorted((drive / "image_02" / "data").glob("*.png"))
    cases = []
    for index in np.linspace(0, len(images) - 1, frames).round().astype(int):
        image = images[index]
        pose = np.array((drive / "oxts" / "data" / f"{image.stem}.txt").read_text().split(), float)
        lat, lon, _, roll, pitch, yaw = pose[:6]
        to_enu = imu_rotation(roll, pitch, yaw)
        rotation = to_enu @ camera_to_imu[:3, :3]
        camera_enu = to_enu @ camera_to_imu[:3, 3]
        cam_lat, cam_lon = offset_to_wgs84(lat, lon, camera_enu)
        scan = np.fromfile(drive / "velodyne_points" / "data" / f"{image.stem}.bin", np.float32).reshape(-1, 4)
        points = scan[:, :3] @ velo_to_image[:3, :3].T + velo_to_image[:3, 3]
        with Image.open(image) as photo:
            size = photo.size
        points, pixels = visible_points(points, projection, size)
        ranges = np.linalg.norm(points, axis=1)
        for low, high in RANGE_BINS:
            candidates = np.flatnonzero((ranges >= low) & (ranges < high) & (points[:, 1] < ROAD_LEVEL_M))
            for choice in rng.choice(candidates, min(per_bin, len(candidates)), replace=False):
                true_lat, true_lon = offset_to_wgs84(lat, lon, camera_enu + rotation @ points[choice])
                x, y = pixels[choice].astype(int)
                cases.append(dict(zip(FIELDS, (
                    image.resolve(), repr(cam_lat), repr(cam_lon), f"{bearing_degrees(rotation):.4f}", x, y,
                    repr(true_lat), repr(true_lon), projection[0, 0], "", f"{ranges[choice]:.3f}",
                ))))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drives", type=Path, nargs="+", help="Extracted *_sync drive directories.")
    parser.add_argument("--output", type=Path, default=Path("kitti_cases.csv"))
    parser.add_argument("--frames", type=int, default=6, help="Evenly spaced photos per drive.")
    parser.add_argument("--per-bin", type=int, default=2, help="Targets per photo in each distance band.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    cases = [case for drive in args.drives for case in drive_cases(drive, args.frames, args.per_bin, rng)]
    with args.output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(cases)
    print(f"Wrote {len(cases)} targets from {len({case['image_path'] for case in cases})} photos to {args.output}.")


if __name__ == "__main__":
    main()
