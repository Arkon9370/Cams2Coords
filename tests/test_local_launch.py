import sys
from types import SimpleNamespace

import pytest

import app
import config
from model import DepthEstimator, ModelError


@pytest.mark.parametrize(
    ("requested", "has_cuda", "memory", "expected"),
    [("auto", False, 0, "cpu"), ("cpu", True, 0, "cpu"), ("auto", True, 16 * 2**30, "cuda")],
)
def test_local_device_selection(requested, has_cuda, memory, expected):
    torch = fake_torch(has_cuda, memory)
    assert DepthEstimator(device=requested)._resolve_device(torch) == expected


def fake_torch(has_cuda, memory):
    return SimpleNamespace(
        device=lambda name: SimpleNamespace(index=None),
        cuda=SimpleNamespace(
            is_available=lambda: has_cuda,
            get_device_properties=lambda device: SimpleNamespace(total_memory=memory),
        ),
    )


def test_cuda_errors_before_checkpoint_loading():
    estimator = DepthEstimator(device="cuda")
    with pytest.raises(ModelError, match="CUDA is unavailable"):
        estimator._load(fake_torch(False, 0))
    with pytest.raises(ModelError, match="checkpoint weights alone"):
        estimator._load(fake_torch(True, config.DA3_WEIGHT_BYTES - 1))


def test_cli_overrides_environment_and_accepts_local_weights(monkeypatch, tmp_path):
    monkeypatch.setenv("CAM2COORDS_DEVICE", "cuda")
    monkeypatch.setenv("CAM2COORDS_DA3_RESOLUTION", "504")
    for filename in ("config.json", "model.safetensors"):
        (tmp_path / filename).touch()
    monkeypatch.setattr(
        sys, "argv", ["app.py", "--device", "cpu", "--resolution", "336", "--checkpoint-dir", str(tmp_path)]
    )

    def build(estimator, *, mock):
        assert not mock
        assert estimator.device == "cpu"
        assert estimator.process_resolution == 336
        assert estimator.checkpoint_dir == tmp_path
        return SimpleNamespace(launch=lambda **kwargs: None)

    monkeypatch.setattr(app, "build_demo", build)
    app.main()


def test_missing_checkpoint_files_are_reported(tmp_path):
    with pytest.raises(ValueError, match="config.json and model.safetensors"):
        DepthEstimator(checkpoint_dir=tmp_path)
