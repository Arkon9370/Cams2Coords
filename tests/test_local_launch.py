import sys
from types import SimpleNamespace

import pytest

import app
from model import DepthEstimator, ModelError


@pytest.mark.parametrize(
    ("requested", "has_cuda", "memory", "expected"),
    [("auto", False, 0, "cpu"), ("cpu", True, 0, "cpu"), ("auto", True, 16 * 2**30, "cuda")],
)
def test_local_device_selection(requested, has_cuda, memory, expected):
    torch = fake_torch(has_cuda, memory)
    assert DepthEstimator(device=requested).resolve_device(torch) == expected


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
        estimator._load(fake_torch(True, estimator.weight_bytes() - 1))


def test_auto_mode_uses_the_cpu_when_the_gpu_is_too_small():
    six_gib_laptop = fake_torch(True, 6141 * 2**20)
    assert DepthEstimator("da3metric-large", device="auto").resolve_device(six_gib_laptop) == "cuda"
    assert DepthEstimator("da3nested-giant-large-1.1", device="auto").resolve_device(six_gib_laptop) == "cpu"


def test_unknown_model_is_rejected(monkeypatch):
    monkeypatch.setenv("CAM2COORDS_MODEL", "imaginary")
    with pytest.raises(ValueError, match="Model must be one of"):
        DepthEstimator()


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
