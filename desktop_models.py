"""Retrieve and verify the official checkpoint for the standalone launcher."""

import hashlib
import logging
from pathlib import Path

from huggingface_hub import snapshot_download

import config
from model import DepthEstimator, ModelError

log = logging.getLogger(__name__)
# SHA256 of the two files at config.MODEL_REVISION.
CHECKSUMS = {
    "config.json": "09adf89474017e717bc05aa86fd3a378708ba8914b036d61874eced328069468",
    "model.safetensors": "8ebe871a022ed58d2fc8fdfb2ebdb31d57b60fe39611c849095851a7b7c6020c",
}


class DesktopEstimator(DepthEstimator):
    def __init__(self, *, models_dir: Path, **kwargs):
        super().__init__(**kwargs)
        self.models_dir = models_dir

    def _load(self, torch):
        self._resolve_device(torch)
        if self.checkpoint_dir is None:
            self.checkpoint_dir = self._official_checkpoint()
        return super()._load(torch)

    def _official_checkpoint(self) -> Path:
        options = dict(
            repo_id=self.model_id, revision=config.MODEL_REVISION,
            allow_patterns=list(CHECKSUMS), cache_dir=self.models_dir,
        )
        for local_only in (True, False):
            try:
                if not local_only:
                    log.info("Fetching the DA3 checkpoint (6.30 GiB) into %s", self.models_dir)
                snapshot = Path(snapshot_download(**options, local_files_only=local_only))
                if all((snapshot / name).is_file() for name in CHECKSUMS):
                    break
            except Exception as exc:
                if not local_only:
                    log.warning("Checkpoint download failed: %s", type(exc).__name__)
        else:
            raise ModelError(
                "The official DA3 checkpoint is unavailable. Connect to the internet and check free disk "
                "space, or use --checkpoint-dir with an existing copy."
            )
        log.info("Verifying SHA256 of the DA3 checkpoint")
        for name, expected in CHECKSUMS.items():
            try:
                with (snapshot / name).open("rb") as file:
                    valid = hashlib.file_digest(file, "sha256").hexdigest() == expected
            except OSError as exc:
                raise ModelError(f"Cannot read {name} in {snapshot}. Check its permissions.") from exc
            if not valid:
                raise ModelError(f"SHA256 verification failed for {name} in {snapshot}. Replace the corrupted cache.")
        return snapshot
