"""The ONNX models: where they come from, where they are cached, and downloading them.

Models are not part of the repository. `download` is the only network access of the program; it
verifies the archive's SHA-256 before anything is extracted.
"""

from __future__ import annotations

import hashlib
import http.client
import logging
import os
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import platformdirs

from sprintsplit.pose.errors import ModelDownloadError, ModelMissingError

logger = logging.getLogger("sprintsplit.pose")

MODEL_DIR_VARIABLE = "SPRINTSPLIT_MODEL_DIR"
_SOURCE = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk"
_TIMEOUT = 60


@dataclass(frozen=True, slots=True)
class Model:
    """A model shipped as a zip archive that contains one `end2end.onnx`."""

    name: str
    url: str
    sha256: str
    """Checksum of the zip archive."""

    def path(self, directory: Path | None = None) -> Path:
        return (directory or model_dir()) / f"{self.name}.onnx"

    def require(self, directory: Path | None = None) -> Path:
        """The path of the downloaded model; raises `ModelMissingError` if it is not there."""
        path = self.path(directory)
        if not path.is_file():
            raise ModelMissingError(f"{path} is missing; run `sprintsplit models download`")
        return path


def _model(name: str, archive: str, sha256: str) -> Model:
    return Model(name, f"{_SOURCE}/{archive}.zip", sha256)


PERSON_DETECTOR = _model(
    "rtmdet-nano-person",
    "rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e",
    "cb8f6d545a963167acb5a7c98307dcf8a46f7b451ee7e1d8abf2a1f81c26f59d",
)
POSE_MODEL = _model(
    "rtmpose-m-halpe26",
    "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605",
    "55b81170e236040b59fc792ad0a8315301ac4c079a3bdb1095d838aad3088d18",
)
MODELS = (PERSON_DETECTOR, POSE_MODEL)


def model_dir() -> Path:
    """`$SPRINTSPLIT_MODEL_DIR` if set, otherwise `models` in the platform's cache folder."""
    override = os.environ.get(MODEL_DIR_VARIABLE)
    if override:
        return Path(override)
    current, former = (
        Path(platformdirs.user_cache_dir(name, appauthor=False)) / "models"
        for name in ("SprintSplit", "TrackAnalysis")
    )
    # Models from before the app was renamed need not be downloaded again.
    return former if former.is_dir() and not current.is_dir() else current


def download(model: Model, directory: Path | None = None, check: Callable[[], None] = lambda: None) -> Path:
    """Downloads `model` unless it is already there and returns its path; raises `ModelDownloadError`.

    `check` is called between the chunks; what it raises ends the download without leaving anything behind.
    """
    path = model.path(directory)
    if path.is_file():
        return path
    logger.info("Downloading %s from %s", model.name, model.url)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A temporary folder next to the destination, so that an aborted download leaves no model behind.
        with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
            archive = Path(temporary) / "model.zip"
            digest = hashlib.sha256()
            with urllib.request.urlopen(model.url, timeout=_TIMEOUT) as response, archive.open("wb") as f:
                while chunk := response.read(1 << 20):
                    check()
                    digest.update(chunk)
                    f.write(chunk)
            if digest.hexdigest() != model.sha256:
                raise ModelDownloadError(f"{model.url}: checksum {digest.hexdigest()} does not match")
            unpacked = Path(temporary) / "model.onnx"
            with zipfile.ZipFile(archive) as content:
                # Only this one member is read; names inside the archive never become paths.
                member = next((n for n in content.namelist() if n.endswith("end2end.onnx")), None)
                if member is None:
                    raise ModelDownloadError(f"{model.url}: archive without end2end.onnx")
                with content.open(member) as source, unpacked.open("wb") as target:
                    shutil.copyfileobj(source, target)
            unpacked.replace(path)
    # urllib's errors are OSErrors; a broken response (e.g. `IncompleteRead`) is an `HTTPException`.
    except (OSError, http.client.HTTPException, zipfile.BadZipFile) as e:
        raise ModelDownloadError(f"cannot download {model.url}: {e}") from e
    return path
