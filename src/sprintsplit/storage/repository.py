"""Versioned JSON files of the analyses: one folder per analysis, every file wrapped in an envelope.

What each file of `<root>/<analysis id>/` holds and who writes it: docs/ARCHITECTURE.md. Every file is
`{"schemaVersion": n, "payload": …}`; files without envelope (written before versioning) count as version 0.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from sprintsplit.core.athlete import AthletePoses
from sprintsplit.core.autocalibration import AutoCalibration
from sprintsplit.core.calibration import Calibration
from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.events import Annotation, EventOverrides, EventSet
from sprintsplit.core.processing import PoseOverrides
from sprintsplit.core.serialization import JSONObject
from sprintsplit.core.tracking import RawDetections
from sprintsplit.storage.errors import (
    CorruptFileError,
    FileAccessError,
    FileMissingError,
    UnsupportedSchemaVersionError,
)

logger = logging.getLogger("sprintsplit.storage")

_MIB = 1024 * 1024
_DELETED = ".deleted"
"""Ends the name of the file that marks an analysis folder as being removed."""


class _Serializable(Protocol):
    def to_dict(self) -> JSONObject: ...


@dataclass(frozen=True, slots=True)
class StoredFile[P: _Serializable]:
    """One kind of file inside an analysis folder.

    When the payload format changes incompatibly, raise `schema_version` and convert the older versions that
    are still readable in `AnalysisRepository.decode`.
    """

    file_name: str
    schema_version: int
    """Version written today."""
    minimum_readable_version: int
    """Oldest readable version; 0 is a file without envelope."""
    from_dict: Callable[[object], P]


DETECTIONS = StoredFile("detections.json", 1, 0, RawDetections.from_dict)
"""All persons in all frames, as produced by pose detection."""
ATHLETE_POSES = StoredFile("athlete.json", 1, 0, AthletePoses.from_dict)
"""The selected athlete's raw and processed poses."""
EVENTS = StoredFile("events.json", 1, 1, EventSet.from_dict)
"""Automatically detected keyframe events; replaced by every new analysis."""
EVENT_OVERRIDES = StoredFile("overrides.json", 1, 1, EventOverrides.from_dict)
"""The user's corrections to the events; never written by an analysis."""
ANNOTATION = StoredFile("annotation.json", 1, 1, Annotation.from_dict)
"""The keyframes of a clip the user marked as completely checked; absent otherwise."""
POSE_OVERRIDES = StoredFile("pose_overrides.json", 1, 1, PoseOverrides.from_dict)
"""Joints the user placed; never written by an analysis."""
CALIBRATION = StoredFile("calibration.json", 1, 1, Calibration.from_dict)
"""Where the camera stood. It belongs to the video, so another athlete or a new analysis keeps it; only one
derived from the body height goes with the athlete."""
AUTO_CALIBRATION = StoredFile("autocalibration.json", 1, 1, AutoCalibration.from_dict)
"""What the automatic calibration found (cones, lane lines) and how it decided; written with every analysis
unless points were removed by hand."""


def video_fingerprint(path: Path) -> str:
    """Identifies a video without reading all of it: size plus SHA-256 of the first and the last MiB."""
    try:
        size = path.stat().st_size
        digest = hashlib.sha256()
        with path.open("rb") as f:
            digest.update(f.read(_MIB))
            f.seek(max(0, size - _MIB))
            digest.update(f.read(_MIB))
    except OSError as e:
        raise FileAccessError(f"cannot read video {path}: {e}") from e
    return f"{size}:{digest.hexdigest()}"


def _stage(path: Path, data: bytes) -> Path:
    """Writes `data` to a hidden temporary file next to `path` and returns it."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".pending")
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return temp


class AnalysisRepository:
    """Files of all analyses below `root`. All methods raise `StorageError`."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def directory(self, analysis_id: str) -> Path:
        return self.root / analysis_id

    def save(self, analysis_id: str, *files: tuple[StoredFile[Any], _Serializable]) -> None:
        """Writes several files as one unit, e.g. detections and athlete poses of the same run.

        All files are staged next to their destination first; only when every write succeeded do they replace
        the previous files, in the given order (each one a rename). If a write fails, the previous files stay.
        """
        directory = self.directory(analysis_id)
        staged: list[tuple[Path, Path]] = []
        try:
            directory.mkdir(parents=True, exist_ok=True)
            for file, payload in files:
                path = directory / file.file_name
                envelope = {"schemaVersion": file.schema_version, "payload": payload.to_dict()}
                staged.append((_stage(path, json.dumps(envelope).encode()), path))
            for temp, path in staged:
                temp.replace(path)
        except OSError as e:
            raise FileAccessError(f"cannot write files of analysis {analysis_id}: {e}") from e
        finally:
            for temp, _ in staged:  # those in place are gone already
                temp.unlink(missing_ok=True)

    def load[P: _Serializable](self, file: StoredFile[P], analysis_id: str) -> P:
        path = self.directory(analysis_id) / file.file_name
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            raise FileMissingError(f"{path} does not exist") from None
        except OSError as e:
            raise FileAccessError(f"cannot read {path}: {e}") from e
        return self.decode(file, data)

    def load_optional[P: _Serializable](self, file: StoredFile[P], analysis_id: str) -> P | None:
        """`None` if there is none. A file that cannot be read (damaged, or of a newer version) is set aside
        and logged: it must not block the analysis for good."""
        try:
            return self.load(file, analysis_id)
        except FileMissingError:
            return None
        except (CorruptFileError, UnsupportedSchemaVersionError):
            logger.exception("%s of %s is unreadable and set aside", file.file_name, analysis_id)
            self.set_aside(file, analysis_id)
            return None

    @staticmethod
    def decode[P: _Serializable](file: StoredFile[P], data: bytes) -> P:
        """Checks the version, then decodes the payload; also used for files outside a folder (fixtures)."""
        try:
            content = json.loads(data)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise CorruptFileError(f"{file.file_name}: {e}") from e
        enveloped = isinstance(content, dict) and "schemaVersion" in content
        version = content["schemaVersion"] if enveloped else 0
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or not file.minimum_readable_version <= version <= file.schema_version
        ):
            raise UnsupportedSchemaVersionError(
                f"{file.file_name}: version {version!r}, readable "
                f"{file.minimum_readable_version}..{file.schema_version}"
            )
        try:
            # All readable versions share today's payload format so far; convert here once they diverge.
            return file.from_dict(content.get("payload") if enveloped else content)
        except InvalidDataError as e:
            raise CorruptFileError(f"{file.file_name}: {e}") from e

    def remove(self, file: StoredFile[Any], analysis_id: str) -> None:
        """Deletes one file; a missing file is not an error."""
        path = self.directory(analysis_id) / file.file_name
        try:
            path.unlink(missing_ok=True)
        except OSError as e:
            raise FileAccessError(f"cannot delete {path}: {e}") from e

    def set_aside(self, file: StoredFile[Any], analysis_id: str) -> None:
        """Renames an unreadable file to `<name>.damaged`, so that it is kept but no longer in the way."""
        path = self.directory(analysis_id) / file.file_name
        try:
            path.replace(path.with_name(f"{path.name}.damaged"))
        except OSError as e:
            raise FileAccessError(f"cannot set aside {path}: {e}") from e

    def delete(self, analysis_id: str) -> None:
        """Removes the analysis folder with all its files; a missing folder is not an error.

        A file beside it says so until the folder is gone: what cannot be removed now, as it is still open or
        the program ends, is removed at the next start.
        """
        directory = self.directory(analysis_id)
        if not directory.exists():
            return
        mark = directory.with_name(f"{analysis_id}{_DELETED}")
        try:
            mark.touch()
            shutil.rmtree(directory)
            mark.unlink()
        except OSError as e:
            raise FileAccessError(f"cannot delete analysis {analysis_id}: {e}") from e

    def finish_deletions(self, known: set[str]) -> None:
        """At start-up: removes the folders whose deletion was begun.

        One that only the library does not know is kept: it holds newer work if the user put back an older
        library. So is one it knows again.
        """
        try:
            entries = list(self.root.iterdir()) if self.root.exists() else []
        except OSError as e:
            raise FileAccessError(f"cannot list {self.root}: {e}") from e
        deleted = {e.name.removesuffix(_DELETED) for e in entries if e.name.endswith(_DELETED)}
        for name in sorted(filter(_is_uuid, deleted)):
            try:
                if name in known:
                    (self.root / f"{name}{_DELETED}").unlink()
                else:
                    self.delete(name)
                    (self.root / f"{name}{_DELETED}").unlink(missing_ok=True)
            except (FileAccessError, OSError):  # must not block the start; tried again at the next one
                logger.exception("Could not remove the deleted analysis folder %s", name)
        for entry in entries:
            if entry.is_dir() and _is_uuid(entry.name) and entry.name not in known | deleted:
                logger.warning("The library does not know the analysis folder %s; kept", entry.name)


def _is_uuid(name: str) -> bool:
    try:
        return str(uuid.UUID(name)) == name
    except ValueError:
        return False
