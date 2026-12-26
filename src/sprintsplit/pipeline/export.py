"""The raw data of an analysis as a folder that can be added to the golden fixtures (`tests/fixtures`)."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from sprintsplit import __version__
from sprintsplit.pipeline.result import MANIFEST
from sprintsplit.storage.errors import FileAccessError, FileMissingError
from sprintsplit.storage.repository import ANNOTATION, DETECTIONS, AnalysisRepository

_FORMAT_VERSION = 1


def export_raw_data(analysis: Path, target: Path, athlete_track_id: int | None = None) -> None:
    """Writes `detections.json` (copied byte for byte) and `metadata.json` of the analysis folder `analysis`
    into `target`, and `annotation.json` if the clip is marked as checked; raises `StorageError`.

    `athlete_track_id` is only given if the athlete was picked by hand.
    """
    analysis = analysis.resolve()
    manifest = AnalysisRepository(analysis.parent).load(MANIFEST, analysis.name)
    detections = analysis / DETECTIONS.file_name
    if not detections.is_file():
        raise FileMissingError(f"{detections} does not exist")
    metadata = {
        **manifest.to_dict(),
        "formatVersion": _FORMAT_VERSION,
        "appVersion": __version__,
        "exportedAt": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if athlete_track_id is not None:
        metadata["athleteTrackID"] = athlete_track_id
    try:
        target.mkdir(parents=True, exist_ok=True)
        if target.resolve() != analysis:
            shutil.copyfile(detections, target / DETECTIONS.file_name)
            annotation = analysis / ANNOTATION.file_name
            if annotation.is_file():
                shutil.copyfile(annotation, target / ANNOTATION.file_name)
            else:  # not one of an earlier export into this folder
                (target / ANNOTATION.file_name).unlink(missing_ok=True)
        (target / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    except OSError as e:
        raise FileAccessError(f"cannot export to {target}: {e}") from e
