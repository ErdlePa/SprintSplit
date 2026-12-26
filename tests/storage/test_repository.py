import dataclasses
import json
import os
import uuid
from pathlib import Path

import pytest

from sprintsplit.core.configuration import AnalysisConfiguration, TrackingSettings
from sprintsplit.core.quality import QualityIssue, RecordingQuality
from sprintsplit.core.tracking import RawDetections
from sprintsplit.storage.errors import CorruptFileError, FileAccessError, UnsupportedSchemaVersionError
from sprintsplit.storage.repository import DETECTIONS, AnalysisRepository
from tests.core.synthetic import SyntheticRunner

RUNNER = SyntheticRunner(duration=0.1)
DETECTIONS_PAYLOAD = RawDetections(
    tuple(RUNNER.times), tuple((RUNNER.pose(t),) for t in RUNNER.times), 120, 1920, 1080, 1
)


def test_files_are_kept_read_tolerantly_or_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, analysis_id = AnalysisRepository(tmp_path), str(uuid.uuid4())
    repo.save(analysis_id, (DETECTIONS, DETECTIONS_PAYLOAD))
    assert repo.load(DETECTIONS, analysis_id) == DETECTIONS_PAYLOAD

    # As written by the first versions: without an envelope and with fewer fields.
    old = DETECTIONS_PAYLOAD.to_dict()
    del old["failedFrames"]
    read = AnalysisRepository.decode(DETECTIONS, json.dumps(old).encode())
    assert read == dataclasses.replace(DETECTIONS_PAYLOAD, failed_frames=0)
    quality = RecordingQuality((QualityIssue.LOW_COVERAGE,), 0.8, 0.7, 0.9, 0)
    stored = quality.to_dict()
    del stored["failedFrameRatio"]
    assert RecordingQuality.from_dict(stored) == quality
    config = AnalysisConfiguration.from_dict({"tracking": {"maximumMissedFrames": 3}, "new": 1})
    assert config == AnalysisConfiguration(tracking=TrackingSettings(maximum_missed_frames=3))
    assert AnalysisConfiguration.from_dict(config.to_dict()) == config

    newer = json.dumps({"schemaVersion": 2, "payload": DETECTIONS_PAYLOAD.to_dict()}).encode()
    with pytest.raises(UnsupportedSchemaVersionError):
        AnalysisRepository.decode(DETECTIONS, newer)
    nobody = [[{"joints": {"leftFoot": {}}}], *old["detections"][1:]]  # type: ignore[index]
    for damaged in ({}, {**old, "times": [0]}, {**old, "detections": nobody}):
        content = json.dumps({"schemaVersion": 1, "payload": damaged}).encode()
        with pytest.raises(CorruptFileError):
            AnalysisRepository.decode(DETECTIONS, content)

    def disk_full(fd: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", disk_full)
    with pytest.raises(FileAccessError, match="disk full"):
        repo.save(analysis_id, (DETECTIONS, RawDetections((), (), 30, 1, 1)))
    assert repo.load(DETECTIONS, analysis_id) == DETECTIONS_PAYLOAD
    assert [p.name for p in repo.directory(analysis_id).iterdir()] == ["detections.json"]

    repo = AnalysisRepository(tmp_path / "other")
    known, unknown, gone, open_file = (str(uuid.uuid4()) for _ in range(4))
    for name in (known, unknown, gone, open_file, "notes"):
        (tmp_path / "other" / name).mkdir(parents=True)
    repo.delete(gone)

    def in_use(path: Path) -> None:
        raise PermissionError("in use")

    with monkeypatch.context() as patch:
        patch.setattr("shutil.rmtree", in_use)  # Windows, while a video in it is open
        with pytest.raises(FileAccessError):
            repo.delete(open_file)
    repo.finish_deletions({known})  # an older library, put back, does not know the newer analysis
    assert sorted(p.name for p in (tmp_path / "other").iterdir()) == sorted([known, unknown, "notes"])
