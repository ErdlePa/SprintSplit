import sqlite3
from datetime import date
from pathlib import Path

import pytest

from sprintsplit.core.kinematics import Sex
from sprintsplit.storage.errors import (
    FingerprintMismatchError,
    InvalidTransitionError,
    UnsupportedSchemaVersionError,
)
from sprintsplit.storage.library import (
    MIGRATIONS,
    SCHEMA_VERSION,
    AnalysisMode,
    AnalysisStatus,
    AnalysisSummary,
    Library,
)
from sprintsplit.storage.paths import DATA_DIR_VARIABLE, data_dir


def test_library_migrates_older_versions_and_keeps_analyses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A library from before the app was renamed stays in use until there is one in the new folder.
    monkeypatch.delenv(DATA_DIR_VARIABLE, raising=False)
    monkeypatch.setattr("platformdirs.user_data_dir", lambda name, appauthor: str(tmp_path / name))
    assert data_dir() == tmp_path / "SprintSplit"
    for folder in ("TrackAnalysis", "SprintSplit"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "library.sqlite").touch()
        assert data_dir() == tmp_path / folder

    for version in range(SCHEMA_VERSION + 1):
        path = tmp_path / f"{version}.sqlite"
        db = sqlite3.connect(path)
        for step in MIGRATIONS[:version]:
            for statement in step:
                db.execute(statement)
        db.execute(f"PRAGMA user_version = {version}")
        db.commit()  # the UPDATE of step 4 opens a transaction that close() would roll back
        db.close()
        if version == 3:  # a recognised "automatic" analysis becomes explicit, one without result stays
            db = sqlite3.connect(path)
            for detected in ("topSpeed", None):  # the recognised one is sure; `None` has no result
                db.execute(
                    "INSERT INTO analysis VALUES (?, '2026-01-01T00:00:00+00:00', NULL, 'automatic', 'ready',"
                    " NULL, '/v', 'f', 1, 1, NULL, NULL, ?, 0.9, NULL, NULL, NULL, NULL)",
                    (str(detected), detected),
                )
            db.commit()
            db.close()
        if version == 5:  # the weight goes, the rest of the athlete stays
            db = sqlite3.connect(path)
            db.execute(
                "INSERT INTO athlete VALUES"
                " ('b', 'Ben', 'male', 1.8, 'Notiz', '2026-01-01T00:00:00+00:00', 76, x'01')"
            )
            db.commit()
            db.close()
        with Library(path) as library:
            library.add_athlete("Anna", Sex.FEMALE, 1.7, photo=b"jpeg")
            if version == 5:
                ben = library.athlete("b")
                assert (ben.name, ben.height_meters, ben.notes, ben.photo) == ("Ben", 1.8, "Notiz", b"\x01")
            if version == 3:
                modes = {r.id: r.mode for r in library.analyses()}
                assert modes == {"topSpeed": AnalysisMode.TOP_SPEED, "None": AnalysisMode.AUTOMATIC}
        assert (tmp_path / f"{version}.v{version}.sqlite").exists() == (0 < version < SCHEMA_VERSION)
        db = sqlite3.connect(path)
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert "weight_kg" not in {column[1] for column in db.execute("PRAGMA table_info(athlete)")}
        db.close()

    path = tmp_path / "newer.sqlite"
    db = sqlite3.connect(path)
    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    db.close()
    with pytest.raises(UnsupportedSchemaVersionError):
        Library(path)

    video, other = tmp_path / "run.mov", tmp_path / "other.mov"
    video.write_bytes(b"video")
    other.write_bytes(b"other")
    with Library(tmp_path / "library.sqlite") as library:
        athlete = library.add_athlete("Ben")
        session = library.add_session("Training", date(2026, 12, 6))
        library.add_session_athlete(session.id, athlete.id)
        assert [a.name for a in library.session_athletes(session.id)] == ["Ben"]
        record = library.create_analysis(
            video, AnalysisMode.BLOCK_START, athlete_id=athlete.id, frame_range=(3, 40), session_id=session.id
        )
        assert (record.status, record.frame_range) == (AnalysisStatus.PENDING, (3, 40))
        library.start_processing(record.id)
        library.fail(record.id, "kaputt")
        assert library.analysis(record.id).error_message == "kaputt"
        library.start_processing(record.id)
        library.finish_processing(record.id, 2, 0.9, 1, slow_motion_factor=4)  # as the analysis found it
        done = library.analysis(record.id)
        assert (done.status, done.error_message, done.selected_track_id) == (AnalysisStatus.READY, None, 2)
        assert (done.slow_motion_factor, done.given_factor) == (4, None)
        library.set_slow_motion(record.id, 1)
        assert library.analysis(record.id).given_factor == 1
        summary = AnalysisSummary(AnalysisMode.TOP_SPEED, 0.9, 0.11, 10.4, 120, 1.84, 0.01)
        library.set_mode(record.id, AnalysisMode.BLOCK_START, summary)
        assert library.analysis(record.id).mode is AnalysisMode.BLOCK_START
        assert library.analysis(record.id).summary == summary
        with pytest.raises(InvalidTransitionError):  # e.g. a late report of a cancelled worker
            library.finish_processing(record.id, track_id=3, quality_score=0.5, pipeline_version=1)
        library.start_processing(record.id)  # a failed re-run keeps the earlier results usable
        library.fail(record.id, "kaputt")
        again = library.analysis(record.id)
        assert (again.status, again.error_message) == (AnalysisStatus.READY, "kaputt")

        moved = tmp_path / "moved.mov"
        video.rename(moved)
        with pytest.raises(FingerprintMismatchError):
            library.relocate_video(record.id, other)
        library.relocate_video(record.id, moved)
        assert library.analysis(record.id).video_path == moved

        library.delete_athlete(athlete.id)
        assert library.analysis(record.id).athlete_id is None
        assert library.session_athletes(session.id) == []
        library.delete_session(session.id)
        assert library.analysis(record.id).session_id is None
