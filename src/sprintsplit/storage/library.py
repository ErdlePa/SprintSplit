"""The library: athletes and analyses in SQLite (`library.sqlite`).

The schema version is `PRAGMA user_version`; every change is a new numbered step in `MIGRATIONS`. Shipped
steps are never changed. The processing state of an analysis changes only through the transition methods, so
status, error message and results always fit together.
"""

from __future__ import annotations

import sqlite3
import unicodedata
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from datetime import UTC, date, datetime
from enum import StrEnum
from pathlib import Path
from types import TracebackType

from sprintsplit.core.kinematics import Sex
from sprintsplit.storage.errors import (
    DatabaseError,
    FingerprintMismatchError,
    InvalidTransitionError,
    RecordNotFoundError,
    UnsupportedSchemaVersionError,
)
from sprintsplit.storage.repository import video_fingerprint

MIGRATIONS: tuple[tuple[str, ...], ...] = (
    # 1: athletes and analyses
    (
        """
    CREATE TABLE athlete (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        sex TEXT CHECK (sex IN ('male', 'female')),
        height_meters REAL,
        notes TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL
    )
    """,
        """
    CREATE TABLE analysis (
        id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        athlete_id TEXT REFERENCES athlete (id) ON DELETE SET NULL,
        mode TEXT NOT NULL CHECK (mode IN ('automatic', 'blockStart', 'topSpeed')),
        status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
        error_message TEXT,
        video_path TEXT NOT NULL,
        video_fingerprint TEXT NOT NULL,
        slow_motion_factor REAL NOT NULL,
        pipeline_version INTEGER NOT NULL DEFAULT 0,
        quality_score REAL,
        selected_track_id INTEGER
    )
    """,
        "CREATE INDEX analysis_athlete ON analysis (athlete_id)",
    ),
    # 2: what the analysis found, for the library table
    (
        "ALTER TABLE analysis ADD COLUMN detected_mode TEXT",
        "ALTER TABLE analysis ADD COLUMN mode_confidence REAL",
        "ALTER TABLE analysis ADD COLUMN contact_time REAL",
        "ALTER TABLE analysis ADD COLUMN block_time REAL",
    ),
    # 3: restriction of the analysis to a range of frames; NULL = the whole video
    (
        "ALTER TABLE analysis ADD COLUMN first_frame INTEGER",
        "ALTER TABLE analysis ADD COLUMN end_frame INTEGER",
    ),
    # 4: sessions with their athletes; weight and photo of an athlete. An analysis keeps the type it was
    # recognised as when that was sure, so that few stay "automatic".
    (
        """
    CREATE TABLE session (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        day TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
        """
    CREATE TABLE session_athlete (
        session_id TEXT NOT NULL REFERENCES session (id) ON DELETE CASCADE,
        athlete_id TEXT NOT NULL REFERENCES athlete (id) ON DELETE CASCADE,
        PRIMARY KEY (session_id, athlete_id)
    )
    """,
        "ALTER TABLE analysis ADD COLUMN session_id TEXT REFERENCES session (id) ON DELETE SET NULL",
        "CREATE INDEX analysis_session ON analysis (session_id)",
        "ALTER TABLE athlete ADD COLUMN weight_kg REAL",
        "ALTER TABLE athlete ADD COLUMN photo BLOB",
        # Only where the recognition was sure (ModeSettings.minimum_confidence); the rest stays "not chosen".
        "UPDATE analysis SET mode = detected_mode WHERE mode = 'automatic' AND detected_mode IS NOT NULL"
        " AND mode_confidence >= 0.6",
    ),
    # 5: the top speed for the library table; `LibraryModel.fill_summaries` adds it to earlier analyses
    ("ALTER TABLE analysis ADD COLUMN top_speed REAL",),
    # 6: the weight of the athletes is no longer kept
    ("ALTER TABLE athlete DROP COLUMN weight_kg",),
    # 7: whether the user gave the slow-motion factor; until now only they could give another one than 1
    (
        "ALTER TABLE analysis ADD COLUMN slow_motion_given INTEGER NOT NULL DEFAULT 0",
        "UPDATE analysis SET slow_motion_given = 1 WHERE slow_motion_factor <> 1",
    ),
    # 8: what the accuracy is worked out from; `LibraryModel.fill_summaries` adds it to earlier analyses
    (
        "ALTER TABLE analysis ADD COLUMN frame_rate REAL",
        "ALTER TABLE analysis ADD COLUMN measured_height REAL",
        "ALTER TABLE analysis ADD COLUMN height_spread REAL",
    ),
)
"""Step `n` (1-based) migrates the schema from version `n - 1` to `n`; one SQL statement per entry."""

SCHEMA_VERSION = len(MIGRATIONS)


class AnalysisMode(StrEnum):
    AUTOMATIC = "automatic"
    BLOCK_START = "blockStart"
    TOP_SPEED = "topSpeed"


class AnalysisStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class Athlete:
    """A person whose runs are analysed. Sex and body height feed the segment model and the calibration."""

    id: str
    name: str
    sex: Sex | None
    height_meters: float | None
    notes: str
    created_at: datetime
    photo: bytes | None = None
    """A small encoded image (the app makes it); storage does not look into it."""


@dataclass(frozen=True, slots=True)
class Session:
    """A training session or competition day; its athletes are chosen separately."""

    id: str
    name: str
    day: date
    created_at: datetime


@dataclass(frozen=True, slots=True)
class AnalysisSummary:
    """What the library shows of the results; empty before an analysis with events."""

    detected_mode: AnalysisMode | None = None
    """The mode the events were detected with."""
    mode_confidence: float | None = None
    contact_time: float | None = None
    """Mean ground contact time in seconds."""
    top_speed: float | None = None
    """Metres per second; only with a calibration that can be trusted."""
    frame_rate: float | None = None
    """Frames per real second."""
    measured_height: float | None = None
    """Metres: how tall the athlete comes out on average; only where the body height is not the scale. Kept
    instead of the accuracy, which changes with the height in the profile."""
    height_spread: float | None = None
    """Metres: the standard deviation of that height along the athlete's way."""


_SUMMARY_COLUMNS = (
    "detected_mode = ?, mode_confidence = ?, contact_time = ?, top_speed = ?, frame_rate = ?,"
    " measured_height = ?, height_spread = ?"
)


@dataclass(frozen=True, slots=True)
class AnalysisRecord:
    """One analysed video. Large data (detections, poses) lives in files, see `AnalysisRepository`."""

    id: str
    created_at: datetime
    athlete_id: str | None
    mode: AnalysisMode
    status: AnalysisStatus
    error_message: str | None
    """Message of the last run if it failed."""
    video_path: Path
    video_fingerprint: str
    slow_motion_factor: float
    """How much slower the file plays than reality (1 = real time), as given or found."""
    pipeline_version: int
    """Pipeline version that produced the stored results; 0 = never analysed."""
    quality_score: float | None
    selected_track_id: int | None
    summary: AnalysisSummary = AnalysisSummary()
    frame_range: tuple[int, int] | None = None
    """First frame and end (exclusive) to analyse; `None` for the whole video."""
    session_id: str | None = None
    """`None` for analyses from before there were sessions."""
    slow_motion_given: bool = False
    """Whether the user gave the factor; else the analysis looks for it."""

    @property
    def given_factor(self) -> float | None:
        return self.slow_motion_factor if self.slow_motion_given else None


_IDLE = (AnalysisStatus.PENDING, AnalysisStatus.READY, AnalysisStatus.FAILED)
_RUNNING = (AnalysisStatus.PROCESSING,)
_STATUS_AFTER_ABORT = "status = CASE pipeline_version WHEN 0 THEN ? ELSE ? END"


def _sort_key(name: str) -> str:
    """Name without accents, case-folded, so that "Özil" sorts with "O"."""
    return "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c)).casefold()


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Library:
    """Connection to the library database; migrates it to `SCHEMA_VERSION` on opening.

    Use as a context manager or call `close`. All methods raise `StorageError`. The connection belongs to the
    thread that opened it (the app's main thread); workers report back to it instead of writing themselves.
    """

    def __init__(self, path: Path) -> None:
        self.opened_version = SCHEMA_VERSION
        """The schema version the file had before it was migrated; 0 for a new one."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(path, autocommit=True)
            self._db.execute("PRAGMA foreign_keys = ON")  # ignored inside a transaction, so set it first
            self._db.autocommit = False
            self._db.row_factory = sqlite3.Row
        except (OSError, sqlite3.Error) as e:
            raise DatabaseError(f"cannot open {path}: {e}") from e
        try:
            self._migrate()
        except BaseException:
            self._db.close()
            raise

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Library:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            with self._db:
                yield self._db
        except sqlite3.Error as e:
            raise DatabaseError(str(e)) from e

    def _migrate(self) -> None:
        with self._transaction() as db:
            version: int = db.execute("PRAGMA user_version").fetchone()[0]
            self.opened_version = version
            if version > SCHEMA_VERSION:
                raise UnsupportedSchemaVersionError(
                    f"library version {version}, readable up to {SCHEMA_VERSION}"
                )
            if 0 < version < SCHEMA_VERSION:
                self._back_up(version)
            for step in range(version, SCHEMA_VERSION):
                # Not `executescript`: it commits on its own, so a failed step could leave half a schema.
                for statement in MIGRATIONS[step]:
                    db.execute(statement)
                db.execute(f"PRAGMA user_version = {step + 1}")

    def _back_up(self, version: int) -> None:
        """Copies the library as it is before a migration: older program versions refuse the new one."""
        row = self._db.execute("PRAGMA database_list").fetchone()
        if not row["file"]:
            return  # in memory
        target = Path(row["file"]).with_suffix(f".v{version}.sqlite")
        for number in range(2, 100):  # never replace an older copy: it may be the only one
            if not target.exists():
                break
            target = target.with_name(f"{Path(row['file']).stem}.v{version}-{number}.sqlite")
        try:
            copy = sqlite3.connect(target)
            try:
                self._db.backup(copy)
            finally:
                copy.close()
        except sqlite3.Error as e:
            raise DatabaseError(f"cannot back up the library to {target}: {e}") from e

    # --- Athletes ---------------------------------------------------------------------------------------

    def add_athlete(
        self,
        name: str,
        sex: Sex | None = None,
        height_meters: float | None = None,
        notes: str = "",
        photo: bytes | None = None,
    ) -> Athlete:
        athlete_id = str(uuid.uuid4())
        with self._transaction() as db:
            db.execute(
                "INSERT INTO athlete (id, name, sex, height_meters, notes, created_at, photo)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (athlete_id, name, sex, height_meters, notes, _now(), photo),
            )
        return self.athlete(athlete_id)

    def update_athlete(self, athlete: Athlete) -> None:
        self._change(
            "UPDATE athlete SET name = ?, sex = ?, height_meters = ?, notes = ?, photo = ? WHERE id = ?",
            (
                athlete.name,
                athlete.sex,
                athlete.height_meters,
                athlete.notes,
                athlete.photo,
                athlete.id,
            ),
        )

    def delete_athlete(self, athlete_id: str) -> None:
        """Deletes the athlete; their analyses stay, without athlete."""
        self._change("DELETE FROM athlete WHERE id = ?", (athlete_id,))

    def athlete(self, athlete_id: str) -> Athlete:
        return _athlete(self._one("SELECT * FROM athlete WHERE id = ?", athlete_id))

    def athletes(self) -> list[Athlete]:
        """All athletes, sorted by name (umlauts like their base letter, case ignored)."""
        with self._transaction() as db:
            athletes = [_athlete(r) for r in db.execute("SELECT * FROM athlete")]
        return sorted(athletes, key=lambda a: _sort_key(a.name))

    # --- Sessions ---------------------------------------------------------------------------------------

    def add_session(self, name: str, day: date) -> Session:
        session_id = str(uuid.uuid4())
        with self._transaction() as db:
            db.execute("INSERT INTO session VALUES (?, ?, ?, ?)", (session_id, name, day.isoformat(), _now()))
        return self.session(session_id)

    def update_session(self, session: Session) -> None:
        self._change(
            "UPDATE session SET name = ?, day = ? WHERE id = ?",
            (session.name, session.day.isoformat(), session.id),
        )

    def delete_session(self, session_id: str) -> None:
        """Deletes the session; its analyses stay, without session."""
        self._change("DELETE FROM session WHERE id = ?", (session_id,))

    def session(self, session_id: str) -> Session:
        return _session(self._one("SELECT * FROM session WHERE id = ?", session_id))

    def sessions(self) -> list[Session]:
        """All sessions, the latest day first."""
        with self._transaction() as db:
            rows = db.execute("SELECT * FROM session ORDER BY day DESC, created_at DESC")
            return [_session(r) for r in rows]

    def session_athletes(self, session_id: str) -> list[Athlete]:
        """The athletes of the session, sorted by name."""
        with self._transaction() as db:
            rows = db.execute(
                "SELECT athlete.* FROM athlete JOIN session_athlete ON athlete.id = athlete_id"
                " WHERE session_id = ?",
                (session_id,),
            )
            athletes = [_athlete(r) for r in rows]
        return sorted(athletes, key=lambda a: _sort_key(a.name))

    def add_session_athlete(self, session_id: str, athlete_id: str) -> None:
        with self._transaction() as db:
            db.execute("INSERT OR IGNORE INTO session_athlete VALUES (?, ?)", (session_id, athlete_id))

    def remove_session_athlete(self, session_id: str, athlete_id: str) -> None:
        """Takes the athlete out of the session; their analyses there are not touched."""
        with self._transaction() as db:
            db.execute(
                "DELETE FROM session_athlete WHERE session_id = ? AND athlete_id = ?",
                (session_id, athlete_id),
            )

    # --- Analyses ---------------------------------------------------------------------------------------

    def create_analysis(
        self,
        video_path: Path,
        mode: AnalysisMode,
        slow_motion_factor: float | None = None,
        athlete_id: str | None = None,
        frame_range: tuple[int, int] | None = None,
        session_id: str | None = None,
    ) -> AnalysisRecord:
        """Registers a referenced video as a pending analysis. `slow_motion_factor` `None`: the analysis looks
        for it."""
        analysis_id = str(uuid.uuid4())
        fingerprint = video_fingerprint(video_path)
        with self._transaction() as db:
            db.execute(
                "INSERT INTO analysis (id, created_at, athlete_id, mode, status, video_path,"
                " video_fingerprint, slow_motion_factor, first_frame, end_frame, session_id,"
                " slow_motion_given) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    analysis_id,
                    _now(),
                    athlete_id,
                    mode,
                    AnalysisStatus.PENDING,
                    str(video_path.resolve()),
                    fingerprint,
                    slow_motion_factor or 1.0,
                    *(frame_range or (None, None)),
                    session_id,
                    slow_motion_factor is not None,
                ),
            )
        return self.analysis(analysis_id)

    def analysis(self, analysis_id: str) -> AnalysisRecord:
        return _analysis(self._one("SELECT * FROM analysis WHERE id = ?", analysis_id))

    def analyses(self) -> list[AnalysisRecord]:
        """All analyses, newest first."""
        with self._transaction() as db:
            return [_analysis(r) for r in db.execute("SELECT * FROM analysis ORDER BY created_at DESC")]

    def delete_analysis(self, analysis_id: str) -> None:
        """Deletes the record; its folder is removed by `AnalysisRepository.delete` or at the next start."""
        self._change("DELETE FROM analysis WHERE id = ?", (analysis_id,))

    def set_athlete(self, analysis_id: str, athlete_id: str | None) -> None:
        self._change("UPDATE analysis SET athlete_id = ? WHERE id = ?", (athlete_id, analysis_id))

    def set_mode(
        self, analysis_id: str, mode: AnalysisMode, summary: AnalysisSummary = AnalysisSummary()
    ) -> None:
        """The user's choice of the analysis type with the key figures that go with it."""
        self._change(
            f"UPDATE analysis SET mode = ?, {_SUMMARY_COLUMNS} WHERE id = ?",
            (mode, *astuple(summary), analysis_id),
        )

    def set_slow_motion(self, analysis_id: str, factor: float | None) -> None:
        """The user's choice, for the next run; `None` to have the analysis look for it."""
        self._change(
            "UPDATE analysis SET slow_motion_given = ?, slow_motion_factor ="
            " COALESCE(?, CASE pipeline_version WHEN 0 THEN 1 ELSE slow_motion_factor END) WHERE id = ?",
            (factor is not None, factor, analysis_id),
        )

    def restore_slow_motion(self, analysis_id: str, factor: float, given: bool) -> None:
        """The factor of the stored results, after the run with another one was cancelled."""
        self._change(
            "UPDATE analysis SET slow_motion_factor = ?, slow_motion_given = ? WHERE id = ?",
            (factor, given, analysis_id),
        )

    def set_summary(self, analysis_id: str, summary: AnalysisSummary) -> None:
        """New key figures after the user corrected events."""
        self._change(f"UPDATE analysis SET {_SUMMARY_COLUMNS} WHERE id = ?", (*astuple(summary), analysis_id))

    def relocate_video(self, analysis_id: str, video_path: Path) -> None:
        """Points the analysis to its moved video; raises `FingerprintMismatchError` for a different file."""
        if video_fingerprint(video_path) != self.analysis(analysis_id).video_fingerprint:
            raise FingerprintMismatchError(f"{video_path} is not the video of analysis {analysis_id}")
        self._change(
            "UPDATE analysis SET video_path = ? WHERE id = ?", (str(video_path.resolve()), analysis_id)
        )

    def shorten_video(self, analysis_id: str, video_path: Path, frame_range: tuple[int, int] | None) -> None:
        """Points the analysis to a shorter copy of its video, with the frames to analyse in the copy."""
        self._change(
            "UPDATE analysis SET video_path = ?, video_fingerprint = ?, first_frame = ?, end_frame = ?"
            " WHERE id = ?",
            (
                str(video_path.resolve()),
                video_fingerprint(video_path),
                *(frame_range or (None, None)),
                analysis_id,
            ),
        )

    # --- Status transitions -----------------------------------------------------------------------------

    def start_processing(self, analysis_id: str) -> None:
        """Processing started (also when restarting a failed or outdated analysis)."""
        self._transition(analysis_id, _IDLE, "status = ?, error_message = NULL", AnalysisStatus.PROCESSING)

    def cancel_processing(self, analysis_id: str) -> None:
        """Processing was cancelled and can be started again.

        An analysis that has results from an earlier run is ready again; they are only replaced by a
        successful run.
        """
        self._transition(
            analysis_id, _RUNNING, _STATUS_AFTER_ABORT, AnalysisStatus.PENDING, AnalysisStatus.READY
        )

    def fail(self, analysis_id: str, message: str) -> None:
        """Processing failed; `message` is shown to the user. Earlier results stay usable, as above."""
        self._transition(
            analysis_id,
            _RUNNING,
            f"{_STATUS_AFTER_ABORT}, error_message = ?",
            AnalysisStatus.FAILED,
            AnalysisStatus.READY,
            message,
        )

    def finish_processing(
        self,
        analysis_id: str,
        track_id: int,
        quality_score: float,
        pipeline_version: int,
        summary: AnalysisSummary = AnalysisSummary(),
        slow_motion_factor: float | None = None,
    ) -> None:
        """`slow_motion_factor` as the analysis found it; `None` keeps the one of the import."""
        self._transition(
            analysis_id,
            _RUNNING,
            "status = ?, selected_track_id = ?, quality_score = ?, pipeline_version = ?,"
            f" slow_motion_factor = COALESCE(?, slow_motion_factor), {_SUMMARY_COLUMNS}",
            AnalysisStatus.READY,
            track_id,
            quality_score,
            pipeline_version,
            slow_motion_factor,
            *astuple(summary),
        )

    def select_track(
        self,
        analysis_id: str,
        track_id: int,
        quality_score: float,
        summary: AnalysisSummary = AnalysisSummary(),
        slow_motion_factor: float | None = None,
    ) -> None:
        """The user picked another person as the athlete of a finished analysis; `slow_motion_factor` as in
        `finish_processing`."""
        self._transition(
            analysis_id,
            (AnalysisStatus.READY,),
            "selected_track_id = ?, quality_score = ?,"
            f" slow_motion_factor = COALESCE(?, slow_motion_factor), {_SUMMARY_COLUMNS}",
            track_id,
            quality_score,
            slow_motion_factor,
            *astuple(summary),
        )

    def _transition(
        self, analysis_id: str, allowed: tuple[AnalysisStatus, ...], assignments: str, *values: object
    ) -> None:
        """Updates the analysis if its status is in `allowed`, else raises `InvalidTransitionError`."""
        marks = ", ".join("?" * len(allowed))
        with self._transaction() as db:
            changed = db.execute(
                f"UPDATE analysis SET {assignments} WHERE id = ? AND status IN ({marks})",
                (*values, analysis_id, *allowed),
            ).rowcount
        if changed == 0:
            status = self.analysis(analysis_id).status  # raises RecordNotFoundError for an unknown id
            raise InvalidTransitionError(f"analysis {analysis_id}: not allowed in status {status}")

    # --- Helpers ----------------------------------------------------------------------------------------

    def _change(self, sql: str, parameters: tuple[object, ...]) -> None:
        """Runs an UPDATE or DELETE of one row; the last parameter is the row's id."""
        with self._transaction() as db:
            if db.execute(sql, parameters).rowcount == 0:
                raise RecordNotFoundError(f"no record with id {parameters[-1]}")

    def _one(self, sql: str, record_id: str) -> sqlite3.Row:
        with self._transaction() as db:
            row: sqlite3.Row | None = db.execute(sql, (record_id,)).fetchone()
        if row is None:
            raise RecordNotFoundError(f"no record with id {record_id}")
        return row


def _athlete(r: sqlite3.Row) -> Athlete:
    return Athlete(
        r["id"],
        r["name"],
        Sex(r["sex"]) if r["sex"] is not None else None,
        r["height_meters"],
        r["notes"],
        datetime.fromisoformat(r["created_at"]),
        r["photo"],
    )


def _session(r: sqlite3.Row) -> Session:
    return Session(r["id"], r["name"], date.fromisoformat(r["day"]), datetime.fromisoformat(r["created_at"]))


def _analysis(r: sqlite3.Row) -> AnalysisRecord:
    return AnalysisRecord(
        r["id"],
        datetime.fromisoformat(r["created_at"]),
        r["athlete_id"],
        AnalysisMode(r["mode"]),
        AnalysisStatus(r["status"]),
        r["error_message"],
        Path(r["video_path"]),
        r["video_fingerprint"],
        r["slow_motion_factor"],
        r["pipeline_version"],
        r["quality_score"],
        r["selected_track_id"],
        AnalysisSummary(
            None if r["detected_mode"] is None else AnalysisMode(r["detected_mode"]),
            r["mode_confidence"],
            r["contact_time"],
            r["top_speed"],
            r["frame_rate"],
            r["measured_height"],
            r["height_spread"],
        ),
        None if r["first_frame"] is None else (r["first_frame"], r["end_frame"]),
        r["session_id"],
        bool(r["slow_motion_given"]),
    )
