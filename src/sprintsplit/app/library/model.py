"""State and actions of the library screen, without widgets."""

import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from sprintsplit.app.processing.queue import ProcessingQueue
from sprintsplit.app.support.errors import UserFacingError, busy, report
from sprintsplit.app.support.formatting import MeasurementFormatting, day_text
from sprintsplit.app.support.texts import (
    ISSUE_TEXTS,
    MODE_NAMES,
    SLOW_MOTION_HINT,
    STATUS_NAMES,
    VARIABLE_RATE_HINT,
    QualityLevel,
)
from sprintsplit.core.autocalibration import CalibrationMethod
from sprintsplit.core.errors import CoreError
from sprintsplit.core.heightcheck import accuracy_percent, height_error
from sprintsplit.core.kinematics import Sex
from sprintsplit.core.lanes import STANDARD_LANE_WIDTH
from sprintsplit.core.language import tr
from sprintsplit.core.quality import QualityIssue, frame_rate_issue
from sprintsplit.pipeline.autocalibration import load_auto_calibration, recalibrate, save_auto_calibration
from sprintsplit.pipeline.pipeline import Pipeline
from sprintsplit.pipeline.progress import PipelineStage
from sprintsplit.pipeline.result import (
    discard_body_calibration,
    load_calibration,
    load_overrides,
    load_pose_overrides,
    load_result,
    run_mode,
    save_result,
)
from sprintsplit.pipeline.tables import Dialect, export_analysis
from sprintsplit.pipeline.versions import PIPELINE_VERSION
from sprintsplit.storage.errors import FingerprintMismatchError, StorageError
from sprintsplit.storage.library import (
    AnalysisMode,
    AnalysisRecord,
    AnalysisStatus,
    AnalysisSummary,
    Athlete,
    Library,
    Session,
)
from sprintsplit.storage.repository import ATHLETE_POSES, AnalysisRepository, video_fingerprint
from sprintsplit.video.errors import VideoError
from sprintsplit.video.metadata import VideoMetadata
from sprintsplit.video.trim import trim_video

VIDEO_SUFFIXES = frozenset({".mov", ".mp4", ".m4v", ".avi", ".mkv", ".mts", ".m2ts", ".webm"})


@dataclass(frozen=True)
class Filter:
    """`None` does not filter."""

    athlete_id: str | None = None
    mode: AnalysisMode | None = None
    status: AnalysisStatus | None = None
    quality: QualityLevel | None = None
    session_id: str | None = None
    without_session: bool = False
    """Only analyses from before there were sessions."""
    nothing: bool = False


@dataclass(frozen=True)
class ImportCandidate:
    """A video chosen for import and what its metadata says about it."""

    path: Path
    video: VideoMetadata | None
    """`None` if the file cannot be used; `error` then says why."""
    error: str = ""

    @property
    def usable(self) -> bool:
        return self.video is not None

    @property
    def summary(self) -> str:
        video = self.video
        if video is None:
            return ""
        rate = MeasurementFormatting.frame_rate(video.mean_frame_rate)
        duration = MeasurementFormatting.time(video.duration)
        return f"{video.upright_width} × {video.upright_height}, {rate}, {duration}"

    def hints(self, slow_motion_factor: float | None = None) -> list[str]:
        """`slow_motion_factor` `None`: the analysis looks for it."""
        video = self.video
        if video is None:
            return [self.error]
        issue = frame_rate_issue(video.mean_frame_rate * (slow_motion_factor or 1))
        hints = [] if issue is None else [str(ISSUE_TEXTS[issue])]
        if issue is QualityIssue.FRAME_RATE_TOO_LOW and slow_motion_factor is None:
            hints.append(str(SLOW_MOTION_HINT))
        if video.is_variable_frame_rate:
            hints.append(str(VARIABLE_RATE_HINT))
        return hints


def best_sprint(records: Iterable[AnalysisRecord]) -> tuple[float | None, float | None]:
    """Highest top speed and shortest contact time of the VMax analyses."""
    sprints = [r.summary for r in records if r.mode is AnalysisMode.TOP_SPEED]
    speeds = [s.top_speed for s in sprints if s.top_speed is not None]
    contacts = [s.contact_time for s in sprints if s.contact_time is not None]
    return max(speeds, default=None), min(contacts, default=None)


def inspect_video(path: Path) -> ImportCandidate:
    try:
        return ImportCandidate(path, VideoMetadata.read(path))
    except VideoError as e:
        return ImportCandidate(path, None, report(e, f"Inspecting {path}").message)


def parse_height(centimeters: str) -> float | None:
    """Body height in metres from the input in centimetres; empty → `None`."""
    text = centimeters.strip().replace(",", ".")
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not 50 <= value <= 250:
        raise UserFacingError(
            tr(
                "Bitte eine Körpergröße zwischen 50 und 250 cm angeben.",
                "Please enter a body height between 50 and 250 cm.",
            )
        )
    return value / 100


class LibraryModel(QObject):
    """Athletes and analyses. Failing actions raise `UserFacingError`."""

    changed = Signal()
    exported = Signal(list, list)
    """Folders written and messages about the analyses that were not."""

    def __init__(self, library: Library, repository: AnalysisRepository, queue: ProcessingQueue) -> None:
        super().__init__()
        self.library = library
        self.repository = repository
        self.queue = queue
        self.exporting = False
        """One export at a time: two into one folder would get in each other's way."""
        queue.changed.connect(self.changed)
        self.exported.connect(self._export_done)  # before any view: they ask `exporting`

    # --- Athletes ---------------------------------------------------------------------------------------

    def athletes(self) -> list[Athlete]:
        return self.library.athletes()

    def save_athlete(
        self,
        athlete_id: str | None,
        name: str,
        sex: Sex | None,
        height_cm: str,
        notes: str,
        photo: bytes | None,
    ) -> str:
        """Creates (`athlete_id` `None`) or changes an athlete and returns their id."""
        name = name.strip()
        if not name:
            raise UserFacingError(tr("Bitte einen Namen angeben.", "Please enter a name."))
        if any(a.id != athlete_id and a.name.casefold() == name.casefold() for a in self.athletes()):
            raise UserFacingError(
                tr(
                    "Es gibt bereits einen Athleten mit diesem Namen.",
                    "There is already an athlete with this name.",
                )
            )
        height = parse_height(height_cm)
        try:
            if athlete_id is None:
                athlete_id = self.library.add_athlete(name, sex, height, notes.strip(), photo).id
            else:
                old = self.library.athlete(athlete_id)
                self.library.update_athlete(
                    replace(
                        old,
                        name=name,
                        sex=sex,
                        height_meters=height,
                        notes=notes.strip(),
                        photo=photo,
                    )
                )
        except StorageError as e:
            raise report(e, "Saving an athlete") from e
        self.changed.emit()
        return athlete_id

    def delete_athlete(self, athlete_id: str) -> None:
        """The athlete's analyses stay, without athlete."""
        try:
            self.library.delete_athlete(athlete_id)
        except StorageError as e:
            raise report(e, "Deleting an athlete") from e
        self.changed.emit()

    # --- Sessions ---------------------------------------------------------------------------------------

    def sessions(self) -> list[Session]:
        return self.library.sessions()

    def session(self, session_id: str) -> Session:
        try:
            return self.library.session(session_id)
        except StorageError as e:
            raise report(e, f"Reading session {session_id}") from e

    def new_session(self, day: date) -> str:
        """Creates a session named after `day` ("10.12.2026", then "10.12.2026 (2)" …) and returns its id."""
        base = day_text(day)
        taken = {s.name for s in self.sessions()}
        name = next(
            n for i in range(1, len(taken) + 2) if (n := base if i == 1 else f"{base} ({i})") not in taken
        )
        return self.save_session(None, name, day)

    def save_session(self, session_id: str | None, name: str, day: date) -> str:
        """Creates (`session_id` `None`) or changes a session and returns its id."""
        name = name.strip()
        if not name:
            raise UserFacingError(
                tr("Bitte einen Namen für die Session angeben.", "Please enter a name for the session.")
            )
        try:
            if session_id is None:
                session_id = self.library.add_session(name, day).id
            else:
                self.library.update_session(replace(self.session(session_id), name=name, day=day))
        except StorageError as e:
            raise report(e, "Saving a session") from e
        self.changed.emit()
        return session_id

    def delete_session(self, session_id: str) -> None:
        """The analyses of the session stay, listed under those without session."""
        try:
            self.library.delete_session(session_id)
        except StorageError as e:
            raise report(e, "Deleting a session") from e
        self.changed.emit()

    def session_athletes(self, session_id: str) -> list[Athlete]:
        return self.library.session_athletes(session_id)

    def add_session_athletes(self, session_id: str, athlete_ids: Iterable[str]) -> None:
        try:
            for athlete_id in athlete_ids:
                self.library.add_session_athlete(session_id, athlete_id)
        except StorageError as e:
            raise report(e, "Adding athletes to a session") from e
        self.changed.emit()

    def remove_session_athlete(self, session_id: str, athlete_id: str) -> None:
        """Refused while the athlete has analyses in the session: they would belong to nobody there."""
        if any(r.athlete_id == athlete_id for r in self.analyses(Filter(session_id=session_id))):
            raise UserFacingError(
                tr(
                    "Der Athlet hat Analysen in dieser Session. Bitte sie zuerst löschen oder neu zuordnen.",
                    "The athlete has analyses in this session. Please delete or reassign them first.",
                )
            )
        try:
            self.library.remove_session_athlete(session_id, athlete_id)
        except StorageError as e:
            raise report(e, "Removing an athlete from a session") from e
        self.changed.emit()

    # --- Analyses ---------------------------------------------------------------------------------------

    def analyses(self, filter_: Filter | None = None) -> list[AnalysisRecord]:
        f = filter_ or Filter()
        if f.nothing:
            return []
        return [
            r
            for r in self.library.analyses()
            if (f.athlete_id is None or r.athlete_id == f.athlete_id)
            and (f.session_id is None or r.session_id == f.session_id)
            and not (f.without_session and r.session_id is not None)
            and (f.mode is None or r.mode is f.mode)
            and (f.status is None or r.status is f.status)
            and (
                f.quality is None
                or (r.quality_score is not None and QualityLevel.of(r.quality_score) is f.quality)
            )
        ]

    def status_text(self, record: AnalysisRecord) -> str:
        if record.id in self.queue.progress:
            return tr(
                f"Berechnung {MeasurementFormatting.percent(self.queue.progress[record.id])}",
                f"Calculating {MeasurementFormatting.percent(self.queue.progress[record.id])}",
            )
        if self.queue.is_active(record.id):
            return tr("In der Warteschlange", "Queued")
        if record.status is AnalysisStatus.READY and record.error_message:
            return tr("Fertig (Neuberechnung fehlgeschlagen)", "Done (recalculation failed)")
        if self.is_outdated(record):
            return tr("Fertig (veraltet)", "Done (outdated)")
        return str(STATUS_NAMES[record.status])

    def is_outdated(self, record: AnalysisRecord) -> bool:
        return record.status is AnalysisStatus.READY and record.pipeline_version < PIPELINE_VERSION

    def import_videos(
        self,
        paths: Sequence[Path],
        athlete_id: str | None,
        mode: AnalysisMode,
        slow_motion_factor: float | None,
        frame_ranges: Mapping[Path, tuple[int, int]] | None = None,
        session_id: str | None = None,
    ) -> list[str]:
        """Creates one analysis per video and returns their ids; "Analyse starten" queues them. Videos are
        referenced, never moved; of a video trimmed (`frame_ranges`) the analysis keeps a shorter copy in its
        folder instead, and the original stays as it is.

        Videos that fail are skipped; the others are imported, then `UserFacingError` names the failed ones.
        """
        failed, created = [], []
        for path in paths:
            try:
                record = self.library.create_analysis(
                    path, mode, slow_motion_factor, athlete_id, None, session_id
                )
            except StorageError as e:
                failed.append(f"{path.name}: {report(e, f'Importing {path}').message}")
                continue
            if (frame_range := (frame_ranges or {}).get(path)) is not None:
                try:
                    self._shorten(record.id, path, frame_range)
                except (StorageError, VideoError, OSError) as e:
                    failed.append(f"{path.name}: {report(e, f'Trimming {path}').message}")
                    self.delete([record.id])
                    continue
            created.append(record.id)
        self.changed.emit()
        if failed:
            raise UserFacingError("\n".join(failed))
        return created

    def _shorten(self, analysis_id: str, path: Path, frame_range: tuple[int, int]) -> None:
        copy = self.repository.directory(analysis_id) / f"{path.stem}.mov"
        copy.parent.mkdir(parents=True, exist_ok=True)
        self.library.shorten_video(analysis_id, copy, trim_video(path, copy, *frame_range))

    def can_trim(self, record: AnalysisRecord) -> bool:
        """Results belong to the video they were computed from, so only one without any can be trimmed."""
        return (
            record.pipeline_version == 0
            and not self.queue.is_active(record.id)
            and record.video_path.is_file()
        )

    def trim(self, analysis_id: str, frame_range: tuple[int, int] | None) -> None:
        """Shortens a video that is in the library already, e.g. one from AirDrop, as `import_videos` does;
        `None` keeps all of it. What was cut off before does not come back."""
        try:
            record = self.library.analysis(analysis_id)
            if not self.can_trim(record):
                raise busy()
            if frame_range == record.frame_range:
                return
            path = record.video_path
            if video_fingerprint(path) != record.video_fingerprint:
                raise FingerprintMismatchError(f"{path} changed since the import")
            if frame_range is None:  # all of an earlier copy, with the frames around the part chosen then
                self.library.shorten_video(analysis_id, path, None)
            else:
                self._shorten(analysis_id, path, frame_range)
        except (StorageError, VideoError, OSError) as e:
            raise report(e, f"Trimming the video of {analysis_id}") from e
        self.changed.emit()

    def quality_notes(self, analysis_id: str) -> list[str]:
        """The warnings about the recording of a finished analysis."""
        if self.library.analysis(analysis_id).status is not AnalysisStatus.READY:
            return []
        try:
            athlete = self.repository.load(ATHLETE_POSES, analysis_id)
        except StorageError as e:
            return [report(e, f"Reading analysis {analysis_id}").message]
        return [str(ISSUE_TEXTS[issue]) for issue in athlete.quality.issues]

    @staticmethod
    def accuracy(record: AnalysisRecord, body_height: float | None) -> int | None:
        """In percent, by the frame rate and how close the athlete comes out to the `body_height` of their
        profile; `None` where one of them is not known."""
        s = record.summary
        if not body_height or not s.frame_rate or s.measured_height is None or s.height_spread is None:
            return None
        return accuracy_percent(s.frame_rate, height_error(s.measured_height, s.height_spread, body_height))

    def mode_text(self, record: AnalysisRecord) -> str:
        return str(MODE_NAMES[record.mode])

    def set_mode(self, analysis_id: str, mode: AnalysisMode) -> None:
        """The chosen type wins over the recognised one. Finished analyses get their keyframes again from
        the stored poses; outdated ones with their next full run, until then without key figures."""
        if self.queue.is_active(analysis_id):
            raise busy()
        try:
            record = self.library.analysis(analysis_id)
            summary = AnalysisSummary()  # key figures of another type must not stay
            if record.status is AnalysisStatus.READY and not self.is_outdated(record):
                result = load_result(self.repository, analysis_id).requesting(run_mode(mode))
                updated = Pipeline(result.manifest.configuration).recompute(
                    result,
                    PipelineStage.DETECT_EVENTS,
                    pose_overrides=load_pose_overrides(self.repository, analysis_id),
                )
                save_result(self.repository, analysis_id, updated, PipelineStage.DETECT_EVENTS)
                summary = updated.summary(
                    load_overrides(self.repository, analysis_id),
                    load_calibration(self.repository, analysis_id),
                )
            self.library.set_mode(analysis_id, mode, summary)
        except (CoreError, StorageError) as e:
            raise report(e, f"Changing the type of analysis {analysis_id}") from e
        self.changed.emit()

    def set_slow_motion(self, analysis_id: str, factor: float | None) -> None:
        """How much slower than reality the video runs, `None` to have the analysis find it. What was analysed
        before is computed again, from its stored poses."""
        if self.queue.is_active(analysis_id):
            raise busy()
        try:
            self.library.set_slow_motion(analysis_id, factor)
            started = self.library.analysis(analysis_id).status is not AnalysisStatus.PENDING
        except StorageError as e:
            raise report(e, f"Changing the slow motion of analysis {analysis_id}") from e
        if started:
            self.queue.enqueue(analysis_id)
        self.changed.emit()

    def fill_summaries(self) -> None:
        """Once, after the library learned to store more of them: from the saved results, nothing is analysed
        anew."""
        for record in self.analyses(Filter(status=AnalysisStatus.READY)):
            try:
                found = load_result(self.repository, record.id, people=False).summary(
                    load_overrides(self.repository, record.id), load_calibration(self.repository, record.id)
                )
                # What is there stays as the version that computed it left it.
                summary = replace(
                    record.summary,
                    top_speed=found.top_speed
                    if record.summary.top_speed is None
                    else record.summary.top_speed,
                    frame_rate=found.frame_rate,
                    measured_height=found.measured_height,
                    height_spread=found.height_spread,
                )
                self.library.set_summary(record.id, summary)
            except (CoreError, StorageError) as e:  # the table shows a dash until it is computed again
                report(e, f"Reading the key figures of {record.id}")

    def set_athlete(self, analysis_ids: Sequence[str], athlete_id: str | None) -> None:
        """Says whose runs these are, also after the analysis; the athlete joins their sessions."""
        if any(i in self.queue.progress for i in analysis_ids):  # calibrating with the height it began with
            raise busy()
        try:
            height = None if athlete_id is None else self.library.athlete(athlete_id).height_meters
            for analysis_id in analysis_ids:
                record = self.library.analysis(analysis_id)
                if record.athlete_id == athlete_id:
                    continue
                discard_body_calibration(self.repository, analysis_id)
                self.library.set_athlete(analysis_id, athlete_id)
                if record.session_id is not None and athlete_id is not None:
                    self.library.add_session_athlete(record.session_id, athlete_id)
                if record.status is AnalysisStatus.READY and not self.is_outdated(record):
                    self._calibrate_by_height(analysis_id, height)
        except StorageError as e:
            raise report(e, "Assigning an athlete") from e
        finally:
            self.changed.emit()

    def _calibrate_by_height(self, analysis_id: str, height: float | None) -> None:
        """As if the athlete had been known when the video was analysed. Only where the cones do not tell the
        camera: there the body height counts."""
        try:
            before = load_auto_calibration(self.repository, analysis_id)
            if before is None or before.method in (
                CalibrationMethod.CONES,
                CalibrationMethod.CONES_AND_LANES,
            ):
                return
            result = load_result(self.repository, analysis_id)
            recorded = None if before.calibration is None else before.calibration.recorded
            found = recalibrate(
                result, before.features, before.lane_width or STANDARD_LANE_WIDTH, recorded, height
            )
            save_auto_calibration(self.repository, analysis_id, found)
            overrides = load_overrides(self.repository, analysis_id)
            self.library.set_summary(analysis_id, result.summary(overrides, found.calibration))
        except (CoreError, StorageError) as e:  # assigned all the same; "Neu berechnen" calibrates too
            report(e, f"Calibrating {analysis_id} for another athlete")

    def relocate(self, analysis_id: str, path: Path) -> None:
        try:
            self.library.relocate_video(analysis_id, path)
        except StorageError as e:
            raise report(e, f"Relocating the video of {analysis_id}") from e
        self.changed.emit()

    def export(self, analysis_ids: Iterable[str], target: Path, dialect: Dialect) -> None:
        """CSV and JSON of each finished analysis into its own subfolder of `target`, in a worker thread;
        `exported` reports the folders written and what could not be exported."""
        jobs: list[tuple[str, Path, float | None]] = []
        failed: list[str] = []
        for analysis_id in analysis_ids:
            try:
                record = self.library.analysis(analysis_id)
                athlete = self.library.athlete(record.athlete_id) if record.athlete_id else None
            except StorageError as e:
                failed.append(f"{analysis_id[:8]}: {report(e, f'Exporting analysis {analysis_id}').message}")
                continue
            if record.status is not AnalysisStatus.READY or self.queue.is_active(analysis_id):
                failed.append(
                    tr(
                        f"{record.video_path.name}: Noch nicht fertig berechnet.",
                        f"{record.video_path.name}: Not calculated yet.",
                    )
                )
                continue
            height = None if athlete is None else athlete.height_meters
            jobs.append((record.video_path.name, self.repository.directory(analysis_id), height))

        def run() -> None:  # reads and writes files only: the library stays with the UI thread
            written = []
            for video, analysis, height in jobs:
                folder = target / f"{Path(video).stem}-{analysis.name[:8]}"
                try:
                    export_analysis(analysis, folder, dialect, height)
                except Exception as e:  # noqa: BLE001, reported: without an answer nothing could be exported again
                    failed.append(f"{video}: {report(e, f'Exporting {analysis}').message}")
                    continue
                written.append(folder)
            self.exported.emit(written, failed)

        self.exporting = True
        self.changed.emit()
        threading.Thread(target=run, name="export").start()  # not a daemon: quitting waits for the files

    def _export_done(self) -> None:
        self.exporting = False

    def delete(self, analysis_ids: Iterable[str]) -> None:
        """Deletes the records first, then their files; the videos stay."""
        try:
            for analysis_id in analysis_ids:
                self.library.delete_analysis(analysis_id)
                self.queue.cancel(analysis_id)
                try:
                    self.repository.delete(analysis_id)
                except StorageError as e:  # finished at the next start
                    report(e, f"Deleting files of analysis {analysis_id}")
        except StorageError as e:
            raise report(e, "Deleting analyses") from e
        finally:
            self.changed.emit()
