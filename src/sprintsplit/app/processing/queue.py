"""Analyses the queued videos one after the other in a worker thread.

The worker only runs the pipeline and writes the analysis files. The library (SQLite) belongs to the main
thread, so every status change happens here, in the main thread.
"""

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal

from sprintsplit.app.support.errors import report
from sprintsplit.core.errors import CoreError
from sprintsplit.core.lanes import STANDARD_LANE_WIDTH
from sprintsplit.core.model import PoseCandidate
from sprintsplit.pipeline.autocalibration import load_auto_calibration, read_scene, save_auto_calibration
from sprintsplit.pipeline.errors import AnalysisCancelledError, PipelineError
from sprintsplit.pipeline.pipeline import Pipeline
from sprintsplit.pipeline.progress import CancelToken, PipelineProgress, PipelineStage
from sprintsplit.pipeline.result import (
    MANIFEST,
    AnalysisResult,
    load_calibration,
    load_overrides,
    load_pose_overrides,
    load_result,
    run_mode,
    save_result,
)
from sprintsplit.pipeline.source import DetectionsPoseSource, PoseSource
from sprintsplit.storage.errors import (
    FileMissingError,
    FingerprintMismatchError,
    RecordNotFoundError,
    StorageError,
)
from sprintsplit.storage.library import AnalysisRecord, AnalysisStatus, AnalysisSummary, Library
from sprintsplit.storage.repository import ATHLETE_POSES, AnalysisRepository, video_fingerprint
from sprintsplit.video.errors import VideoError, VideoOpenError

logger = logging.getLogger("sprintsplit.ui")

type SourceFactory = Callable[
    [Path, float | None, tuple[int, int] | None, Sequence[PoseCandidate | None]], PoseSource
]
"""Video path, slow-motion factor (`None`: to be found), range of frames and the athlete of an earlier run
(who keeps their poses) → source; called in the worker thread."""


class _Job(QThread):
    progressed = Signal(str, float)

    def __init__(
        self,
        record: AnalysisRecord,
        make_source: SourceFactory,
        repository: AnalysisRepository,
        lane_width: float,
        body_height: float | None,
    ) -> None:
        super().__init__()
        self._lane_width, self._body_height = lane_width, body_height
        self.analysis_id = record.id
        self.cancel = CancelToken()
        self.result: AnalysisResult | None = None
        self.summary = AnalysisSummary()
        self.error: Exception | None = None
        self.uncalibrated = False
        """Cancelled while calibrating: the results are saved, the calibration is missing."""
        self._record = record
        self._make_source = make_source
        self._repository = repository
        self._percent = -1

    def run(self) -> None:
        try:
            self._check_video()
            mode = run_mode(self._record.mode)
            previous = self._previous_athlete()
            placed = load_pose_overrides(self._repository, self.analysis_id)
            pipeline = Pipeline()
            source = self._source(pipeline, previous or ())
            # The joints placed by hand go with the athlete they were placed on, if found again.
            result = pipeline.analyze(
                source,
                previous,
                self._report,
                self.cancel,
                mode=mode,
                pose_overrides=placed if previous is not None else None,
            )
            self.cancel.check()
            # Corrections belong to the athlete: if that person was not found again, they are discarded.
            if previous is not None:
                lost = pipeline.matching_track(previous, result.detections) != result.athlete.track_id
            else:  # no earlier run, or its athlete is unreadable: then the library knows the track
                earlier = self._record.selected_track_id
                lost = earlier is not None and earlier != result.athlete.track_id
            if lost:
                logger.warning("Athlete of %s not found again, corrections discarded", self.analysis_id)
            if previous is None and not lost and placed.corrections:
                result = pipeline.recompute(
                    result, PipelineStage.POST_PROCESS, cancel=self.cancel, pose_overrides=placed
                )
                self.cancel.check()
            save_result(self._repository, self.analysis_id, result, reset_overrides=lost)
            self._calibrate(pipeline, result)
            overrides = load_overrides(self._repository, self.analysis_id)  # as saved with the result
            self.summary = result.summary(overrides, load_calibration(self._repository, self.analysis_id))
            self.result = result
        except Exception as e:  # handed to the main thread, which logs it and marks the analysis
            logger.debug("Analysis %s stopped", self.analysis_id, exc_info=True)
            self.error = e

    def _calibrate(self, pipeline: Pipeline, result: AnalysisResult) -> None:
        """Stage `calibrate`: cones, lane lines and body height; the analysis is of use without a calibration
        too, so cancelling it keeps the results that are saved already, with the previous calibration."""
        try:
            previous = load_auto_calibration(self._repository, self.analysis_id)
            scene = read_scene(
                self._record.video_path,
                result,
                self._lane_width,
                self._body_height,
                previous,
                self._report,
                self.cancel,
            )
            found = pipeline.calibrate(result, scene, self._report, self.cancel)
            save_auto_calibration(self._repository, self.analysis_id, found, replace_any=previous is not None)
        except AnalysisCancelledError:
            self.uncalibrated = True
        except (CoreError, PipelineError, StorageError, VideoError) as e:
            logger.warning("Automatic calibration of %s failed: %s", self.analysis_id, e)
        except Exception:  # the results are saved already: they stay of use without a calibration
            logger.exception("Automatic calibration of %s failed unexpectedly", self.analysis_id)

    def _check_video(self) -> None:
        """The results must belong to the imported video, not to whatever is at its path now."""
        path = self._record.video_path
        if not path.is_file():
            raise VideoOpenError(f"{path} does not exist")
        if video_fingerprint(path) != self._record.video_fingerprint:
            raise FingerprintMismatchError(f"{path} changed since the import")

    def _source(self, pipeline: Pipeline, previous: Sequence[PoseCandidate | None]) -> PoseSource:
        """The detections of an earlier run if pose detection would find them again, else the video."""
        record = self._record
        try:
            stored = load_result(self._repository, self.analysis_id)
        except FileMissingError:
            stored = None
        except StorageError as e:  # damaged old results must not prevent computing new ones
            logger.warning("Earlier detections of %s unknown: %s", self.analysis_id, e)
            stored = None
        if (
            stored is not None
            and pipeline.detections_current(stored)
            and stored.detections.failed_frames == 0  # a new run may succeed where one failed
            and stored.detections.analysed_range == record.frame_range
        ):
            logger.info("Analysis %s reuses its detections", self.analysis_id)
            given = record.given_factor
            detections = stored.detections.sped_up((given or 1) / stored.manifest.slow_motion_factor)
            return DetectionsPoseSource(detections, stored.manifest.video, given)
        return self._make_source(record.video_path, record.given_factor, record.frame_range, previous)

    def _previous_athlete(self) -> list[PoseCandidate | None] | None:
        """The athlete of the earlier results, so that a choice made by hand stays."""
        if self._record.pipeline_version == 0:
            return None
        try:
            athlete = self._repository.load(ATHLETE_POSES, self.analysis_id)
        except StorageError as e:  # damaged old results must not prevent computing new ones
            logger.warning("Earlier athlete of %s unknown: %s", self.analysis_id, e)
            return None
        return [frame.pose for frame in athlete.raw]

    def _report(self, progress: PipelineProgress) -> None:
        percent = int(100 * progress.overall)
        if percent != self._percent:
            self._percent = percent
            self.progressed.emit(self.analysis_id, progress.overall)


class ProcessingQueue(QObject):
    changed = Signal()
    """An analysis was queued, started or finished."""
    progressed = Signal(str, float)
    """Analysis id and overall progress 0..1."""

    def __init__(
        self,
        library: Library,
        repository: AnalysisRepository,
        make_source: SourceFactory,
        lane_width: Callable[[], float] = lambda: STANDARD_LANE_WIDTH,
    ) -> None:
        super().__init__()
        self._lane_width = lane_width
        self._library = library
        self._repository = repository
        self._make_source = make_source
        self._waiting: list[str] = []
        self._job: _Job | None = None
        self.progress: dict[str, float] = {}
        """Progress of the running analysis."""

    def is_active(self, analysis_id: str) -> bool:
        """Queued or running."""
        return analysis_id in self._waiting or analysis_id in self.progress

    @property
    def busy(self) -> bool:
        return self._job is not None

    @property
    def waiting(self) -> int:
        """How many are queued behind the running one."""
        return len(self._waiting)

    def enqueue(self, analysis_id: str) -> None:
        """Analyses the video from scratch (also to restart a failed or outdated analysis).

        Queued analyses are `processing` in the library, so the queue survives a restart of the program.
        """
        if self.is_active(analysis_id):
            return
        try:
            self._library.start_processing(analysis_id)
        except StorageError as e:  # e.g. deleted in the meantime
            report(e, f"Queuing analysis {analysis_id}")
        else:
            self._waiting.append(analysis_id)
            self._start_next()
        self.changed.emit()

    def cancel(self, analysis_id: str) -> None:
        if analysis_id in self._waiting:
            self._waiting.remove(analysis_id)
            try:
                self._library.cancel_processing(analysis_id)
                self._restore_slow_motion(analysis_id)
            except RecordNotFoundError:
                pass  # deleted: nothing left to update
            except StorageError as e:
                report(e, f"Cancelling analysis {analysis_id}")
            self.changed.emit()
        elif self._job is not None and self._job.analysis_id == analysis_id:
            self._job.cancel.cancel()

    def resume(self) -> None:
        """At start-up: queues what was waiting or running when the program ended."""
        for record in reversed(self._library.analyses()):
            if record.status is AnalysisStatus.PROCESSING and not self.is_active(record.id):
                self._waiting.append(record.id)
        self._start_next()

    def shutdown(self) -> None:
        """Stops the worker and waits for it; call before closing the library.

        Unfinished analyses stay `processing` and are resumed at the next start.
        """
        self._waiting.clear()
        if self._job is not None:
            job = self._job
            job.cancel.cancel()
            job.wait()
            if job.uncalibrated or isinstance(job.error, AnalysisCancelledError):
                self._job, self.progress = None, {}
                if all(r.id != job.analysis_id for r in self._library.analyses()):
                    self._delete_files(job.analysis_id)  # deleted while it ran, as in `_finish`
            else:  # it finished or failed just before
                self._finish(job)

    def _start_next(self) -> None:
        while self._job is None and self._waiting:
            analysis_id = self._waiting.pop(0)
            try:
                record = self._library.analysis(analysis_id)
            except StorageError as e:  # e.g. deleted in the meantime
                report(e, f"Starting analysis {analysis_id}")
                continue
            job = _Job(record, self._make_source, self._repository, self._lane_width(), self._height(record))
            job.progressed.connect(self._on_progress, Qt.ConnectionType.QueuedConnection)
            job.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
            self._job = job
            self.progress = {analysis_id: 0.0}
            job.start()

    def _height(self, record: AnalysisRecord) -> float | None:
        """The athlete's height from the profile, metres."""
        if record.athlete_id is None:
            return None
        try:
            return self._library.athlete(record.athlete_id).height_meters
        except StorageError as e:
            report(e, f"Reading the athlete of {record.id}")
            return None

    def _on_progress(self, analysis_id: str, fraction: float) -> None:
        if analysis_id in self.progress:
            self.progress[analysis_id] = fraction
            self.progressed.emit(analysis_id, fraction)

    def _on_finished(self) -> None:
        job = self._job
        if job is not None and job.isFinished():
            self._finish(job)
            self._start_next()
            self.changed.emit()

    def _finish(self, job: _Job) -> None:
        job.wait()  # `finished` is emitted by the thread itself: it must have ended before it is released
        self._job = None
        self.progress = {}
        analysis_id = job.analysis_id
        try:
            if job.result is not None:
                athlete = job.result.athlete
                self._library.finish_processing(
                    analysis_id,
                    athlete.track_id,
                    athlete.quality.score,
                    job.result.manifest.pipeline_version,
                    job.summary,
                    job.result.manifest.slow_motion_factor,
                )
            elif isinstance(job.error, AnalysisCancelledError) or job.error is None:
                self._library.cancel_processing(analysis_id)
                self._restore_slow_motion(analysis_id)
            else:
                message = report(job.error, f"Analysis {analysis_id}").message
                self._library.fail(analysis_id, message)  # a factor just chosen stays for the next try
        except RecordNotFoundError:
            # Deleted while it ran: the worker may have written files after the deletion.
            self._delete_files(analysis_id)
        except StorageError as e:
            report(e, f"Saving the outcome of analysis {analysis_id}")

    def _restore_slow_motion(self, analysis_id: str) -> None:
        """The results of an earlier run stay after cancelling, so their factor stays too."""
        if self._library.analysis(analysis_id).pipeline_version == 0:
            return
        manifest = self._repository.load(MANIFEST, analysis_id)
        self._library.restore_slow_motion(
            analysis_id, manifest.slow_motion_factor, manifest.slow_motion_given
        )

    def _delete_files(self, analysis_id: str) -> None:
        try:
            self._repository.delete(analysis_id)
        except StorageError as e:  # finished at the next start
            report(e, f"Deleting files of analysis {analysis_id}")
