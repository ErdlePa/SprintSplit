"""Orders the stages, reports progress, honours cancellation and decides what a changed input requires.

The stages themselves are pure functions in `core`.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager

from sprintsplit.core.athlete import AthletePoses
from sprintsplit.core.autocalibration import AutoCalibration
from sprintsplit.core.configuration import AnalysisConfiguration
from sprintsplit.core.following import AthleteSelection
from sprintsplit.core.model import PoseCandidate
from sprintsplit.core.modes import ModeEstimate, RunMode, classify, detect_events
from sprintsplit.core.processing import PoseOverrides
from sprintsplit.core.slowmotion import slow_motion_factor
from sprintsplit.core.tracking import RawDetections
from sprintsplit.pipeline.autocalibration import SEARCH_SHARE, CalibrationScene, auto_calibrate
from sprintsplit.pipeline.errors import PipelineError
from sprintsplit.pipeline.progress import CancelToken, PipelineProgress, PipelineStage, ProgressCallback
from sprintsplit.pipeline.result import AnalysisManifest, AnalysisResult
from sprintsplit.pipeline.source import PoseSource
from sprintsplit.pipeline.versions import PIPELINE_VERSION, STAGE_VERSIONS, stage_versions

logger = logging.getLogger("sprintsplit.pipeline")


class Pipeline:
    """Runs the analysis stages with one configuration."""

    def __init__(self, configuration: AnalysisConfiguration | None = None) -> None:
        self.configuration = configuration or AnalysisConfiguration()

    def analyze(
        self,
        source: PoseSource,
        previous_athlete: Sequence[PoseCandidate | None] | None = None,
        progress: ProgressCallback | None = None,
        cancel: CancelToken | None = None,
        *,
        mode: RunMode | None = None,
        pose_overrides: PoseOverrides | None = None,
    ) -> AnalysisResult:
        """Runs all stages but `calibrate`. `mode` is the user's choice; `None` recognises it.

        The athlete is the person of `previous_athlete` (raw poses per frame of an earlier run of the same
        video) if given and found again, otherwise selected automatically. The user's `pose_overrides` of
        that athlete are applied only if they are found again.

        A video that turns out to be saved in slow motion is analysed in real time (`core.slowmotion`), unless
        the source has a factor already, be it 1.

        Raises the source's errors, `NoPersonDetectedError` or `AnalysisCancelledError`.
        """
        cancel = cancel or CancelToken()
        with _stage(PipelineStage.EXTRACT_POSES, progress, cancel):
            extraction = source.extract_poses(
                lambda f: _report(progress, PipelineStage.EXTRACT_POSES, f), cancel
            )

        def follow(detections: RawDetections, progress: ProgressCallback | None) -> AthletePoses:
            track_id, start = None, None
            if previous_athlete is not None:
                track_id, start = self._matching(previous_athlete, detections)
            kept = pose_overrides if track_id is not None else None
            return self._athlete_stages(detections, None, track_id, progress, cancel, kept, start)

        detections, given = extraction.detections, extraction.slow_motion_factor
        if given is None:
            detections, factor, athlete = _in_real_time(detections, 1, progress, follow)
        else:
            factor, athlete = given, follow(detections, progress)
        manifest = AnalysisManifest(
            PIPELINE_VERSION,
            self.configuration,
            extraction.video,
            factor,
            requested_mode=mode,
            stage_versions=dict(STAGE_VERSIONS),
            slow_motion_given=given is not None,
        )
        return self._detect_events(AnalysisResult(manifest, detections, athlete), progress, cancel)

    def detections_current(self, previous: AnalysisResult) -> bool:
        """Whether pose detection would find what `previous` stores: then it need not run again."""
        stage = PipelineStage.EXTRACT_POSES
        return (
            stage_versions(previous.manifest)[stage] == STAGE_VERSIONS[stage]
            and previous.manifest.configuration.detection == self.configuration.detection
        )

    def stages_to_rerun(
        self, previous: AnalysisResult, track_id: int | None = None
    ) -> tuple[PipelineStage, ...]:
        """The stages that must run to bring `previous` up to date, in their order; empty if it already is.

        Pose detection never runs again (see `detections_current`). `track_id` `None` keeps the previous
        athlete.
        """
        before, versions = previous.manifest.configuration, stage_versions(previous.manifest)
        changed = {
            PipelineStage.SELECT_ATHLETE: before.tracking != self.configuration.tracking
            or (track_id is not None and track_id != previous.athlete.track_id),
            # The clean-up follows the strides the contacts tell.
            PipelineStage.POST_PROCESS: (before.post_processing, before.contacts)
            != (self.configuration.post_processing, self.configuration.contacts),
            PipelineStage.DETECT_EVENTS: _event_settings(before) != _event_settings(self.configuration),
        }
        first = next(
            (s for s, settings in changed.items() if settings or versions[s] != STAGE_VERSIONS[s]), None
        )
        if first is None:
            return ()
        return tuple(s for s in PipelineStage if s is first or s.depends_on(first))

    def recompute(
        self,
        previous: AnalysisResult,
        from_stage: PipelineStage | None = None,
        track_id: int | None = None,
        progress: ProgressCallback | None = None,
        cancel: CancelToken | None = None,
        pose_overrides: PoseOverrides | None = None,
        start: int | None = None,
    ) -> AnalysisResult:
        """Recomputes from the stored detections, from `from_stage` or the first outdated stage on; stage
        `calibrate` is left to the caller.

        `track_id` refers to `previous.tracks()`; `None` keeps the athlete. Changed tracking settings or a new
        pipeline version may number the tracks differently: the athlete is then the new track that shares most
        detections with the previous one.

        `start` is a frame in which the user saw the athlete in that track; pass `from_stage=SELECT_ATHLETE`
        with it, as the same track may hold another person elsewhere.

        Pass the user's `pose_overrides` of the athlete: post-processing starts from the raw poses again.

        Selecting the athlete also looks again whether the video is in slow motion, unless the user said: the
        steps of somebody else may have told it wrong. The detections then change their times.
        """
        if from_stage is PipelineStage.EXTRACT_POSES:
            raise PipelineError("pose detection cannot be recomputed from a result; analyze the video again")
        starts = [*self.stages_to_rerun(previous, track_id)[:1], *([from_stage] if from_stage else [])]
        if not starts:
            # Settings of what is computed on demand (metrics, corrections) only need to be recorded.
            stored = previous.manifest.configuration
            current = dataclasses.replace(
                stored, metrics=self.configuration.metrics, events=self.configuration.events
            )
            if current == stored:
                return previous
            manifest = dataclasses.replace(previous.manifest, configuration=current)
            return dataclasses.replace(previous, manifest=manifest)
        first = min(starts, key=lambda s: s.order)
        cancel = cancel or CancelToken()
        before = previous.manifest.configuration
        retracked = before.tracking != self.configuration.tracking
        # Another tracker may number the tracks differently.
        outdated = (
            stage_versions(previous.manifest)[PipelineStage.SELECT_ATHLETE]
            != STAGE_VERSIONS[PipelineStage.SELECT_ATHLETE]
        )
        selected: int | None = previous.athlete.track_id if track_id is None else track_id
        if track_id is None and (retracked or outdated or first is PipelineStage.SELECT_ATHLETE):
            # The stored poses, not `previous.tracks()`: that already runs today's tracker.
            selected, start = self._matching([f.pose for f in previous.athlete.raw], previous.detections)
        elif retracked and (old := next((t for t in previous.tracks() if t.id == track_id), None)):
            selected, start = self._matching(old.poses, previous.detections)
        if selected is None:  # not found again: joints placed on them do not belong to whoever is picked now
            pose_overrides = None
        athlete, detections = previous.athlete, previous.detections
        factor = previous.manifest.slow_motion_factor
        if first is not PipelineStage.DETECT_EVENTS:
            selection = previous.athlete.selection if first is PipelineStage.POST_PROCESS else None

            def follow(detections: RawDetections, progress: ProgressCallback | None) -> AthletePoses:
                return self._athlete_stages(
                    detections, selection, selected, progress, cancel, pose_overrides, start
                )

            if selection is None and not previous.manifest.slow_motion_given:
                detections, factor, athlete = _in_real_time(detections, factor, progress, follow)
            else:
                athlete = follow(detections, progress)
        # The detections were not made again, so their settings and version stay.
        configuration = dataclasses.replace(self.configuration, detection=before.detection)
        detected = stage_versions(previous.manifest)[PipelineStage.EXTRACT_POSES]
        manifest = dataclasses.replace(
            previous.manifest,
            pipeline_version=PIPELINE_VERSION,
            configuration=configuration,
            stage_versions={**STAGE_VERSIONS, PipelineStage.EXTRACT_POSES: detected},
            slow_motion_factor=factor,
        )
        return self._detect_events(AnalysisResult(manifest, detections, athlete), progress, cancel)

    def calibrate(
        self,
        result: AnalysisResult,
        scene: CalibrationScene,
        progress: ProgressCallback | None = None,
        cancel: CancelToken | None = None,
    ) -> AutoCalibration:
        """Stage `calibrate` of `result` in `scene`. Raises `CoreError`, `PipelineError`."""
        begun = SEARCH_SHARE if scene.spots else 0
        with _stage(PipelineStage.CALIBRATE, progress, cancel or CancelToken(), begun):
            return auto_calibrate(result, scene)

    def _detect_events(
        self, result: AnalysisResult, progress: ProgressCallback | None, cancel: CancelToken
    ) -> AnalysisResult:
        """Stage `detect_events`, in the requested mode or the recognised one."""
        athlete, requested = result.athlete, result.manifest.requested_mode
        with _stage(PipelineStage.DETECT_EVENTS, progress, cancel):
            if requested is None:
                estimate = classify(athlete.processed, athlete.direction, self.configuration)
            else:
                estimate = ModeEstimate(requested, 1.0)
            events = detect_events(
                athlete.processed,
                athlete.direction,
                estimate.mode,
                self.configuration,
                result.detections.camera,
            )
        manifest = dataclasses.replace(
            result.manifest, mode=estimate.mode, mode_confidence=estimate.confidence
        )
        return dataclasses.replace(result, manifest=manifest, events=events)

    def matching_track(
        self, previous: Sequence[PoseCandidate | None], detections: RawDetections
    ) -> int | None:
        """The track under today's settings that covers the same person as `previous` (poses per frame)."""
        return self._matching(previous, detections)[0]

    def _matching(
        self, previous: Sequence[PoseCandidate | None], detections: RawDetections
    ) -> tuple[int | None, int | None]:
        """`matching_track` and the frame to follow that person from."""
        return AthleteSelection.find_again(previous, detections, self.configuration.tracking) or (None, None)

    def _athlete_stages(
        self,
        detections: RawDetections,
        selection: AthleteSelection | None,
        track_id: int | None,
        progress: ProgressCallback | None,
        cancel: CancelToken,
        pose_overrides: PoseOverrides | None = None,
        start: int | None = None,
    ) -> AthletePoses:
        """`select_athlete` (unless `selection` is reused) and `post_process`."""
        if selection is None:
            with _stage(PipelineStage.SELECT_ATHLETE, progress, cancel):
                selection = AthleteSelection.select(detections, track_id, self.configuration.tracking, start)
        with _stage(PipelineStage.POST_PROCESS, progress, cancel):
            return AthletePoses.post_process(
                selection,
                detections.failed_frames,
                self.configuration.post_processing,
                pose_overrides,
                detections.analysed_range,
                detections.camera,
                self.configuration.contacts,
            )


def _in_real_time(
    detections: RawDetections,
    factor: float,
    progress: ProgressCallback | None,
    follow: Callable[[RawDetections, ProgressCallback | None], AthletePoses],
) -> tuple[RawDetections, float, AthletePoses]:
    """The `detections`, so far taken for `factor` times faster than the file, with the times the athlete's
    steps tell, the factor these go by and the athlete as `follow` finds them."""
    in_file = detections.sped_up(1 / factor)
    athlete = follow(in_file, progress)
    found = slow_motion_factor(athlete.processed)
    if found == 1:
        return in_file, found, athlete
    logger.info("The video is in slow motion: %g times slower than it was", found)
    if found != factor:
        detections = in_file.sped_up(found)
    return detections, found, follow(detections, None)  # tracking and smoothing go by the time


def _event_settings(c: AnalysisConfiguration) -> tuple[object, ...]:
    """The settings stage `detect_events` depends on."""
    return (c.keyframes, c.block_start, c.modes)


def _report(progress: ProgressCallback | None, stage: PipelineStage, fraction: float) -> None:
    if progress is not None:
        progress(PipelineProgress(stage, min(1.0, max(0.0, fraction))))


@contextmanager
def _stage(
    stage: PipelineStage, progress: ProgressCallback | None, cancel: CancelToken, begun: float = 0
) -> Iterator[None]:
    """Checks for cancellation, reports start and end, logs the duration."""
    cancel.check()
    _report(progress, stage, begun)
    start = time.perf_counter()
    yield
    logger.info("Stage %s took %.2f s", stage.value, time.perf_counter() - start)
    _report(progress, stage, 1)
