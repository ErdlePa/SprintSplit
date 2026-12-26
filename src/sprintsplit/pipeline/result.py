"""What the pipeline produced for one video, and how it is stored."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from sprintsplit.core.athlete import AthletePoses
from sprintsplit.core.autocalibration import CalibrationMethod
from sprintsplit.core.calibration import Calibration, CalibrationSource
from sprintsplit.core.compute import MeasuredView, compute_metrics, measured_view, summarize
from sprintsplit.core.configuration import AnalysisConfiguration
from sprintsplit.core.events import Annotation, EventOverrides, EventSet
from sprintsplit.core.heightcheck import HeightCheck, check_heights
from sprintsplit.core.kinematics import RunningDirection
from sprintsplit.core.metrics import MetricValue
from sprintsplit.core.modes import RunMode, event_kinds
from sprintsplit.core.processing import PoseOverrides
from sprintsplit.core.serialization import (
    JSONObject,
    read_bool,
    read_field,
    read_float,
    read_int,
    read_list,
    read_object,
    to_enum,
)
from sprintsplit.core.tracking import PoseTracker, RawDetections, Track
from sprintsplit.pipeline.progress import PipelineStage
from sprintsplit.pipeline.source import VideoInfo
from sprintsplit.storage.errors import (
    CorruptFileError,
    FileMissingError,
    StorageError,
    UnsupportedSchemaVersionError,
)
from sprintsplit.storage.library import AnalysisMode, AnalysisSummary
from sprintsplit.storage.repository import (
    ANNOTATION,
    ATHLETE_POSES,
    AUTO_CALIBRATION,
    CALIBRATION,
    DETECTIONS,
    EVENT_OVERRIDES,
    EVENTS,
    POSE_OVERRIDES,
    AnalysisRepository,
    StoredFile,
)

logger = logging.getLogger("sprintsplit.pipeline")


@dataclass(frozen=True, slots=True)
class AnalysisManifest:
    """Everything of an `AnalysisResult` except the stage outputs, which have their own files."""

    pipeline_version: int
    configuration: AnalysisConfiguration
    video: VideoInfo | None = None
    slow_motion_factor: float = 1.0
    requested_mode: RunMode | None = None
    """Chosen by the user; `None` for automatic."""
    mode: RunMode | None = None
    """The mode the events were detected with; `None` before events existed."""
    mode_confidence: float = 1.0
    stage_versions: Mapping[PipelineStage, int] | None = None
    """The version of each stage's code that computed its output (`STAGE_VERSIONS`); `None` for analyses from
    before they were kept, which `versions.stage_versions` tells apart by `pipeline_version`."""
    slow_motion_given: bool = False
    """Whether the user gave `slow_motion_factor`; else it was looked for (`core.slowmotion`)."""

    def to_dict(self) -> JSONObject:
        result: JSONObject = {
            "pipelineVersion": self.pipeline_version,
            "configuration": self.configuration.to_dict(),
            "slowMotionFactor": self.slow_motion_factor,
            "slowMotionGiven": self.slow_motion_given,
        }
        if self.video is not None:
            result["video"] = self.video.to_dict()
        if self.requested_mode is not None:
            result["requestedMode"] = self.requested_mode.value
        if self.mode is not None:
            result["mode"] = self.mode.value
            result["modeConfidence"] = self.mode_confidence
        if self.stage_versions is not None:
            result["stageVersions"] = {stage.value: v for stage, v in self.stage_versions.items()}
        return result

    @staticmethod
    def from_dict(data: object) -> AnalysisManifest:
        obj = read_object(data, "AnalysisManifest")
        video = obj.get("video")
        versions = None
        if "stageVersions" in obj:
            stored = read_object(obj["stageVersions"], "stageVersions")
            versions = {to_enum(k, PipelineStage, "stage"): read_int(stored, k) for k in stored}
        factor = read_float(obj, "slowMotionFactor") if "slowMotionFactor" in obj else 1.0
        return AnalysisManifest(
            read_int(obj, "pipelineVersion"),
            AnalysisConfiguration.from_dict(read_field(obj, "configuration")),
            VideoInfo.from_dict(video) if video is not None else None,
            factor,
            to_enum(obj["requestedMode"], RunMode, "mode") if "requestedMode" in obj else None,
            to_enum(obj["mode"], RunMode, "mode") if "mode" in obj else None,
            read_float(obj, "modeConfidence") if "modeConfidence" in obj else 1.0,
            versions,
            # Before it was looked for, only the user could give another one than 1.
            read_bool(obj, "slowMotionGiven") if "slowMotionGiven" in obj else factor != 1,
        )


MANIFEST = StoredFile("analysis.json", 1, 1, AnalysisManifest.from_dict)
"""Pipeline version, configuration and video properties of an analysis."""


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    """The outputs of all stages and what they were computed with."""

    manifest: AnalysisManifest
    detections: RawDetections
    """Output of `extract_poses`."""
    athlete: AthletePoses
    """Output of `select_athlete` and `post_process`."""
    events: EventSet = field(default_factory=EventSet)
    """Automatically detected keyframes; the user's corrections are stored apart (`load_overrides`)."""

    def tracks(self) -> list[Track]:
        """All persons, linked with this result's settings (e.g. to let the user pick the athlete)."""
        return self.detections.tracks(PoseTracker(self.manifest.configuration.tracking))

    def requesting(self, mode: RunMode | None) -> AnalysisResult:
        """The same result with another mode chosen by the user; recompute from `DETECT_EVENTS` to apply."""
        return dataclasses.replace(self, manifest=dataclasses.replace(self.manifest, requested_mode=mode))

    def effective_events(self, overrides: EventOverrides | None = None) -> EventSet:
        """The automatic events with the user's corrections.

        Corrections of events that do not exist in the analysis type are kept but have no effect, so that
        changing the type and back loses nothing.
        """
        merged = (overrides or EventOverrides()).apply(self.events, self.manifest.configuration.events)
        if self.manifest.mode is None:
            return merged
        kinds = event_kinds(self.manifest.mode)
        return EventSet(tuple(e for e in merged.events if e.kind in kinds))

    def metrics(
        self,
        overrides: EventOverrides | None = None,
        calibration: Calibration | None = None,
        body_height: float | None = None,
    ) -> tuple[MetricValue, ...]:
        """Stage `compute_metrics`. Not stored: cheap, and always up to date with the corrections."""
        if self.manifest.mode is None:
            return ()
        if calibration is not None and calibration.source is CalibrationSource.BODY_HEIGHT:
            body_height = calibration.world_points[1].x  # the one its lengths are based on
        return compute_metrics(
            self.athlete.processed,
            self.athlete.direction,
            self.effective_events(overrides),
            self.manifest.mode,
            self.manifest.configuration.metrics,
            calibration,
            body_height,
            self.detections.camera,
        )

    def measured(self, events: EventSet, calibration: Calibration | None) -> MeasuredView:
        """The processed poses as the metrics measure them: on the athlete's plane if the calibration tells
        the camera. The ground contacts among the `events` place the plane."""
        return measured_view(
            self.athlete.processed,
            self.athlete.direction or RunningDirection.RIGHTWARD,
            calibration,
            self.detections.camera,
            self.manifest.mode,
            events.contacts(),
        )

    def height_check(self, view: MeasuredView, calibration: Calibration | None) -> HeightCheck | None:
        """The athlete's height as the calibration measures it along their way; `view`: `measured`. `None`
        where the body height itself is the scale."""
        if (
            not view.metric
            or calibration is None
            or calibration.source is CalibrationSource.BODY_HEIGHT
            or calibration.fails_panning(self.detections.camera)
        ):
            return None
        return check_heights(self.athlete.processed, calibration.in_reach(view.sequence), view.cut)

    def summary(
        self,
        overrides: EventOverrides | None = None,
        calibration: Calibration | None = None,
        values: tuple[MetricValue, ...] | None = None,
    ) -> AnalysisSummary:
        """What the library shows of the analysis. No speed where the lengths are doubtful (scale from the
        body height, moving camera), as in the history: the table has no room to say so. `values` are the
        `metrics` of the same corrections and calibration, if they are at hand."""
        estimated = calibration is not None and calibration.source is CalibrationSource.BODY_HEIGHT
        doubtful = estimated or self.athlete.quality.camera_lost(calibration)
        if values is None:
            values = self.metrics(overrides, None if doubtful else calibration)
        means = {s.metric: s.mean for s in summarize(values)}
        mode = self.manifest.mode
        heights = self.height_check(self.measured(self.effective_events(overrides), calibration), calibration)
        return AnalysisSummary(
            None if mode is None else AnalysisMode(mode.value),
            None if mode is None else self.manifest.mode_confidence,
            means.get(f"{mode}.step.contactTime"),
            None if doubtful else means.get("topSpeed.run.topSpeed"),
            self.athlete.raw.frame_rate,
            None if heights is None else heights.mean,
            None if heights is None else heights.spread,
        )


def run_mode(mode: AnalysisMode) -> RunMode | None:
    """The library's choice as the pipeline takes it."""
    return None if mode is AnalysisMode.AUTOMATIC else RunMode(mode.value)


def save_result(
    repository: AnalysisRepository,
    analysis_id: str,
    result: AnalysisResult,
    from_stage: PipelineStage = PipelineStage.EXTRACT_POSES,
    reset_overrides: bool = False,
    pose_overrides: PoseOverrides | None = None,
) -> None:
    """Writes the files of the stages from `from_stage` on as one unit; raises `StorageError`.

    After a partial recomputation pass its first stage, so the large detections file is not rewritten.
    `reset_overrides` discards the user's corrections together with this save: they belong to the athlete,
    so pass it when the user picks another one. A calibration from the body height goes with them. The
    corrections kept follow a slow-motion factor that changed.
    """
    try:
        before = repository.load(MANIFEST, analysis_id).slow_motion_factor
    except StorageError:  # none yet, or damaged
        before = result.manifest.slow_motion_factor
    faster = result.manifest.slow_motion_factor / before
    whole = from_stage is PipelineStage.EXTRACT_POSES or faster != 1  # the detections hold the times
    detections = [(DETECTIONS, result.detections)] if whole else []
    events: list[tuple[StoredFile[Any], EventOverrides | Annotation]] = []
    if reset_overrides:
        events = [(EVENT_OVERRIDES, EventOverrides())]
    elif faster != 1:
        events = [(EVENT_OVERRIDES, load_overrides(repository, analysis_id).sped_up(faster))]
        if (checked := load_annotation(repository, analysis_id)) is not None:
            events.append((ANNOTATION, checked.sped_up(faster)))
    if reset_overrides:
        pose_overrides = PoseOverrides()
    poses = [] if pose_overrides is None else [(POSE_OVERRIDES, pose_overrides)]
    repository.save(
        analysis_id,
        *detections,
        (ATHLETE_POSES, result.athlete),
        (EVENTS, result.events),
        *events,
        *poses,
        (MANIFEST, result.manifest),
    )
    if reset_overrides:
        repository.remove(ANNOTATION, analysis_id)
        discard_body_calibration(repository, analysis_id)


def discard_body_calibration(repository: AnalysisRepository, analysis_id: str) -> None:
    """Removes a calibration from the body height: it is of one person. Raises `StorageError`."""
    calibration = load_calibration(repository, analysis_id)
    if calibration is not None and calibration.source is CalibrationSource.BODY_HEIGHT:
        repository.remove(CALIBRATION, analysis_id)


def _without_people(data: object) -> RawDetections:
    stored = read_object(data, "RawDetections")
    frames = len(read_list(read_field(stored, "times"), "times"))
    return RawDetections.from_dict({**stored, "detections": [[]] * frames, "unposed": []})


def load_result(repository: AnalysisRepository, analysis_id: str, people: bool = True) -> AnalysisResult:
    """Raises `StorageError`. `people`: with the poses of everybody in the video, which take the most time to
    read; the figures do without them."""
    detections = DETECTIONS if people else dataclasses.replace(DETECTIONS, from_dict=_without_people)
    result = AnalysisResult(
        repository.load(MANIFEST, analysis_id),
        repository.load(detections, analysis_id),
        repository.load(ATHLETE_POSES, analysis_id),
    )
    try:
        return dataclasses.replace(result, events=repository.load(EVENTS, analysis_id))
    except FileMissingError:  # analyses from before events existed
        return result


def load_overrides(repository: AnalysisRepository, analysis_id: str) -> EventOverrides:
    """The user's corrections to the events, empty if there are none. Raises `StorageError`."""
    return repository.load_optional(EVENT_OVERRIDES, analysis_id) or EventOverrides()


def load_annotation(repository: AnalysisRepository, analysis_id: str) -> Annotation | None:
    """`None` if the clip is not marked as checked; an unreadable file is set aside. Raises `StorageError`."""
    return repository.load_optional(ANNOTATION, analysis_id)


def load_pose_overrides(repository: AnalysisRepository, analysis_id: str) -> PoseOverrides:
    """The joints the user placed, none if there are none. Raises `StorageError`."""
    return repository.load_optional(POSE_OVERRIDES, analysis_id) or PoseOverrides()


def load_calibration(repository: AnalysisRepository, analysis_id: str) -> Calibration | None:
    """`None` if there is none; an unreadable file is set aside. Raises `StorageError`."""
    calibration = repository.load_optional(CALIBRATION, analysis_id)
    if calibration is None:
        return None
    if calibration.lane_width is None and calibration.source is CalibrationSource.LANES:
        # Saved before it was kept: the cones' world has its lane lines at whole lane widths.
        try:
            auto = repository.load(AUTO_CALIBRATION, analysis_id)
        except (FileMissingError, CorruptFileError, UnsupportedSchemaVersionError):
            return calibration
        if auto.method in (CalibrationMethod.CONES, CalibrationMethod.CONES_AND_LANES) and auto.lane_width:
            return dataclasses.replace(calibration, lane_width=auto.lane_width)
    return calibration
