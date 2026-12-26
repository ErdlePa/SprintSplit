"""State and actions of the review screen, without widgets."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, Signal

from sprintsplit.app.results.model import current_step
from sprintsplit.app.review.corrections import Corrections
from sprintsplit.app.review.overlay import AngleMark, Marks
from sprintsplit.app.review.playback import PlaybackClock
from sprintsplit.app.review.side_view import Stage
from sprintsplit.app.support.errors import UserFacingError, busy, report
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.app.support.texts import NO_ATHLETE
from sprintsplit.core.autocalibration import AutoCalibration
from sprintsplit.core.calibration import Calibration, CalibrationSource
from sprintsplit.core.compute import MeasuredView, angle_geometry, event_angles
from sprintsplit.core.distances import center_of_mass_speeds
from sprintsplit.core.edges import through_the_edges, touching_edge
from sprintsplit.core.errors import CoreError
from sprintsplit.core.events import EventKind, stride_time
from sprintsplit.core.features import CalibrationFeatures, find_features
from sprintsplit.core.following import AthleteSelection
from sprintsplit.core.geometry import Rect2, Vector2
from sprintsplit.core.heightcheck import HeightCheck, accuracy_percent
from sprintsplit.core.kinematics import CenterOfMassModel, JointAngles, RunningDirection, Sex
from sprintsplit.core.lanes import STANDARD_LANE_WIDTH
from sprintsplit.core.language import Text, tr
from sprintsplit.core.metrics import METRICS, SIDE_NAMES
from sprintsplit.core.model import PoseCandidate, PoseSequence, Side
from sprintsplit.core.modes import RunMode
from sprintsplit.core.perspective import ground_moves, through
from sprintsplit.core.tracking import PoseTracker, Track
from sprintsplit.pipeline.autocalibration import (
    load_auto_calibration,
    recalibrate,
    save_auto_calibration,
    video_focal,
    video_lens,
)
from sprintsplit.pipeline.backend import PoseError, person_poses
from sprintsplit.pipeline.export import export_raw_data
from sprintsplit.pipeline.pipeline import Pipeline
from sprintsplit.pipeline.progress import CancelToken, PipelineStage
from sprintsplit.pipeline.result import AnalysisResult, load_result, run_mode, save_result
from sprintsplit.storage.errors import FingerprintMismatchError, StorageError
from sprintsplit.storage.library import AnalysisStatus, Library
from sprintsplit.storage.repository import AnalysisRepository, video_fingerprint
from sprintsplit.video.errors import VideoError
from sprintsplit.video.metadata import VideoMetadata

_PUSH_OFFS = (EventKind.FRONT_BLOCK_EXIT, EventKind.TOE_OFF)
"""Keyframes of a block start whose take-off angle is highlighted: the push off the block and every step."""


logger = logging.getLogger("sprintsplit.ui")


@dataclass
class OverlayOptions:
    """What is drawn over the video."""

    angles: bool = True
    center_of_mass: bool = True
    speed: bool = True
    """Above the skeleton: the athlete's speed (if the video is calibrated), length and frequency of the
    step."""
    kilometers_per_hour: bool = False
    """The speed in km/h instead of m/s."""


type PersonPoser = Callable[
    [Path, Mapping[int, Rect2], Callable[[float], None], CancelToken], dict[int, PoseCandidate]
]
"""Video, a person's boxes by frame, progress and cancelling → their poses by frame."""


def _folder_name(name: str, otherwise: str) -> str:
    """`name` without what a folder must not be called on one of the systems."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", name).strip(" .") or otherwise


def _or_without(parent: Path, name: str, without: Text) -> Path:
    """The folder `name` in `parent`. Without a name it is the one there is, in whichever language it was
    made, so that the reports stay together."""
    there = (n for n in (without.german, without.english) if (parent / n).is_dir())
    return parent / _folder_name(name, next(there, str(without)))


class _Latest[T]:
    """The value computed last, kept while it is asked for with the very same objects."""

    def __init__(self) -> None:
        self._kept: tuple[tuple[object, ...], T] | None = None

    def of(self, *key: object, compute: Callable[[], T]) -> T:
        if self._kept is None or any(a is not b for a, b in zip(self._kept[0], key, strict=True)):
            self._kept = key, compute()
        return self._kept[1]


class ReviewModel(QObject):
    """One analysed video: position, playback, what to draw and the choice of the athlete."""

    changed = Signal()

    def __init__(
        self,
        library: Library,
        repository: AnalysisRepository,
        analysis_id: str,
        metadata: VideoMetadata,
        is_busy: Callable[[str], bool],
        options: OverlayOptions | None = None,
        lane_width: float = STANDARD_LANE_WIDTH,
        pose_person: PersonPoser = person_poses,
    ) -> None:
        """Raises `UserFacingError` if the stored results or the video do not fit. `lane_width` counts unless
        the analysis was calibrated with its own. `pose_person` estimates the poses of a person left without
        (`pipeline.backend.person_poses`)."""
        super().__init__()
        self._pose_person = pose_person
        self._library = library
        self._repository = repository
        self.analysis_id = analysis_id
        self._is_busy = is_busy
        try:
            record = library.analysis(analysis_id)
            if video_fingerprint(metadata.path) != record.video_fingerprint:
                raise FingerprintMismatchError(f"{metadata.path} changed since the import")
            result = load_result(repository, analysis_id)
            athlete = library.athlete(record.athlete_id) if record.athlete_id else None
            height = athlete.height_meters if athlete else None
            self.corrections = Corrections(library, repository, analysis_id, result, is_busy, height)
        except StorageError as e:
            raise report(e, f"Opening analysis {analysis_id}") from e
        self.video_path = metadata.path
        self._metadata = metadata
        self.frame_count = metadata.frame_count
        # Only the analysed part is shown, as a later video export will.
        self.first, self.end = self.result.detections.analysed_range or (0, self.frame_count)
        self.end = min(self.end, self.frame_count)
        self.index = self.first
        self.speed = 0.25
        self.playing = False
        self._file_time = self.clock.frame_times[self.first]
        self.options = options or OverlayOptions()
        self.lane_width = lane_width
        """Metres between the lines of a lane, for calibrating from them."""
        try:
            self.auto_calibration = load_auto_calibration(repository, analysis_id)
        except StorageError as e:
            raise report(e, f"Opening analysis {analysis_id}") from e
        self.body = CenterOfMassModel((athlete.sex if athlete else None) or Sex.MALE)
        self._speeds = _Latest[list[float | None]]()
        self._view = _Latest[MeasuredView]()
        self._heights = _Latest[HeightCheck | None]()
        self._shown = _Latest[PoseSequence]()
        self._clipped = _Latest[list[bool]]()
        # The setting is for later analyses: another track's must not change this one by looking at it.
        own = None if self.auto_calibration is None else self.auto_calibration.lane_width
        self.set_lane_width(lane_width if own is None else own)

    @property
    def clock(self) -> PlaybackClock:
        return PlaybackClock(self._metadata.frame_times, self.result.manifest.slow_motion_factor)

    @property
    def calibration(self) -> Calibration | None:
        return self.corrections.calibration

    @property
    def metadata(self) -> VideoMetadata:
        return self._metadata

    def subject(self) -> tuple[str | None, datetime]:
        """The athlete's name and when the video was imported. Raises `UserFacingError`."""
        try:
            record = self._library.analysis(self.analysis_id)
            athlete = self._library.athlete(record.athlete_id) if record.athlete_id else None
        except StorageError as e:
            raise report(e, f"Reading the athlete of {self.analysis_id}") from e
        return None if athlete is None else athlete.name, record.created_at

    def report_folder(self) -> Path:
        """Where its reports go: a folder per session and athlete beside the library.

        Raises `UserFacingError`."""
        try:
            session_id = self._library.analysis(self.analysis_id).session_id
            session = self._library.session(session_id).name if session_id else ""
        except StorageError as e:
            raise report(e, f"Reading the session of {self.analysis_id}") from e
        athlete, _ = self.subject()
        folder = _or_without(self._repository.root.parent, session, Text("Ohne Session", "Without session"))
        return _or_without(folder, athlete or "", NO_ATHLETE)

    @property
    def athlete_height(self) -> float | None:
        """Metres, from the profile."""
        return self.corrections.body_height

    @property
    def result(self) -> AnalysisResult:
        return self.corrections.result

    # --- Position and playback --------------------------------------------------------------------------

    def seek(self, index: int) -> None:
        index = min(max(index, self.first), self.end - 1)
        self._file_time = self.clock.frame_times[index]
        if index != self.index:
            self.index = index
            self.changed.emit()

    def go_to(self, index: int) -> None:
        """Stops there: one refresh, also if only the playing ends."""
        self.playing = False
        before = self.index
        self.seek(index)
        if self.index == before:
            self.changed.emit()

    def step(self, frames: int) -> None:
        self.go_to(self.index + frames)

    def toggle_play(self) -> None:
        if not self.playing and self.index >= self.end - 1:
            self.seek(self.first)
        self.playing = not self.playing
        self.changed.emit()

    def advance(self, elapsed: float) -> None:
        """Moves on by `elapsed` wall seconds while playing."""
        if not self.playing:
            return
        self._file_time += self.clock.file_seconds(elapsed, self.speed)
        index = min(self.clock.index_at(self._file_time), self.end - 1)
        if index >= self.end - 1:
            self.playing = False
        if index != self.index or not self.playing:
            self.index = index
            self.changed.emit()

    @property
    def time(self) -> float:
        """Real time of the current frame in seconds."""
        return self.clock.real_time(self.clock.frame_times[self.index])

    # --- What to draw -----------------------------------------------------------------------------------

    @property
    def direction(self) -> RunningDirection:
        return self.result.athlete.direction or RunningDirection.RIGHTWARD

    def pose(self, index: int | None = None, shown: bool = True) -> PoseCandidate | None:
        """Of the frame `index`, by default the current one; likewise below. `shown`: with the athlete
        whole where they run into or out of the picture, else only as measured."""
        index = self.index if index is None else index
        frames = (self._shown_poses() if shown else self.result.athlete.processed).frames
        return frames[index].pose if index < len(frames) else None

    def _shown_poses(self) -> PoseSequence:
        """The processed poses with the athlete running whole into and out of the picture."""
        processed, events = self.result.athlete.processed, self.corrections.events
        return self._shown.of(
            processed, events, compute=lambda: through_the_edges(processed, stride_time(events))
        )

    def center_of_mass(self, index: int | None = None) -> Vector2 | None:
        pose = self.pose(index)
        if pose is None or not self.options.center_of_mass:
            return None
        return self.body.center_of_mass(pose)

    def measured(self) -> MeasuredView:
        """The processed poses as the metrics measure them: on the athlete's plane if the calibration tells
        the camera."""
        result, calibration = self.result, self.calibration
        events = self.corrections.events  # the ground contacts place the plane
        return self._view.of(
            result,
            calibration,
            events,
            compute=lambda: result.measured(events, calibration),
        )

    def height_check(self) -> HeightCheck | None:
        """The athlete's height as the calibration measures it along their way."""
        result, view, calibration = self.result, self.measured(), self.calibration
        return self._heights.of(view, compute=lambda: result.height_check(view, calibration))

    def accuracy_note(self) -> str:
        """How accurate the analysis is, in percent: by the frame rate and how close the athlete comes out to
        their true height, as in the lists. Empty without a calibration that measures them."""
        calibration, body_height = self.calibration, self.athlete_height
        if calibration is not None and calibration.source is CalibrationSource.BODY_HEIGHT:
            return tr(
                "Genauigkeit nicht prüfbar: Maßstab aus der Körpergröße.",
                "Accuracy cannot be checked: scale from the body height.",
            )
        check = self.height_check()
        if check is None:
            return ""
        measured = tr(
            f"Athlet gemessen {MeasurementFormatting.distance(check.height)}",
            f"Athlete measured {MeasurementFormatting.distance(check.height)}",
        )
        if not body_height:
            return tr(
                f"{measured}. Für die Genauigkeit die Körpergröße im Profil eintragen.",
                f"{measured}. Enter the body height in the profile to see the accuracy.",
            )
        frame_rate = self.result.athlete.raw.frame_rate
        percent = accuracy_percent(frame_rate, check.error(body_height))
        rate, true = MeasurementFormatting.frame_rate(frame_rate), MeasurementFormatting.distance(body_height)
        return tr(
            f"Genauigkeit {percent} % · {rate} · {measured}, Profil {true}.",
            f"Accuracy {percent} % · {rate} · {measured}, profile {true}.",
        )

    def angles(self, index: int | None = None) -> list[tuple[str, float | None]]:
        index = self.index if index is None else index
        pose, direction = self.pose(index, shown=False), self.direction
        view = self.measured()
        if view.metric:
            frames = view.sequence.frames
            pose, direction = (frames[index].pose if index < len(frames) else None), view.direction
        # A body squeezed against the picture's edge has no angles worth showing.
        processed = self.result.athlete.processed
        clipped = self._clipped.of(processed, compute=lambda: touching_edge(processed))
        squeezed = 0 <= index < len(clipped) and clipped[index]
        a = JointAngles(pose, direction) if pose is not None and not squeezed else None
        rows: list[tuple[str, float | None]] = []
        for side, name in SIDE_NAMES.items():
            which = name.english.capitalize()
            rows += [
                (tr(f"Knie {name}", f"{which} knee"), a.knee(side) if a else None),
                (tr(f"Hüfte {name}", f"{which} hip"), a.hip(side) if a else None),
                (
                    tr(f"Unterschenkel {name}", f"{which} shin"),
                    a.shank(side) if a else None,
                ),
            ]
        rows.append((tr("Rumpfneigung", "Trunk lean"), a.trunk_lean() if a else None))
        return rows

    def athlete_speed(self, index: int | None = None) -> float | None:
        """The athlete's momentary speed in m/s; `None` without a calibration or where it cannot be
        measured."""
        index = self.index if index is None else index
        result, calibration = self.result, self.calibration
        if calibration is None:
            return None
        events = self.corrections.events
        speeds = self._speeds.of(
            result,
            calibration,
            events,
            compute=lambda: center_of_mass_speeds(
                result.athlete.processed,
                calibration,
                result.manifest.configuration.metrics,
                result.detections.camera,
                result.manifest.mode,
                events.contacts(),
            ),
        )
        return speeds[index] if 0 <= index < len(speeds) else None

    def live_figures(self, index: int) -> str:
        """Momentary speed at the frame: shown above the athlete."""
        speed = self.athlete_speed(index)
        return (
            "" if speed is None else MeasurementFormatting.live_speed(speed, self.options.kilometers_per_hour)
        )

    def keyframe_figures(self, index: int) -> str:
        """At a keyframe, length and frequency of the step under way (at a toe-off also the contact time):
        shown after the speed in the side view."""
        sequence = self.result.athlete.processed
        if not 0 <= index < len(sequence):
            return ""
        frame = sequence.frames[index].index
        if not any(e.frame_index == frame for e in self.corrections.events.events):
            return ""
        return current_step(self.corrections.values, self.corrections.events, frame)

    def marks(self, index: int | None = None, stage: Stage | None = None) -> Marks:
        """The placed joints, the speed, and angle arcs with reference lines if the frame is a keyframe. The
        values come from the metric engine.

        With `stage` drawn on the athlete's plane as it shows there (`side_overlays`), else over the video.
        The speed is the only figure; the exports add the step's at the keyframes (`keyframe_figures`).
        """
        index = self.index if index is None else index
        shown = self.live_figures(index) if self.options.speed else ""
        return self._marks(index, stage, shown)

    def _marks(self, index: int, stage: Stage | None, shown: str) -> Marks:
        manifest, athlete = self.result.manifest, self.result.athlete
        sequence = athlete.processed
        if index >= len(sequence):
            return Marks(speed=shown)
        corrected = tuple(self.corrections.pose_overrides.of(sequence.frames[index].index))
        pose, direction, mode = sequence.frames[index].pose, athlete.direction, manifest.mode
        if not self.options.angles or pose is None or direction is None or mode is None:
            return Marks(corrected=corrected, speed=shown)
        # Measured on the athlete's plane if possible, drawn where that shows in the picture.
        view = self.measured()
        measured_pose = view.sequence.frames[index].pose
        frame_index = sequence.frames[index].index
        to: Callable[[Vector2], Vector2 | None] = lambda p: view.to_image(p, frame_index)  # noqa: E731
        if stage is not None:
            # As drawn: at a keyframe that is the measured pose.
            drawn_pose = stage.poses[index - self.first]
            if drawn_pose is None:
                return Marks(speed=shown)
            pose = measured_pose = drawn_pose
            to = lambda p: stage.point(p, index - self.first)  # noqa: E731
        events = self.corrections.events
        angles: dict[tuple[str, Side | None], AngleMark] = {}
        lines = []
        for event in events.events:
            if event.frame_index != sequence.frames[index].index:
                continue
            for value in event_angles(
                view.sequence, view.direction, events, event, mode, manifest.configuration.metrics, view.cut
            ):
                name = value.metric.rpartition(".")[2]
                found = (
                    None
                    if measured_pose is None
                    else angle_geometry(measured_pose, view.direction, name, value.side or Side.LEFT)
                )
                geometry = None if found is None else found.mapped(to)
                if geometry is not None:
                    label = MeasurementFormatting.angle(value.value)
                    drawn = value.side.opposite if name == "swingKnee" and value.side else value.side
                    push_off = mode is RunMode.BLOCK_START and event.kind in _PUSH_OFFS
                    if push_off and name == "takeoffAngle":
                        label = f"{METRICS[value.metric].name} {label}"
                    highlight = push_off and name == "takeoffAngle"
                    angles[name, value.side] = AngleMark(
                        geometry, drawn, label, highlight
                    )  # colour of that leg
            if event.kind is EventKind.TOUCHDOWN and event.side is not None and measured_pose is not None:
                # Where `to` takes it from: on the plane if measured there.
                foot = measured_pose.foot(event.side)
                center = self.body.center_of_mass(measured_pose)
                ends = None if foot is None or center is None else (to(foot), to(center))
                if ends is not None and ends[0] is not None and ends[1] is not None:
                    lines.append((ends[0], ends[1]))
        return Marks(tuple(angles.values()), tuple(lines), corrected, speed=shown)

    # --- Calibration ------------------------------------------------------------------------------------

    def recalibrate(self, features: CalibrationFeatures, lane_width: float) -> AutoCalibration:
        """Fits and saves the calibration from `features` (cones and lane lines, perhaps fewer than were
        found), the lane width, the athlete and their height. Raises `UserFacingError`; then all stays as it
        was."""
        if self._is_busy(self.analysis_id):
            raise busy()
        try:
            found = recalibrate(
                self.result, features, lane_width, self._metadata.creation_time, self.athlete_height
            )
            save_auto_calibration(self._repository, self.analysis_id, found)
        except (CoreError, StorageError) as e:
            raise report(e, f"Calibrating {self.analysis_id}") from e
        self.auto_calibration, self.lane_width = found, lane_width
        self.corrections.calibrated(found.calibration)
        return found

    def set_lane_width(self, width: float) -> None:
        """Calibrates anew if the automatic calibration used another lane width; quietly keeps it if that
        fails or the analysis is being computed."""
        found = self.auto_calibration
        if found is None or found.lane_width == width:
            self.lane_width = width
            return
        try:
            self.recalibrate(found.features, width)
        except UserFacingError:
            logger.warning("Calibrating %s with the lane width %s failed", self.analysis_id, width)

    def edit_calibration(self, features: CalibrationFeatures, lane_width: float) -> AutoCalibration:
        """Fits again with cones and lane lines moved, removed or set by hand. Raises `UserFacingError`."""
        return self.recalibrate(replace(features, edited=True), lane_width)

    def carry_line(
        self, start: Vector2, end: Vector2, source: int, target: int
    ) -> tuple[Vector2, Vector2] | None:
        """Where the line from `start` to `end` on the ground in the picture of frame `source` shows in that
        of `target`: the same place unless the camera moved, then as the ground was followed. Cut where it
        passes behind the camera; `None` if all of it does."""
        detections = self.result.detections
        samples, lens, calibration = detections.camera, None, self.calibration
        path = () if calibration is None else calibration.path
        if (
            calibration is not None
            and path
            and all(path[0].frame_index <= i <= path[-1].frame_index for i in (source, target))
        ):
            samples, lens = path, calibration.lens  # the cones tell it more exactly
        moves = ground_moves(samples, source, detections.image_width)
        if moves is None or source == target:
            return start, end
        if lens is None:
            return through(moves(target), start, end)
        moved = through(moves(target), lens.straight(start), lens.straight(end))
        return None if moved is None else (lens.bent(moved[0]), lens.bent(moved[1]))

    def carry(self, point: Vector2, source: int, target: int) -> Vector2 | None:
        """As `carry_line`, for a point; `None` behind the camera."""
        line = self.carry_line(point, point, source, target)
        return None if line is None else line[0]

    def find_calibration_features(self, image: NDArray[np.uint8], frame_index: int) -> CalibrationFeatures:
        """Looks for cones and lane lines anew in `image`, the picture of frame `frame_index`. Slow
        (seconds): may run in a thread."""
        detections = self.result.detections
        focal = video_focal(self.metadata)
        found = find_features(
            image,
            detections.detections,
            detections.camera,
            frame_index,
            focal,
            self.result.athlete.raw,
            self.lane_width,
            detections.unposed,
            video_lens(self.metadata),
        )
        before = self.auto_calibration
        return found if before is None else replace(found, spots=before.features.spots)

    # --- Athlete and export -----------------------------------------------------------------------------

    def other_person_at(
        self, point: Vector2, index: int | None = None, result: AnalysisResult | None = None
    ) -> Track | None:
        """Someone other than the athlete at `point` (image pixels) in the frame `index`."""
        result = result or self.result
        track = PoseTracker.track_at(point, self.index if index is None else index, result.tracks())
        # By the pose, not the id: the athlete is followed across tracks, and one track may hold two people.
        index = self.index if index is None else index
        frames = result.athlete.raw.frames
        return (
            None
            if track is None or (index < len(frames) and track.pose(index) == frames[index].pose)
            else track
        )

    def unposed_person_at(self, point: Vector2, index: int | None = None) -> dict[int, Rect2]:
        """The boxes by frame of the person without poses at `point` in the frame `index`; empty if there is
        none (`RawDetections.unposed`)."""
        tracker = PoseTracker(self.result.manifest.configuration.tracking)
        return self.result.detections.unposed_track(point, self.index if index is None else index, tracker)

    def pose_person(
        self, boxes: Mapping[int, Rect2], progress: Callable[[float], None], cancel: CancelToken
    ) -> dict[int, PoseCandidate]:
        """The poses of the person of `unposed_person_at`; slow (seconds). Raises `UserFacingError` and
        `AnalysisCancelledError`."""
        try:
            return self._pose_person(self.video_path, boxes, progress, cancel)
        except (PoseError, VideoError) as e:
            raise report(e, f"Estimating poses in {self.analysis_id}") from e

    def check_selectable(self) -> None:
        """Raises `UserFacingError` unless another athlete can be picked now."""
        if self._is_busy(self.analysis_id):
            raise busy()
        try:
            ready = self._library.analysis(self.analysis_id).status is AnalysisStatus.READY
        except StorageError as e:
            raise report(e, f"Selecting the athlete of {self.analysis_id}") from e
        if not ready:
            raise UserFacingError(
                tr(
                    "Bitte die Analyse zuerst fertig berechnen.",
                    "Please finish calculating the analysis first.",
                )
            )

    def select_athlete(
        self,
        point: Vector2,
        index: int | None = None,
        poses: Mapping[int, tuple[Rect2, PoseCandidate]] | None = None,
    ) -> bool:
        """Makes the person at `point` (image pixels) in the frame `index` (default: current) the athlete.
        `poses` are those of `pose_person`, with the boxes they belong to, if the person had none.

        `False` if there is nobody else at that point. Raises `UserFacingError`.
        """
        self.check_selectable()
        result, stage = self.result, PipelineStage.SELECT_ATHLETE
        if poses:
            posed = result.detections.posing({f: [found] for f, found in poses.items()})
            result, stage = replace(result, detections=posed), PipelineStage.EXTRACT_POSES
        track = self.other_person_at(point, index, result)
        if track is None:
            return False
        try:
            # With the stored settings: only the athlete changes.
            record = self._library.analysis(self.analysis_id)
            updated = Pipeline(self.result.manifest.configuration).recompute(
                result.requesting(run_mode(record.mode)),
                PipelineStage.SELECT_ATHLETE,
                track_id=track.id,
                start=self.index if index is None else index,
            )
            # Corrections of the previous athlete's events do not apply to another person.
            save_result(self._repository, self.analysis_id, updated, stage, reset_overrides=True)
            if self.calibration is not None and self.calibration.source is CalibrationSource.BODY_HEIGHT:
                self.corrections.calibration = None  # `save_result` removed the file, even if more fails
            if self.auto_calibration is not None:  # the athlete's lane and height count
                self.auto_calibration = recalibrate(
                    updated,
                    self.auto_calibration.features,
                    self.lane_width,
                    self._metadata.creation_time,
                    self.athlete_height,
                )
                save_auto_calibration(self._repository, self.analysis_id, self.auto_calibration)
                self.corrections.calibration = self.auto_calibration.calibration
            self._library.select_track(
                self.analysis_id,
                updated.athlete.track_id,
                updated.athlete.quality.score,
                updated.summary(calibration=self.corrections.calibration),
                updated.manifest.slow_motion_factor,
            )
        except (CoreError, StorageError) as e:
            raise report(e, f"Selecting the athlete of {self.analysis_id}") from e
        try:
            self.corrections.reload(updated)
        except StorageError as e:
            raise report(e, f"Reading corrections of {self.analysis_id}") from e
        self.corrections.changed.emit()
        self.changed.emit()
        return True

    def export_raw(self, target: Path) -> None:
        """Detections and metadata for the golden fixtures; raises `UserFacingError`."""
        settings = self.result.manifest.configuration.tracking
        automatic = AthleteSelection.select(self.result.detections, None, settings)
        athlete = self.result.athlete
        by_hand = athlete.track_id if athlete.raw != automatic.raw else None
        try:
            export_raw_data(self._repository.directory(self.analysis_id), target, by_hand)
        except StorageError as e:
            raise report(e, f"Exporting raw data of {self.analysis_id}") from e
