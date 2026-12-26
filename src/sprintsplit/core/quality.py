"""Checks a recording against the capture recommendations and summarises how reliable the poses are."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from sprintsplit.core.calibration import Calibration
from sprintsplit.core.contacts import leg_length
from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.geometry import Rect2
from sprintsplit.core.model import Joint, PoseSequence, Side
from sprintsplit.core.serialization import JSONObject, read_field, read_float, read_list, read_object


class QualityIssue(StrEnum):
    """A warning about the recording; nothing is blocked."""

    FRAME_RATE_TOO_LOW = "frameRateTooLow"
    """Below 60 fps: contact times and touchdown frames are very coarse."""
    FRAME_RATE_BELOW_RECOMMENDED = "frameRateBelowRecommended"
    """60 to 99 fps: usable, but 120+ recommended."""
    ATHLETE_TOO_SMALL = "athleteTooSmall"
    LOW_COVERAGE = "lowCoverage"
    """Many frames without a detected athlete, those before they ran into the picture and after they left it
    not counted."""
    LOW_CONFIDENCE = "lowConfidence"
    """Low mean keypoint confidence (blur, darkness, occlusion)."""
    LEGS_OFTEN_MISSING = "legsOftenMissing"
    DETECTION_ERRORS = "detectionErrors"
    """Pose detection failed with an error in a noticeable share of the frames."""
    CAMERA_MOVES = "cameraMoves"
    """Panning, zooming or shaking: calibration and distances are unreliable."""


_SMALL = 0.08
"""Length of the athlete's leg (thigh and shank) as a share of the picture's height below which they are too
small: upright they fill about a seventh of it, some 14 m from a phone. Measured on 35 clips: at 0.09 to 0.1
(12 m) the joints are found as precisely, in leg lengths, as at 0.2, and the top speed was that of a 1080
Sprint; the two clips at 0.065 were the ones in which the clean-up mistook a foot. The leg and not the whole
height: in the blocks an athlete is little more than half as high."""


_AT_ONCE = 0.2
"""Seconds after the first and before the last pose over which it is judged whether the athlete runs."""
_RUNS, _RUNS_IN = 1.5, 4.0
"""Their own heights per second an athlete running in or out moves at least, and one running in who is clear
of the edge already (`_CLEAR`). Measured on 35 clips: running in at top speed 4.7 to 9 (less while the edge
cuts the box), coming out of the blocks near the edge at most 3.1: not seen before, those are a gap."""
_CLEAR = 0.1
"""Distance from the edge, in their own heights, from which on the edge does not cut the athlete's box."""


def _present(raw: PoseSequence) -> int:
    """In how many frames the athlete should be in the picture: from where they ran in to where they ran out,
    seen first or last within their own height of the edge there and running; else from the first or to the
    last."""
    boxes = [(i, b) for i, f in enumerate(raw.frames) if f.pose is not None and (b := f.pose.bounding_box)]
    if not boxes:
        return len(raw.frames)
    (first, entering), (last, leaving) = boxes[0], boxes[-1]
    rightward = leaving.center.x > entering.center.x
    behind = entering.min_x if rightward else raw.image_width - entering.max_x
    ahead = raw.image_width - leaving.max_x if rightward else leaving.min_x
    times = raw.times

    def runs(near: list[tuple[int, Rect2]], height: float, speed: float) -> bool:
        (i, one), (j, other) = near[0], near[-1]
        took = times[j] - times[i]
        return bool(took > 0 and abs(other.center.x - one.center.x) >= speed * height * took)

    start = [(i, b) for i, b in boxes if times[i] - times[first] <= _AT_ONCE]
    finish = [(i, b) for i, b in boxes if times[last] - times[i] <= _AT_ONCE]
    needed = _RUNS if behind < _CLEAR * entering.height else _RUNS_IN
    begin = first if behind < entering.height and runs(start, entering.height, needed) else 0
    end = last + 1 if ahead < leaving.height and runs(finish, leaving.height, _RUNS) else len(raw.frames)
    return end - begin


def frame_rate_issue(frames_per_second: float) -> QualityIssue | None:
    """In real time. A little below 60 and 100, as 59.94 fps are meant too."""
    if frames_per_second < 59:
        return QualityIssue.FRAME_RATE_TOO_LOW
    return QualityIssue.FRAME_RATE_BELOW_RECOMMENDED if frames_per_second < 99 else None


_FRAME_RATE_PENALTY = {QualityIssue.FRAME_RATE_TOO_LOW: 0.35, QualityIssue.FRAME_RATE_BELOW_RECOMMENDED: 0.1}


@dataclass(frozen=True, slots=True)
class RecordingQuality:
    """Quality assessment of a recording; `score` runs from 0 (unusable) to 1 (ideal)."""

    issues: tuple[QualityIssue, ...]
    score: float
    coverage: float
    """Share (0..1) of the frames that should show the athlete in which they were found."""
    mean_confidence: float
    failed_frame_ratio: float
    """Share (0..1) of frames in which pose detection failed with an error."""

    MAX_FAILED_FRAME_RATIO = 0.02
    DETECTION_ERROR_PENALTY = 0.15

    @staticmethod
    def assess(raw: PoseSequence, failed_frames: int = 0, camera_moves: bool = False) -> RecordingQuality:
        """Assesses the athlete's unprocessed poses; `failed_frames` is `RawDetections.failed_frames`."""
        penalties: dict[QualityIssue, float] = {}
        if (slow := frame_rate_issue(raw.frame_rate)) is not None:
            penalties[slow] = _FRAME_RATE_PENALTY[slow]
        poses = [f.pose for f in raw.frames if f.pose is not None]
        n = len(raw.frames)
        coverage = len(poses) / _present(raw) if n else 0.0
        if coverage < 0.8:
            penalties[QualityIssue.LOW_COVERAGE] = 0.2
        mean_confidence = sum(p.mean_confidence for p in poses) / len(poses) if poses else 0.0
        if mean_confidence < 0.5:
            penalties[QualityIssue.LOW_CONFIDENCE] = 0.2
        if raw.image_height > 0 and leg_length(raw) / raw.image_height < _SMALL:  # false without a leg
            penalties[QualityIssue.ATHLETE_TOO_SMALL] = 0.15
        legs = [j for s in Side for j in (Joint.knee(s), Joint.ankle(s))]
        present = sum(p[j] is not None for p in poses for j in legs)
        if (present / (len(poses) * len(legs)) if poses else 0.0) < 0.7:
            penalties[QualityIssue.LEGS_OFTEN_MISSING] = 0.15
        failed_ratio = min(1.0, failed_frames / n) if n else 0.0
        if failed_ratio > RecordingQuality.MAX_FAILED_FRAME_RATIO:
            penalties[QualityIssue.DETECTION_ERRORS] = RecordingQuality.DETECTION_ERROR_PENALTY
        if camera_moves:
            penalties[QualityIssue.CAMERA_MOVES] = 0.15
        score = 1.0
        for penalty in penalties.values():  # subtracted one by one (the golden values depend on the rounding)
            score -= penalty
        return RecordingQuality(
            tuple(penalties),
            max(0.0, score),
            coverage,
            mean_confidence,
            failed_ratio,
        )

    def camera_lost(self, calibration: Calibration | None) -> bool:
        """Whether the camera moved and no cones tell how: lengths and speeds are doubtful then."""
        followed = calibration is not None and bool(calibration.path)
        return QualityIssue.CAMERA_MOVES in self.issues and not followed

    def to_dict(self) -> JSONObject:
        return {
            "issues": [i.value for i in self.issues],
            "score": self.score,
            "coverage": self.coverage,
            "meanConfidence": self.mean_confidence,
            "failedFrameRatio": self.failed_frame_ratio,
        }

    @staticmethod
    def from_dict(data: object) -> RecordingQuality:
        obj = read_object(data, "RecordingQuality")
        try:
            issues = tuple(QualityIssue(str(i)) for i in read_list(read_field(obj, "issues"), "issues"))
        except ValueError as e:
            raise InvalidDataError(f"unknown quality issue: {e}") from None
        return RecordingQuality(
            issues,
            read_float(obj, "score"),
            read_float(obj, "coverage"),
            read_float(obj, "meanConfidence"),
            # Written before failure counting was introduced: no failures were recorded.
            read_float(obj, "failedFrameRatio") if "failedFrameRatio" in obj else 0.0,
        )
