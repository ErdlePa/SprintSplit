"""The stick figure alone, seen exactly from the side: the poses on the athlete's plane (`core.perspective`)
drawn on a plain background with the ground and a line every metre, by a camera that runs along.

Between the keyframes the figure is drawn smoother than the poses are measured, so that the keypoints'
noise does not make its lines flicker; towards each keyframe it blends into the measured pose, so that there
the angles drawn are those shown.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen

from sprintsplit.app.review.image_space import ImageSpace
from sprintsplit.app.review.overlay import Marks, OverlayRenderer
from sprintsplit.app.review.video_export import Overlay, VideoOptions, annotate, pixels, write_images
from sprintsplit.app.support import style
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.model import Joint, PoseCandidate, PoseFrame, PoseSequence, Side
from sprintsplit.core.smoothing import TrajectorySmoother
from sprintsplit.pipeline.progress import CancelToken
from sprintsplit.video.errors import EncodeError
from sprintsplit.video.writer import VideoWriter

VISIBLE_HEIGHT = 2.5
"""Metres from the bottom of the picture to its top."""
GROUND_SHARE = 0.12
"""Of the picture's height below the ground."""
FOLLOW_WINDOW = 0.6
"""Seconds the camera averages the athlete's position over, so that it runs along smoothly (the width of a
Gaussian weight, four standard deviations)."""
DEFAULT_SHORT_SIDE = 1080
FLOOR_PERCENTILE = 25
"""Of the lowest foot point per frame: in the flight phases of a sprint both feet are up, and the lowest
frames of a contact are mostly the keypoints' noise."""
FLOOR_WINDOW = 1.0
"""Seconds around a frame the ground is taken from: a calibration a little off tilts the plane."""
_FEET = tuple(j for side in Side for j in (Joint.ankle(side), Joint.heel(side), Joint.big_toe(side)))
DISPLAY_CUTOFF = 6.0
"""Hz the drawn poses are smoothed with between the keyframes (the analysis keeps its own smoothing)."""
KEYFRAME_BLEND = 0.05
"""Seconds (a standard deviation) over which the drawing blends into the measured pose at a keyframe."""
MINIMUM_RATE = 30.0
"""Images a second the animation has at least, however much it is slowed down: in between the frames the
figure is drawn where it is on its way from one to the next."""
HAND_REACH = 0.05
"""Metres the fingers on the ground reach beyond the wrist in the set position: the start line lies there."""


@dataclass(frozen=True)
class Stage:
    """Where the athlete's plane shows in the picture of each frame: positions in pixels, y up, as the
    overlay draws them."""

    width: int
    height: int
    centres: Sequence[float]
    """Metres along the lane in the middle of the picture, per frame of the animation."""
    mirrored: bool
    """Whether metres along the lane run leftward, as in the video."""
    start: float = 0.0
    """Metres along the lane labelled 0 m: the start line, else where the hips were first."""
    sign: int = 1
    """-1 if the athlete runs towards smaller metres along the lane: the labels count the way run."""
    floors: Sequence[float] = ()
    """Height on the plane (metres) drawn as the ground, per frame: where the feet stand, which a calibration
    a little off does not quite put at 0; empty for 0."""
    poses: Sequence[PoseCandidate | None] = ()
    """The poses as drawn (on the plane, `calmed`), per frame."""

    @property
    def pixels_per_metre(self) -> float:
        return self.height / VISIBLE_HEIGHT

    @property
    def ground(self) -> float:
        return GROUND_SHARE * self.height

    def point(self, point: Vector2, position: float) -> Vector2:
        """A point of the plane (metres) in the picture of the animation's frame `position`; between two
        frames, on the way from one to the next."""
        ahead = (point.x - _at(self.centres, position)) * (-1 if self.mirrored else 1)
        up = point.y - (_at(self.floors, position) if self.floors else 0.0)
        return Vector2(
            self.width / 2 + ahead * self.pixels_per_metre, self.ground + up * self.pixels_per_metre
        )

    def pose(self, pose: PoseCandidate | None, position: int) -> PoseCandidate | None:
        if pose is None:
            return None
        joints = {
            j: dataclasses.replace(k, position=self.point(k.position, position))
            for j, k in pose.joints.items()
        }
        return PoseCandidate(joints)


def _at(values: Sequence[float], position: float) -> float:
    return float(np.interp(position, np.arange(len(values)), values))


def follow(
    sequence: PoseSequence,
    mirrored: bool,
    sign: int = 1,
    short_side: int | None = None,
    keyframes: Sequence[float] = (),
    window: float = FOLLOW_WINDOW,
    start: float | None = None,
) -> Stage:
    """A 16:9 stage whose camera keeps the hips of `sequence` (on the plane, metres) in the middle, averaged
    over `window` seconds; where they are not seen it holds its place. The ground is where the lowest foot
    usually is, around each frame. The poses are drawn `calmed` towards the times `keyframes`; `start` is
    labelled 0 m."""
    sequence = calmed(sequence, keyframes)
    poses = [f.pose for f in sequence.frames]
    height = (short_side or DEFAULT_SHORT_SIDE) // 2 * 2
    width = round(height * 16 / 9 / 2) * 2
    times = sequence.times
    hips = np.array(
        [np.nan if f.pose is None or (h := f.pose.hip_center) is None else h.x for f in sequence.frames]
    )
    seen = np.isfinite(hips)
    if not seen.any():
        return Stage(width, height, [0.0] * len(hips), mirrored, start or 0.0, sign, (), poses)
    lowest = np.array(
        [
            min(feet)
            if f.pose is not None and (feet := [p.y for j in _FEET if (p := f.pose.position(j)) is not None])
            else np.nan
            for f in sequence.frames
        ]
    )
    filled = np.interp(times, times[seen], hips[seen])
    centres = _smoothed(times, filled, window / 4)
    # Each frame's ground from the feet around it, then smoothed: frames entering and leaving the window
    # must not make it jump.
    floors = np.full(len(times), np.nan)
    for i, time in enumerate(times):
        feet = lowest[(np.abs(times - time) <= FLOOR_WINDOW / 2) & np.isfinite(lowest)]
        floors[i] = np.percentile(feet, FLOOR_PERCENTILE) if len(feet) else np.nan
    known = np.isfinite(floors)
    ground = (
        _smoothed(times, np.interp(times, times[known], floors[known]), FLOOR_WINDOW / 4)
        if known.any()
        else []
    )
    origin = float(filled[0]) if start is None else start
    return Stage(width, height, centres, mirrored, origin, sign, ground, poses)


def start_line(pose: PoseCandidate | None, sign: int) -> float | None:
    """Where the start line lies along the lane (metres): just ahead of the hands in the set position `pose`,
    running towards larger metres if `sign` is 1. `None` without a wrist."""
    hands = (
        [] if pose is None else [p.x for side in Side if (p := pose.position(Joint.wrist(side))) is not None]
    )
    return None if not hands else max(hands, key=lambda x: x * sign) + sign * HAND_REACH


def _smoothed(times: NDArray[np.float64], values: NDArray[np.float64], sigma: float) -> list[float]:
    """With Gaussian weights of the standard deviation `sigma` (seconds): they change smoothly with time, so
    the result does too."""
    weights = np.exp(-0.5 * ((times[:, None] - times[None, :]) / sigma) ** 2)
    return [float(v) for v in weights @ values / weights.sum(axis=1)]


def calmed(
    sequence: PoseSequence, keyframes: Sequence[float], cutoff: float = DISPLAY_CUTOFF
) -> PoseSequence:
    """Smoothed with `cutoff`, blending back into the poses as they are at the times `keyframes`."""
    smooth = TrajectorySmoother(cutoff).apply(sequence)
    marks = np.array(keyframes, dtype=float)

    def blended(measured: PoseFrame, calm: PoseFrame) -> PoseFrame:
        if measured.pose is None or calm.pose is None or not len(marks):
            return calm
        exact = float(np.exp(-0.5 * (np.min(np.abs(marks - measured.time)) / KEYFRAME_BLEND) ** 2))
        joints = {
            joint: dataclasses.replace(
                keypoint, position=keypoint.position * exact + calm.pose.joints[joint].position * (1 - exact)
            )
            if joint in calm.pose.joints
            else keypoint
            for joint, keypoint in measured.pose.joints.items()
        }
        return dataclasses.replace(measured, pose=PoseCandidate(joints))

    frames = tuple(blended(a, b) for a, b in zip(sequence.frames, smooth.frames, strict=True))
    return dataclasses.replace(sequence, frames=frames)


def render_side_view(
    source: Path,
    target: Path,
    stage: Stage,
    overlays: Sequence[Overlay],
    times: Sequence[float],
    options: VideoOptions,
    cancel: CancelToken,
    progress: Callable[[int], None],
) -> None:
    """One image per overlay (already on the stage) at the given times, and as many in between as it takes
    to show `MINIMUM_RATE` images a second when slowed down; `progress` gets the overlays done. Raises
    `VideoError`, `AnalysisCancelledError`; the target is only touched on success, never if it is the video
    `source`."""
    if target.exists() and target.samefile(source):
        raise EncodeError(f"{target} is the source video")
    if not overlays:
        raise EncodeError(f"{target}: nothing to show")
    space = ImageSpace(stage.width, stage.height, stage.width, stage.height)
    renderer = OverlayRenderer()
    rate = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 30.0
    steps = max(1, math.ceil(MINIMUM_RATE * options.slowdown / rate - 1e-9))

    def draw(overlay: Overlay, position: float) -> NDArray[np.uint8]:
        image = QImage(stage.width, stage.height, QImage.Format.Format_RGB888)
        painter = QPainter(image)
        background(painter, stage, position)
        annotate(painter, space, overlay, renderer, options.watermark)
        painter.end()
        return pixels(image)

    def images() -> Iterable[tuple[float, NDArray[np.uint8], bool]]:
        for position, (overlay, time) in enumerate(zip(overlays, times, strict=True)):
            yield time, draw(overlay, position), overlay.keyframe
            if position + 1 < len(overlays):
                after, next_time = overlays[position + 1], times[position + 1]
                for step in range(1, steps):
                    share = step / steps
                    at = time + share * (next_time - time)
                    nearer, place = (overlay, position) if share < 0.5 else (after, position + 1)
                    if nearer.keyframe and not options.hold_keyframes:
                        # Not held: shown, angles and all, as long as a frame lasts, as without images
                        # in between.
                        yield at, draw(nearer, place), False
                        continue
                    yield at, draw(_between(overlay, after, share), position + share), False

    with VideoWriter(target, stage.width, stage.height, rate * steps / options.slowdown) as writer:
        write_images(writer, images(), options, cancel, lambda done: progress(math.ceil(done / steps)))
        writer.finish(cancel.check)


def _between(before: Overlay, after: Overlay, share: float) -> Overlay:
    """The figure `share` of its way from one frame's overlay to the next's. The angles belong to a keyframe
    and stay with it; the caption is the one before, unless that names a keyframe and the one after does
    not."""
    nearer = before if share < 0.5 else after
    pose = (
        nearer.pose
        if before.pose is None or after.pose is None
        else PoseCandidate(
            {
                joint: dataclasses.replace(
                    keypoint,
                    position=keypoint.position * (1 - share) + after.pose.joints[joint].position * share,
                )
                for joint, keypoint in before.pose.joints.items()
                if joint in after.pose.joints
            }
        )
    )
    centre = (
        nearer.center_of_mass
        if before.center_of_mass is None or after.center_of_mass is None
        else before.center_of_mass * (1 - share) + after.center_of_mass * share
    )
    caption = after.caption if before.keyframe and not after.keyframe else before.caption
    return Overlay(pose, centre, Marks(speed=nearer.marks.speed), caption)


def background(painter: QPainter, stage: Stage, position: float) -> None:
    """The plain background, the ground and a line every metre, labelled with the way from the start."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.fillRect(0, 0, stage.width, stage.height, QColor(style.NAVY))
    ground = stage.height - stage.ground
    per_metre = stage.pixels_per_metre
    centre = _at(stage.centres, position)
    half = stage.width / 2 / per_metre
    font = QFont(painter.font())
    font.setPixelSize(max(12, round(stage.height / 45)))
    painter.setFont(font)
    first, last = (
        int(np.floor((centre - half - stage.start) * 2)),
        int(np.ceil((centre + half - stage.start) * 2)),
    )
    for half_metres in range(first, last + 1):
        x = stage.point(Vector2(stage.start + half_metres / 2, 0), position).x
        if half_metres % 2:
            painter.setPen(QPen(QColor(style.NAVY_BORDER), 2))
            painter.drawLine(QPointF(x, ground), QPointF(x, ground + stage.ground / 6))
            continue
        painter.setPen(QPen(QColor(style.NAVY_LINE), 2))
        painter.drawLine(QPointF(x, 0), QPointF(x, ground))
        painter.setPen(QColor(style.TEXT_SUBTLE))
        label = QRectF(x - per_metre / 2, ground + stage.ground / 7, per_metre, stage.ground / 3)
        painter.drawText(
            label,
            Qt.AlignmentFlag.AlignCenter,
            MeasurementFormatting.number(half_metres // 2 * stage.sign, 0, "m"),
        )
    painter.setPen(QPen(QColor(style.ON_NAVY_MUTED), 3))
    painter.drawLine(QPointF(0, ground), QPointF(stage.width, ground))
    painter.restore()
