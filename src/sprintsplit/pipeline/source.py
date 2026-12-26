"""Where the detections of the stage `extract_poses` come from: a video, or detections stored earlier."""

from __future__ import annotations

import itertools
import logging
import math
import statistics
from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from sprintsplit.core.camera import SAMPLE_INTERVAL, CameraTracker
from sprintsplit.core.configuration import TrackingSettings
from sprintsplit.core.geometry import Rect2
from sprintsplit.core.model import PoseCandidate
from sprintsplit.core.prospects import posed, uncut
from sprintsplit.core.serialization import JSONObject, read_float, read_int, read_object
from sprintsplit.core.tracking import RawDetections
from sprintsplit.pipeline.errors import PipelineError
from sprintsplit.pipeline.progress import CancelToken
from sprintsplit.pose.errors import InferenceError
from sprintsplit.pose.estimator import PoseEstimator
from sprintsplit.video.reader import Frame, VideoReader

logger = logging.getLogger("sprintsplit.pipeline")

_QUEUED_FRAMES = 2
"""Decoded frames waiting besides those being analysed; 1080p frames are 6 MB each."""
_LOGGED_FRAME_ERRORS = 3


@dataclass(frozen=True, slots=True)
class VideoInfo:
    """Basic properties of an analysed video file."""

    nominal_frame_rate: float
    """Frames per file second (before slow-motion correction)."""
    width: int
    """Of the upright image, as is `height`."""
    height: int
    duration: float
    """File seconds."""

    def to_dict(self) -> JSONObject:
        return {
            "nominalFrameRate": self.nominal_frame_rate,
            "width": self.width,
            "height": self.height,
            "duration": self.duration,
        }

    @staticmethod
    def from_dict(data: object) -> VideoInfo:
        obj = read_object(data, "VideoInfo")
        return VideoInfo(
            read_float(obj, "nominalFrameRate"),
            read_int(obj, "width"),
            read_int(obj, "height"),
            read_float(obj, "duration"),
        )


@dataclass(frozen=True, slots=True)
class PoseExtraction:
    """Output of the stage `extract_poses`."""

    detections: RawDetections
    video: VideoInfo | None = None
    """`None` if the detections do not come from a video file."""
    slow_motion_factor: float | None = None
    """How much slower the file plays than reality, taken out of the detections' times; `None` if the user
    did not say: then they are those of the file."""


class PoseSource(Protocol):
    """Produces the detections of the stage `extract_poses`."""

    def extract_poses(self, progress: Callable[[float], None], cancel: CancelToken) -> PoseExtraction:
        """`progress` is called with values in 0..1."""
        ...


@dataclass(frozen=True, slots=True)
class DetectionsPoseSource:
    """Detections that already exist (stored analyses, golden fixtures, tests)."""

    detections: RawDetections
    video: VideoInfo | None = None
    slow_motion_factor: float | None = None

    def extract_poses(self, progress: Callable[[float], None], cancel: CancelToken) -> PoseExtraction:
        return PoseExtraction(self.detections, self.video, self.slow_motion_factor)


class VideoPoseSource:
    """Finds the persons in every frame of a video, then the poses of those who could be the athlete
    (`core.prospects`); the others keep only their box.

    Several frames are analysed at once, a thread each; the video is decoded twice, as who could be the
    athlete shows only over the whole clip.
    """

    def __init__(
        self,
        path: Path,
        estimator: PoseEstimator,
        slow_motion_factor: float | None = None,
        frame_range: tuple[int, int] | None = None,
        tracking: TrackingSettings | None = None,
        previous_athlete: Sequence[PoseCandidate | None] = (),
    ) -> None:
        """`slow_motion_factor`: how much slower the file plays than reality (8 for 240 fps shown at 30);
        `None` to have the analysis find it.
        `frame_range`: first frame and end (exclusive) to analyse; the video stays as it is.
        `previous_athlete`: the athlete of an earlier analysis of the video (a pose per frame), who keeps
        their poses even if somebody else looks more like the athlete."""
        if slow_motion_factor is not None and not (
            math.isfinite(slow_motion_factor) and slow_motion_factor > 0
        ):
            raise PipelineError(f"slow-motion factor {slow_motion_factor} must be positive")
        self.path = path
        self.estimator = estimator
        self.slow_motion_factor = slow_motion_factor
        self.frame_range = frame_range
        self.tracking = tracking or TrackingSettings()
        self.previous_athlete = previous_athlete

    def extract_poses(self, progress: Callable[[float], None], cancel: CancelToken) -> PoseExtraction:
        """Raises `VideoError`, `InferenceError` (every frame failed) or `AnalysisCancelledError`.

        Frames that the decoder skips or whose inference fails stay empty and are counted in `failed_frames`;
        a decoding error (damaged file) aborts.
        """
        with VideoReader(self.path) as reader:
            metadata = reader.metadata
            count = metadata.frame_count
            first, end = self.frame_range or (0, count)
            if not 0 <= first < end <= count:
                raise PipelineError(f"frames {first}..{end} are outside the {count} frames of {self.path}")
            wanted = end - first
            times = tuple(t / (self.slow_motion_factor or 1) for t in metadata.frame_times)
            # One entry per frame of the video, so that indices stay aligned with the player.
            boxes: list[list[Rect2]] = [[] for _ in range(count)]
            failed: set[int] = set(range(first, end))  # until a frame is analysed
            errors = _Errors(self.path)
            camera, next_sample = CameraTracker(), 0.0
            search_in, at_once = self.estimator.persons, self.estimator.at_once
            for frame, search in _frames(reader, first, end, lambda f: search_in(f.image), at_once):
                cancel.check()
                try:
                    boxes[frame.index] = search()
                    failed.discard(frame.index)
                except InferenceError as e:
                    errors.add(frame.index, e)
                if metadata.frame_times[frame.index] >= next_sample:
                    camera.add(frame.index, frame.image, boxes[frame.index])
                    next_sample = metadata.frame_times[frame.index] + SAMPLE_INTERVAL
                progress(_SEARCH_SHARE * (frame.index - first + 1) / wanted)
            chosen = posed(boxes, times, camera.samples, self.tracking, self.previous_athlete)
            whole = uncut(boxes, times, chosen)
            people: list[tuple[PoseCandidate, ...]] = [()] * count
            unposed: list[tuple[Rect2, ...]] = [()] * count
            needed = [f for f in range(first, end) if any(chosen[f]) and f not in failed]

            def poses(frame: Frame) -> list[PoseCandidate]:
                return self.estimator.poses(frame.image, whole[frame.index])

            if needed:
                for frame, estimate in _frames(reader, needed[0], needed[-1] + 1, poses, at_once):
                    cancel.check()
                    if frame.index not in failed:
                        try:
                            people[frame.index] = tuple(estimate())
                        except InferenceError as e:
                            errors.add(frame.index, e)
                            failed.add(frame.index)
                    done = (frame.index - needed[0] + 1) / (needed[-1] - needed[0] + 1)
                    progress(_SEARCH_SHARE + (1 - _SEARCH_SHARE) * done)
            for f in range(first, end):
                if f not in failed:
                    unposed[f] = tuple(b for b, pose in zip(boxes[f], chosen[f], strict=True) if not pose)
                else:
                    people[f] = ()
        if len(failed) == wanted:
            raise InferenceError(f"pose detection failed in all {wanted} frames: {errors.first}")
        if failed:
            logger.error("%d of %d frames of %s could not be analysed", len(failed), wanted, self.path)
        intervals = [b - a for a, b in itertools.pairwise(times)]
        # The median interval is robust against dropped frames.
        frame_rate = (
            1 / statistics.median(intervals)
            if intervals
            else metadata.nominal_frame_rate * (self.slow_motion_factor or 1)
        )
        detections = RawDetections(
            times,
            tuple(people),
            frame_rate,
            float(metadata.upright_width),
            float(metadata.upright_height),
            len(failed),
            None if (first, end) == (0, count) else (first, end),
            tuple(camera.samples),
            tuple(unposed),
        )
        info = VideoInfo(
            metadata.nominal_frame_rate, metadata.upright_width, metadata.upright_height, metadata.duration
        )
        return PoseExtraction(detections, info, self.slow_motion_factor)


def pose_person(
    path: Path,
    estimator: PoseEstimator,
    boxes: Mapping[int, Rect2],
    progress: Callable[[float], None],
    cancel: CancelToken,
) -> dict[int, PoseCandidate]:
    """The poses of a person left without (their `boxes` by frame, from `RawDetections.unposed_track`) in the
    video at `path`. Raises `VideoError`, `InferenceError` or `AnalysisCancelledError`."""
    if not boxes:
        return {}
    first, last = min(boxes), max(boxes)

    def wanted(frame: Frame) -> list[Rect2]:
        return [box] if (box := boxes.get(frame.index)) is not None else []

    poses: dict[int, PoseCandidate] = {}
    with VideoReader(path) as reader:
        for frame, estimate in _frames(
            reader, first, last + 1, lambda f: estimator.poses(f.image, wanted(f)), estimator.at_once
        ):
            cancel.check()
            if frame.index in boxes:
                (poses[frame.index],) = estimate()
            progress((frame.index - first + 1) / (last - first + 1))
    return poses


_SEARCH_SHARE = 0.7
"""Share of the time the person search takes, the rest goes to the poses. shortcut: a typical clip's."""


def _frames[T](
    reader: VideoReader, first: int, end: int, analyse: Callable[[Frame], T], at_once: int
) -> Generator[tuple[Frame, Callable[[], T]]]:
    """The frames from `first` to `end` (exclusive) in order, each with a function that returns what `analyse`
    makes of it or raises its error; `at_once` of them are analysed at the same time, ahead of the caller."""
    ahead: deque[tuple[Frame, Callable[[], T]]] = deque()
    pool = ThreadPoolExecutor(at_once, thread_name_prefix="inference")
    try:
        for frame in itertools.takewhile(lambda f: f.index < end, reader.frames(first)):
            ahead.append((frame, pool.submit(analyse, frame).result))
            if len(ahead) >= at_once + _QUEUED_FRAMES:
                yield ahead.popleft()
        while ahead:
            yield ahead.popleft()
    finally:
        pool.shutdown(cancel_futures=True)


class _Errors:
    """Logs the first errors of the frames that could not be analysed."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.count = 0
        # Text only: an exception would keep its frame and model inputs alive through the traceback.
        self.first = ""

    def add(self, index: int, error: InferenceError) -> None:
        self.count += 1
        self.first = self.first or str(error)
        if self.count <= _LOGGED_FRAME_ERRORS:
            logger.error("Frame %d of %s: %s", index, self.path, error)
