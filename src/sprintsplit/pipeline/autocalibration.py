"""The automatic calibration of an analysis (stage `calibrate`): looks for cones and lane lines in the first
analysed frame, or with a panning camera in the one that shows most cones, and saves what it finds with the
calibration that follows from it."""

from __future__ import annotations

import dataclasses
import itertools
import logging
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.autocalibration import AutoCalibration, calibrate
from sprintsplit.core.camera import pans
from sprintsplit.core.conepath import Spots, around, frames_to_search, nearest, search, sparsely
from sprintsplit.core.features import SMALLEST_PERSON, CalibrationFeatures, find_features
from sprintsplit.core.focal import focal_from_35mm
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.lens import Lens
from sprintsplit.pipeline.errors import PipelineError
from sprintsplit.pipeline.progress import CancelToken, PipelineProgress, PipelineStage, ProgressCallback
from sprintsplit.pipeline.result import AnalysisResult
from sprintsplit.storage.repository import AUTO_CALIBRATION, CALIBRATION, AnalysisRepository
from sprintsplit.video.metadata import VideoMetadata
from sprintsplit.video.reader import Frame, VideoReader

logger = logging.getLogger("sprintsplit.pipeline")


def load_auto_calibration(repository: AnalysisRepository, analysis_id: str) -> AutoCalibration | None:
    """`None` if there is none; an unreadable file is set aside. Raises `StorageError`."""
    return repository.load_optional(AUTO_CALIBRATION, analysis_id)


def recalibrate(
    result: AnalysisResult,
    features: CalibrationFeatures,
    lane_width: float,
    recorded: str | None,
    body_height: float | None,
) -> AutoCalibration:
    detections = result.detections
    return calibrate(
        features,
        result.athlete.raw,
        detections.detections,
        detections.camera,
        lane_width,
        recorded,
        body_height,
    )


def video_focal(metadata: VideoMetadata) -> float | None:
    """The camera's focal length in pixels of the upright picture, as the recording names it."""
    equivalent = metadata.focal_length_35mm
    if equivalent is None:
        return None
    return focal_from_35mm(equivalent, metadata.upright_width, metadata.upright_height)


_LENSES = {("Apple iPhone 16 Pro Max", 25.0, 1920): (0.054, -0.037)}
"""How a phone bends its video (`core.lens.Lens`), by device, 35-mm equivalent focal length and the longer
side of the picture. Only what was measured: in 4K the same phone bends it differently, less."""
_LENS_FRAME_RATE = 100.0
"""Frames per second from which `_LENSES` were measured (120 fps): at fewer the phone may crop otherwise."""


def video_lens(metadata: VideoMetadata) -> Lens | None:
    """How the camera bends the picture, if this kind of recording was measured."""
    width, height = metadata.upright_width, metadata.upright_height
    known = _LENSES.get((metadata.device or "", metadata.focal_length_35mm or 0.0, max(width, height)))
    if known is None or metadata.nominal_frame_rate < _LENS_FRAME_RATE:
        return None
    return Lens(*known, width, height)


@dataclass(frozen=True, slots=True)
class CalibrationScene:
    """What stage `calibrate` takes besides the analysis: the picture it looks in and what the recording and
    the user tell."""

    image: NDArray[np.uint8] | None
    """The frame `frame_index`, upright RGB; `None` if the features of `previous` were edited by hand."""
    focal: float | None
    """The camera's focal length in pixels, as the recording names it."""
    recorded: str | None
    lane_width: float
    """Metres."""
    body_height: float | None
    """The athlete's, metres, from their profile."""
    previous: AutoCalibration | None = None
    """The automatic calibration of an earlier run: points removed by hand stay removed."""
    lens: Lens | None = None
    """How the camera bends the picture, if known."""
    frame_index: int = 0
    spots: Spots = dataclasses.field(default_factory=dict)
    """With a panning camera: by frame, what looks like cones."""


_SEARCHERS = 4
"""Pictures searched for cones at once, at most: more only take memory."""


SEARCH_SHARE = 0.7
"""Share of the stage's time the search for cones in many pictures takes. shortcut: a typical clip's."""


def _find_spots(
    reader: VideoReader, result: AnalysisResult, progress: ProgressCallback | None, cancel: CancelToken
) -> tuple[Spots, int | None]:
    """What looks like cones in the frames of a panned clip that show the athlete near, and the frame with the
    most cones in both rows, else the one that shows the athlete tallest; `None` without the athlete."""
    detections = result.detections
    wanted = frames_to_search(result.athlete.raw, detections.frame_rate)
    if not wanted:
        return {}, None

    def searched(frame: Frame) -> tuple[int, tuple[int, tuple[Vector2, ...]]]:
        index = frame.index
        foot, tall = wanted[index]
        people = [b for p in detections.detections[index] if (b := p.bounding_box)]
        people += detections.unposed[index] if index < len(detections.unposed) else ()
        seen, count = search(
            frame.image, [b for b in people if b.height >= SMALLEST_PERSON * tall], foot, tall
        )
        return index, (count, seen)

    workers = min(_SEARCHERS, os.cpu_count() or 1)
    found: dict[int, tuple[int, tuple[Vector2, ...]]] = {}

    def search_all(frames: Sequence[int], start: float, end: float) -> None:
        """Reports progress from `start` to `end`."""
        missing = {f for f in frames if f not in found}
        if not missing:
            return
        inside = itertools.takewhile(lambda f: f.index <= max(missing), reader.frames(min(missing)))
        pictures = (f for f in inside if f.index in missing)
        done = 0
        for some in itertools.batched(pictures, workers, strict=False):  # not all pictures in memory at once
            cancel.check()
            found.update(pool.map(searched, some))
            done += len(some)
            if progress is not None:
                share = start + (end - start) * done / len(missing)
                progress(PipelineProgress(PipelineStage.CALIBRATE, SEARCH_SHARE * share))

    def best() -> int:
        return max(found, key=lambda i: (found[i][0], wanted[i][1]))

    with ThreadPoolExecutor(workers) as pool:
        frames, first = sorted(wanted), sparsely(sorted(wanted))
        if first is not None:
            search_all(first, 0.0, 0.2)
            if found:
                frames = nearest(frames, best())
        search_all(frames, 0.0 if first is None else 0.2, 1.0)
    if not found:
        return {}, None
    return {i: found[i][1] for i in frames if i in found}, best()


def read_scene(
    video: Path,
    result: AnalysisResult,
    lane_width: float,
    body_height: float | None,
    previous: AutoCalibration | None = None,
    progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
) -> CalibrationScene:
    """The scene of `result`'s video; slow with a panning camera. Raises `VideoError` or
    `AnalysisCancelledError`."""
    detections = result.detections
    frame = (detections.analysed_range or (0, 0))[0]
    spots: Spots = {}
    with VideoReader(video) as reader:
        metadata = reader.metadata
        edited = previous is not None and previous.features.edited
        if not edited and pans(detections.camera, detections.image_width):
            spots, best = _find_spots(reader, result, progress, cancel or CancelToken())
            frame = frame if best is None else best
        image = None if edited else reader.frame(frame).image
    return CalibrationScene(
        image,
        video_focal(metadata),
        metadata.creation_time,
        lane_width,
        body_height,
        previous,
        video_lens(metadata),
        frame,
        spots,
    )


def auto_calibrate(result: AnalysisResult, scene: CalibrationScene) -> AutoCalibration:
    """Calibrates `result` by itself; a calibration from features edited by hand keeps them. Slow (seconds).
    Raises `PipelineError` without a picture to look in."""
    previous = scene.previous
    if previous is not None and previous.features.edited:
        features = dataclasses.replace(previous.features, focal=scene.focal, lens=scene.lens)
    elif scene.image is None:
        raise PipelineError("calibrating needs a picture of the video")
    else:
        detections, athlete = result.detections, result.athlete.raw
        if scene.spots:  # they show in another size elsewhere
            athlete = around(athlete, scene.frame_index, detections.frame_rate)
        features = find_features(
            scene.image,
            detections.detections,
            detections.camera,
            scene.frame_index,
            scene.focal,
            athlete,
            scene.lane_width,
            detections.unposed,
            scene.lens,
        )
        features = dataclasses.replace(features, spots=scene.spots)
    return recalibrate(result, features, scene.lane_width, scene.recorded, scene.body_height)


def save_auto_calibration(
    repository: AnalysisRepository, analysis_id: str, found: AutoCalibration, replace_any: bool = True
) -> None:
    """Saves what was found and its calibration. Without one, an older calibration is removed only if
    `replace_any` (it came from the automatic one too). Raises `StorageError`."""
    if found.calibration is not None:
        repository.save(analysis_id, (AUTO_CALIBRATION, found), (CALIBRATION, found.calibration))
        return
    repository.save(analysis_id, (AUTO_CALIBRATION, found))
    if replace_any:
        repository.remove(CALIBRATION, analysis_id)
