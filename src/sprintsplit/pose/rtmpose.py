"""RTMDet (persons) and RTMPose Halpe-26 (joints) with ONNX Runtime, top-down.

Pre- and post-processing follow the models' `pipeline.json`: the detector takes a letterboxed 320x320 BGR
image, the pose model an RGB crop of one person (box padded by 25 %, widened to 3:4, 192x256) and answers with
one score per column and row for every joint (SimCC, two bins per pixel).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime
from numpy.typing import NDArray

from sprintsplit.core.configuration import DetectionSettings
from sprintsplit.core.geometry import Rect2, Vector2
from sprintsplit.core.model import Joint, Keypoint, PoseCandidate
from sprintsplit.pose.errors import InferenceError, ModelLoadError
from sprintsplit.pose.estimator import PROVIDERS
from sprintsplit.pose.models import PERSON_DETECTOR, POSE_MODEL

logger = logging.getLogger("sprintsplit.pose")

HALPE26: tuple[Joint | None, ...] = (
    Joint.NOSE, Joint.LEFT_EYE, Joint.RIGHT_EYE, Joint.LEFT_EAR, Joint.RIGHT_EAR,
    Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER, Joint.LEFT_ELBOW, Joint.RIGHT_ELBOW,
    Joint.LEFT_WRIST, Joint.RIGHT_WRIST, Joint.LEFT_HIP, Joint.RIGHT_HIP,
    Joint.LEFT_KNEE, Joint.RIGHT_KNEE, Joint.LEFT_ANKLE, Joint.RIGHT_ANKLE,
    None,  # top of the head
    Joint.NECK, Joint.ROOT,
    Joint.LEFT_BIG_TOE, Joint.RIGHT_BIG_TOE, Joint.LEFT_SMALL_TOE, Joint.RIGHT_SMALL_TOE,
    Joint.LEFT_HEEL, Joint.RIGHT_HEEL,
)  # fmt: skip
"""`Joint` per keypoint index of the model."""

_DETECTOR_SIZE = (320, 320)
"""Height, width."""
_POSE_SIZE = (256, 192)
_BOX_PADDING = 1.25
_BINS_PER_PIXEL = 2.0
_PADDING_VALUE = 114.0
_BAND = 32
"""Rows of a model's input sampled at a time."""
_CUT_MARGIN = 4
"""Pixels from a border of a tile within which a box counts as cut off there."""
_DETECTOR_MEAN = np.array([103.53, 116.28, 123.675], dtype=np.float32)  # BGR
_DETECTOR_STD = np.array([57.375, 57.12, 58.395], dtype=np.float32)
_POSE_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)  # RGB
_POSE_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


class RtmPoseEstimator:
    """`PoseEstimator` with RTMDet-nano and RTMPose-m (Halpe-26)."""

    def __init__(
        self,
        settings: DetectionSettings | None = None,
        provider: str = "cpu",
        threads: int | None = None,
        model_directory: Path | None = None,
    ) -> None:
        """`provider` is a key of `PROVIDERS`; `threads` limits the CPU threads (default: all cores).

        Raises `ModelMissingError` or `ModelLoadError`.
        """
        self.settings = settings or DetectionSettings()
        name = PROVIDERS.get(provider)
        if name is None or name not in onnxruntime.get_available_providers():
            raise ModelLoadError(
                f"execution provider {provider!r} is not available: {onnxruntime.get_available_providers()}"
            )
        # The CPU provider stays as fallback for operators the chosen one lacks.
        providers = list(dict.fromkeys([name, PROVIDERS["cpu"]]))
        detector, pose = PERSON_DETECTOR.require(model_directory), POSE_MODEL.require(model_directory)
        # On the CPU several pictures at once, a thread each, are faster than one picture on all of them.
        # Other providers get one picture at a time: not all of them take several.
        on_cpu = providers == [PROVIDERS["cpu"]]
        self.at_once = threads or os.cpu_count() or 1 if on_cpu else 1
        self._detector = _session(detector, providers, 1 if on_cpu else threads)
        self._pose = _session(pose, providers, 1 if on_cpu else threads)

    def persons(self, image: NDArray[np.uint8]) -> list[Rect2]:
        height, width = image.shape[:2]
        looks = [self._look(image, region) for region in ((0, 0, width, height), *self._tiles(width, height))]
        return [
            Rect2(float(left), height - float(bottom), float(right), height - float(top))
            for left, top, right, bottom in self._found(looks, width, height)
        ]

    def poses(self, image: NDArray[np.uint8], boxes: Sequence[Rect2]) -> list[PoseCandidate]:
        # Exact: the detector's float32 coordinates survive the flip and back in float64.
        height = image.shape[0]
        return [
            self._pose_of(_crop(image, (b.min_x, height - b.max_y, b.max_x, height - b.min_y)), height)
            for b in boxes
        ]

    def estimate(self, image: NDArray[np.uint8]) -> list[PoseCandidate]:
        """Everybody's pose."""
        return self.poses(image, self.persons(image))

    def _tiles(self, width: int, height: int) -> list[tuple[int, int, int, int]]:
        return _tiles(width, height, self.settings.tile_share)

    def _found(self, looks: Sequence[_Look], width: int, height: int) -> NDArray[np.float32]:
        """The persons in the whole picture and in its tiles, one box per person."""
        found = []
        for look in looks:
            left, top, right, bottom = look.region
            shift = np.array((left, top, left, top, 0), dtype=np.float32)
            boxes = self._detect(look, right - left, bottom - top) + shift
            # Someone cut off at a border inside the picture is whole in another look.
            cut = (
                ((left > 0) & (boxes[:, 0] < left + _CUT_MARGIN))
                | ((top > 0) & (boxes[:, 1] < top + _CUT_MARGIN))
                | ((right < width) & (boxes[:, 2] > right - _CUT_MARGIN))
                | ((bottom < height) & (boxes[:, 3] > bottom - _CUT_MARGIN))
            )
            found.append(boxes[~cut])
        return _suppress(
            np.concatenate(found),
            self.settings.maximum_box_overlap,
            self.settings.maximum_box_containment,
        )

    @staticmethod
    def _look(image: NDArray[np.uint8], region: tuple[int, int, int, int]) -> _Look:
        """The detector's input for `region` `(left, top, right, bottom)` of `image`: letterboxed."""
        left, top, right, bottom = region
        part = image[top:bottom, left:right]
        height, width = part.shape[:2]
        ratio = min(_DETECTOR_SIZE[0] / height, _DETECTOR_SIZE[1] / width)
        resized = (round(height * ratio), round(width * ratio))
        canvas = np.full((*_DETECTOR_SIZE, 3), _PADDING_VALUE, dtype=np.float32)
        # Pixel centres of the small image, mapped into the large one.
        canvas[: resized[0], : resized[1]] = _sample(
            part, resized, scale=(1 / ratio, 1 / ratio), offset=(0.5 / ratio - 0.5, 0.5 / ratio - 0.5)
        )
        return _Look(_batch((canvas[..., ::-1] - _DETECTOR_MEAN) / _DETECTOR_STD), ratio, region)

    def _detect(self, look: _Look, width: int, height: int) -> NDArray[np.float32]:
        """Rows `(left, top, right, bottom, score)` of the persons the detector sees in the look's region of
        size `width` × `height`, relative to the region."""
        detections = _run(self._detector, look.input)[0][0]
        found = detections[detections[:, 4] >= self.settings.minimum_person_score, :5].copy()
        found[:, :4] = np.clip(found[:, :4] / look.ratio, 0, [width, height, width, height])
        return np.asarray(found[(found[:, 2] > found[:, 0]) & (found[:, 3] > found[:, 1])], dtype=np.float32)

    def _pose_of(self, crop: _Crop, height: int) -> PoseCandidate:
        simcc_x, simcc_y = _run(self._pose, crop.input)
        xs = crop.origin_x + simcc_x[0].argmax(axis=1) / _BINS_PER_PIXEL * crop.step
        ys = crop.origin_y + simcc_y[0].argmax(axis=1) / _BINS_PER_PIXEL * crop.step
        scores = np.clip((simcc_x[0].max(axis=1) + simcc_y[0].max(axis=1)) / 2, 0, 1)
        return PoseCandidate(
            {
                # The only place where y flips: models count from the top, `core` from the bottom.
                joint: Keypoint(Vector2(float(x), float(height - y)), float(score))
                for joint, x, y, score in zip(HALPE26, xs, ys, scores, strict=True)
                if joint is not None and score > 0
            }
        )


@dataclass(frozen=True, slots=True)
class _Look:
    """The detector's input for a region of the picture."""

    input: NDArray[np.float32]
    ratio: float
    """Detector pixels per image pixel."""
    region: tuple[int, int, int, int]
    """`(left, top, right, bottom)`, image pixels."""


@dataclass(frozen=True, slots=True)
class _Crop:
    """The pose model's input for one person, and where it lies in the image."""

    input: NDArray[np.float32]
    origin_x: float
    origin_y: float
    step: float
    """Image pixels per crop pixel."""


def _crop(image: NDArray[np.uint8], box: tuple[float, float, float, float]) -> _Crop:
    """The crop around `box` `(left, top, right, bottom)`: padded, widened or heightened to the crop's aspect
    ratio."""
    left, top, right, bottom = box
    crop_height, crop_width = _POSE_SIZE
    step = _BOX_PADDING * max((right - left) / crop_width, (bottom - top) / crop_height)
    origin_x = (left + right) / 2 - step * crop_width / 2
    origin_y = (top + bottom) / 2 - step * crop_height / 2
    crop = _sample(image, _POSE_SIZE, scale=(step, step), offset=(origin_y, origin_x))
    return _Crop(_batch((crop - _POSE_MEAN) / _POSE_STD), origin_x, origin_y, step)


def _tiles(width: int, height: int, share: float) -> list[tuple[int, int, int, int]]:
    """Two overlapping parts at the ends of the longer side, `(left, top, right, bottom)`."""
    if share <= 0:
        return []
    size = round(min(share, 1.0) * max(width, height))
    if width >= height:
        return [(0, 0, size, height), (width - size, 0, width, height)]
    return [(0, 0, width, size), (0, height - size, width, height)]


def _suppress(
    found: NDArray[np.float32], maximum_overlap: float, maximum_containment: float
) -> NDArray[np.float32]:
    """The boxes of `(left, top, right, bottom, score)` rows, the best first, without those that overlap a
    better one by more than `maximum_overlap` (intersection over union) or lie in it by more than
    `maximum_containment` of their area."""
    kept: list[NDArray[np.float32]] = []
    for row in found[np.argsort(-found[:, 4], kind="stable")]:
        box = row[:4]
        area = float((box[2] - box[0]) * (box[3] - box[1]))
        for other in kept:
            shared = _shared(box, other)
            union = area + float((other[2] - other[0]) * (other[3] - other[1])) - shared
            if shared > maximum_overlap * union or shared > maximum_containment * area:
                break
        else:
            kept.append(box)
    return np.array(kept, dtype=np.float32).reshape(-1, 4)


def _shared(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    """Area two boxes have in common."""
    width = max(0.0, float(min(a[2], b[2]) - max(a[0], b[0])))
    height = max(0.0, float(min(a[3], b[3]) - max(a[1], b[1])))
    return width * height


def _sample(
    image: NDArray[np.uint8],
    size: tuple[int, int],
    scale: tuple[float, float],
    offset: tuple[float, float],
) -> NDArray[np.float32]:
    """Bilinear crop: pixel `(row, column)` of the result is the image at `(row, column) * scale + offset`.

    Outside the image the result is black, as with the OpenCV warp the models were trained with. The same to
    the last bit as `scipy.ndimage.affine_transform(order=1, mode="grid-constant")`, but faster.
    """
    height, width = size
    rows = _neighbours(height, scale[0], offset[0], image.shape[0])
    columns = [
        (index, np.repeat(weight, 3))
        for index, weight in _neighbours(width, scale[1], offset[1], image.shape[1])
    ]
    result = np.empty((height, width * 3), dtype=np.float32)
    for first in range(0, height, _BAND):  # a band of rows at a time stays in the cache
        band = slice(first, first + _BAND)
        total = np.zeros_like(result[band], dtype=np.float64)
        for row, down in rows:
            lines, weight = image[row[band]], down[band, None]
            for column, right in columns:
                part = lines.take(column, axis=1).reshape(total.shape) * weight
                part *= right
                total += part
        result[band] = total
    return result.reshape(height, width, 3)


def _neighbours(
    count: int, scale: float, offset: float, length: int
) -> list[tuple[NDArray[np.intp], NDArray[np.float64]]]:
    """Along one axis of `length` image pixels, for each of `count` samples: the pixel before it and the one
    after, each with its share (0 outside the image)."""
    at = (np.arange(count) + offset / scale) * scale
    first = np.floor(at)
    index, weight = first.astype(np.intp), 1 - (at - first)
    return [
        (i.clip(0, length - 1), np.where((i >= 0) & (i < length), share, 0.0))
        for i, share in ((index, weight), (index + 1, 1 - weight))  # SciPy rounds the second one so too
    ]


def _session(path: Path, providers: Sequence[str], threads: int | None) -> Any:
    options = onnxruntime.SessionOptions()
    if threads is not None:
        options.intra_op_num_threads = threads
    # Waiting threads sleep instead of spinning, leaving the cores to the decoder.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    try:
        session = onnxruntime.InferenceSession(str(path), sess_options=options, providers=list(providers))
    except Exception as e:  # ONNX Runtime has no common exception base class
        logger.exception("Cannot load %s", path)
        raise ModelLoadError(f"cannot load {path}: {e}") from e
    # ONNX Runtime falls back to the CPU on its own if e.g. the GPU libraries are missing.
    if session.get_providers()[0] != providers[0]:
        raise ModelLoadError(f"{providers[0]} could not be initialised, got {session.get_providers()}")
    return session


def _batch(image: NDArray[np.float32]) -> NDArray[np.float32]:
    """A model's input from one image of shape `(height, width, 3)`."""
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)


def _run(session: Any, batch: NDArray[np.float32]) -> list[NDArray[np.float32]]:
    try:
        outputs: list[NDArray[np.float32]] = session.run(None, {session.get_inputs()[0].name: batch})
    except Exception as e:  # ONNX Runtime has no common exception base class
        raise InferenceError(f"inference failed: {e}") from e
    return outputs
