"""How the camera moved: shifts and zoom of the background, from images a short time apart.

The image is split into quadrants and each is matched by phase correlation. The median of the four shifts
ignores a quadrant dominated by something that moves by itself; how the shifts spread apart gives the zoom.
Images are compared with a reference that is only replaced once the picture has moved far from it, so that
small errors do not add up over a slow pan.

The ground is followed as well: on a camera that turns, the track does not just shift but changes its
perspective, so small patches of the ground are matched one by one and a homography is fitted to them. It
carries the calibration (made on one frame) to every other frame, cones and lane lines included.

shortcut: a jump of more than half a quadrant between two samples is measured wrong (it is still seen as
movement); match the whole image coarsely first before the path is used to stabilise a video.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.geometry import Rect2
from sprintsplit.core.homography import map_points, solve
from sprintsplit.core.serialization import JSONObject, read_float, read_int, read_list, read_object

SAMPLE_INTERVAL = 0.1
"""Seconds of the file between compared images."""
_WIDTH = 480
"""Images are reduced to about this width before matching."""
_PEAK_OVER_NOISE = 10.0
"""Peaks in units of 1/√pixels: unrelated noise reaches about 8, the test videos stay above 12 even
while panning fast."""
_MINIMUM_TILE = 64
"""Smaller quadrants hold too little to match."""
_MAXIMUM_MASKED = 0.4
"""Quadrants more covered by people than this say nothing about the background."""
_PADDING = 0.15
"""People boxes span the joints only; this share of their size is added for head, feet and clothing."""
_NEW_REFERENCE = 0.1
"""Share of a quadrant the picture may move before the reference is replaced."""
_NEW_REFERENCE_GROWTH = 0.02
"""The same for zoom: a picture of another size soon stops matching."""
_PATIENCE = 5
"""Samples without a match after which the reference is replaced: the view has changed for good."""
_STILL = 0.01
"""Share of the width (or of the size, for zoom) the background may move with the camera counted as still."""
_PANNED = 0.1
"""Share of the picture's width the background moves in a clip whose camera pans; less is a shaky hand."""
_PATCH = 48
"""Pixels (reduced) of a ground patch; patches overlap by half."""
_GROUND = 0.55
"""Share of the picture from the bottom that is taken as ground, at least: the track below the hall. Higher
up only where somebody stands higher."""
_FEWEST_PATCHES = 12
"""Fewer matched patches tell no homography; the shift and zoom stand in."""
_MAXIMUM_PATCH_COVERED = 0.2
"""Patches more covered by people (or above the ground) than this are not matched."""
_FLAT = 2.0
"""Grey levels: a patch that varies less shows nothing to match."""
_PATCH_FIT = 1.0
"""Pixels (reduced) a patch may lie off the fitted homography and still count."""

type Homography = tuple[float, ...]
"""Nine numbers, row by row: a 3×3 matrix on image points (pixels, y up)."""

type Gray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class CameraSample:
    """Where the background is relative to the first sample."""

    frame_index: int
    x: float
    """Image pixels, y up."""
    y: float
    zoom: float
    """Relative change of size: 0.02 is 2 % larger."""
    ground: Homography | None = None
    """Takes a point of the ground in the first sample's picture to where it shows in this one; `None` where
    it was not found, in all samples once it was lost and in analyses from before it was followed."""

    def to_dict(self) -> JSONObject:
        result: JSONObject = {"frameIndex": self.frame_index, "x": self.x, "y": self.y, "zoom": self.zoom}
        if self.ground is not None:
            result["ground"] = list(self.ground)
        return result

    @staticmethod
    def from_dict(data: object) -> CameraSample:
        obj = read_object(data, "CameraSample")
        ground = None
        if "ground" in obj:
            values = read_list(obj["ground"], "ground")
            if len(values) != 9 or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in values
            ):
                raise InvalidDataError("a ground homography has nine numbers")
            ground = tuple(float(v) for v in values)  # type: ignore[arg-type]
        return CameraSample(
            read_int(obj, "frameIndex"),
            read_float(obj, "x"),
            read_float(obj, "y"),
            read_float(obj, "zoom"),
            ground,
        )


def camera_moved(samples: Sequence[CameraSample], image_width: float, drift: float, zoom: float) -> bool:
    """Whether the background ever left its place by more than `drift` (share of the width) or changed size
    by more than `zoom`: panning, shaking or zooming."""
    return any(math.hypot(s.x, s.y) > drift * image_width or abs(s.zoom) > zoom for s in samples)


def pans(samples: Sequence[CameraSample], image_width: float) -> bool:
    """Whether the camera follows the athlete rather than standing, or shaking, in one place."""
    return camera_moved(samples, image_width, _PANNED, math.inf)


def follows_ground(samples: Sequence[CameraSample], image_width: float) -> bool:
    """Whether the ground was followed and the camera moved: a camera that stands still keeps its
    calibration as it is, without the small errors of following the ground."""
    return sum(s.ground is not None for s in samples) >= 2 and camera_moved(
        samples, image_width, _STILL, _STILL
    )


@functools.lru_cache(maxsize=8)
def _window(height: int, width: int) -> Gray:
    return np.outer(np.hanning(height), np.hanning(width))


def _shifts(before: Sequence[Gray], after: Sequence[Gray]) -> list[tuple[float, float] | None]:
    """How far the content of each picture of `before`, all of one size, moved (right, down) to that of
    `after`, in pixels, by phase correlation; `None` without structure."""
    height, width = before[0].shape
    a, b = (
        np.fft.rfft2(np.stack([image - image.mean() for image in images]) * _window(height, width))
        for images in (before, after)
    )
    # One by one: NumPy rounds the products of many pictures at once a little differently.
    cross = [q * np.conj(p) for p, q in zip(a, b, strict=True)]
    phases = np.stack([c / np.maximum(np.abs(c), 1e-9) for c in cross])
    surfaces = np.fft.irfft2(phases, s=(height, width))
    peaks = surfaces.reshape(len(surfaces), -1).argmax(axis=1)
    return [_peak(surface, divmod(int(p), width)) for surface, p in zip(surfaces, peaks, strict=True)]


def _peak(surface: Gray, peak: tuple[int, int]) -> tuple[float, float] | None:
    """The shift (right, down) that the `peak` (row, column) of a correlation `surface` tells."""
    if surface[peak] < _PEAK_OVER_NOISE / math.sqrt(surface.size):
        return None
    found = []
    for axis, size in enumerate(surface.shape):
        values = []
        for step in (-1, 0, 1):
            index = list(peak)
            index[axis] = (index[axis] + step) % size
            values.append(float(surface[tuple(index)]))
        low, middle, high = values
        # Sub-pixel position for phase correlation (Foroosh): from the peak and its larger neighbour.
        neighbour, side = (high, 1) if high > low else (low, -1)
        offset = peak[axis] + (side * neighbour / (neighbour + middle) if neighbour > 0 else 0.0)
        found.append(float((offset + size / 2) % size - size / 2))
    return found[1], found[0]


@dataclass(frozen=True, slots=True)
class _Reference:
    gray: Gray
    covered: NDArray[np.bool_]
    """Where people were."""
    above: NDArray[np.bool_]
    """What lies above the ground."""
    sample: CameraSample


IDENTITY: Homography = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


class CameraTracker:
    """Feed it images in order; `samples` holds the path of the background and of the ground. Images that
    cannot be matched leave no sample."""

    def __init__(self) -> None:
        self.samples: list[CameraSample] = []
        self._reference: _Reference | None = None
        self._misses = 0
        self._ground_misses = 0
        self._lost = False

    def add(self, frame_index: int, image: NDArray[np.uint8], people: Sequence[Rect2] = ()) -> None:
        """`image` is the upright RGB frame; `people` (image pixels, y up) are left out of the matching."""
        factor = max(1, image.shape[1] // _WIDTH)
        height, width = image.shape[0] // factor, image.shape[1] // factor
        # Whole numbers, summed row by row first: faster than the blocks' mean, and the same.
        blocks = image[: height * factor, : width * factor].reshape(height, factor, -1)
        rows = blocks.sum(axis=1, dtype=np.uint16).reshape(height, width, -1)
        gray = rows.sum(axis=2) / (factor * factor * image.shape[2])
        covered = np.zeros(gray.shape, dtype=np.bool_)
        for box in people:
            pad_x, pad_y = (box.max_x - box.min_x) * _PADDING, (box.max_y - box.min_y) * _PADDING
            left, right = (int(max(0.0, x) // factor) for x in (box.min_x - pad_x, box.max_x + pad_x))
            top, bottom = (
                int(max(0.0, image.shape[0] - y) // factor) for y in (box.max_y + pad_y, box.min_y - pad_y)
            )
            covered[top : bottom + 1, left : right + 1] = True
        # The ground reaches at least up to the highest foot; people's boxes end at their feet.
        # Spectators on a stand are small beside the runner and say nothing about the ground.
        tallest = max((box.max_y - box.min_y for box in people), default=0.0)
        feet = [box.min_y for box in people if box.max_y - box.min_y >= tallest / 2]
        ground_top = max([_GROUND * image.shape[0], *feet])
        sky = np.zeros(gray.shape, dtype=np.bool_)
        sky[: max(0, int((image.shape[0] - ground_top) // factor))] = True
        reference = self._reference
        if reference is None or reference.gray.shape != gray.shape:
            self._keep(gray, covered, sky, CameraSample(frame_index, 0.0, 0.0, 0.0, IDENTITY))
            return
        found = _motion(reference.gray, gray, reference.covered | covered)
        if found is None:
            self._misses += 1
            if self._misses >= _PATIENCE:
                self._lose()
                last = self.samples[-1]
                self._reference = _Reference(
                    gray, covered, sky, dataclasses.replace(last, frame_index=frame_index)
                )
                self._misses = 0
            return
        self._misses = 0
        x, y, growth = found
        start = reference.sample
        step = _ground(reference.gray, gray, reference.covered | covered | reference.above | sky, x, y)
        self._ground_misses = self._ground_misses + 1 if step is None else 0
        if self._ground_misses >= _PATIENCE:
            self._lose()
        if step is None:  # over a short gap the chain goes on with the shift and zoom
            centre = np.array([width / 2, height / 2])
            guess = np.array([[1 + growth, 0, 0], [0, 1 + growth, 0], [0, 0, 1]], dtype=np.float64)
            guess[:2, 2] = centre + np.array([x, y]) - (1 + growth) * centre
        else:
            guess = step
        ground: Homography | None = None
        if start.ground is not None and not self._lost:
            # From image pixels (y up) to the reduced picture (rows down) and back.
            reduce = np.array([[1 / factor, 0, 0], [0, -1 / factor, image.shape[0] / factor], [0, 0, 1]])
            chained = np.linalg.inv(reduce) @ guess @ reduce @ np.array(start.ground).reshape(3, 3)
            # Scaled to determinant 1: unlike the last number, it never comes near 0 as the camera turns.
            ground = tuple(float(v) for v in (chained / np.cbrt(np.linalg.det(chained))).flat)
        sample = CameraSample(
            frame_index,
            start.x + x * factor,
            start.y - y * factor,
            (1 + start.zoom) * (1 + growth) - 1,
            ground,
        )
        # What was only guessed is no measurement: that sample is bridged by its neighbours.
        self.samples.append(sample if step is not None else dataclasses.replace(sample, ground=None))
        limit = _NEW_REFERENCE * min(height, width) / 2
        if math.hypot(x, y) > limit or abs(growth) > _NEW_REFERENCE_GROWTH:
            self._reference = _Reference(gray, covered, sky, sample)

    def _lose(self) -> None:
        """The ground cannot be chained on: no part of the clip counts as followed."""
        self._lost = True
        self.samples = [dataclasses.replace(s, ground=None) for s in self.samples]
        if (reference := self._reference) is not None:
            self._reference = dataclasses.replace(
                reference, sample=dataclasses.replace(reference.sample, ground=None)
            )

    def _keep(
        self, gray: Gray, covered: NDArray[np.bool_], above: NDArray[np.bool_], sample: CameraSample
    ) -> None:
        self.samples.append(sample)
        self._reference = _Reference(gray, covered, above, sample)


def _ground(
    before: Gray, after: Gray, covered: NDArray[np.bool_], x: float, y: float
) -> NDArray[np.float64] | None:
    """The homography (reduced pixels, rows down) taking the ground of `before` to `after`, whose background
    moved by (`x`, `y`): each patch is looked for where that shift puts it. `None` with too few patches."""
    rows, columns = before.shape
    half = _PATCH // 2
    dx, dy = round(x), round(y)
    old, new, corners = [], [], []
    for top in range(0, rows - _PATCH + 1, half):
        for left in range(0, columns - _PATCH + 1, half):
            moved_top, moved_left = top + dy, left + dx
            if covered[top : top + _PATCH, left : left + _PATCH].mean() > _MAXIMUM_PATCH_COVERED or not (
                0 <= moved_top <= rows - _PATCH and 0 <= moved_left <= columns - _PATCH
            ):
                continue
            patch = before[top : top + _PATCH, left : left + _PATCH]
            if patch.std() < _FLAT:
                continue
            old.append(patch)
            new.append(after[moved_top : moved_top + _PATCH, moved_left : moved_left + _PATCH])
            corners.append((left, top))
    if len(old) < _FEWEST_PATCHES:
        return None
    sources, targets = [], []
    for (left, top), found in zip(corners, _shifts(old, new), strict=True):
        if found is not None:
            sources.append((left + half, top + half))
            targets.append((left + dx + half + found[0], top + dy + half + found[1]))
    if len(sources) < _FEWEST_PATCHES:
        return None
    a, b = np.array(sources, dtype=np.float64), np.array(targets, dtype=np.float64)
    # Patches showing one straight line may slide along it, and some show something that moves: the fit is
    # repeated with those near it.
    keep = np.ones(len(a), dtype=np.bool_)
    for _ in range(4):
        if keep.sum() < max(_FEWEST_PATCHES, len(a) / 2) or (matrix := _homography(a[keep], b[keep])) is None:
            return None
        off = np.linalg.norm(map_points(matrix, a) - b, axis=1)
        keep = off < max(_PATCH_FIT, 3 * float(np.median(off[keep])))
    return matrix if keep.sum() >= max(_FEWEST_PATCHES, len(a) / 2) else None


def _homography(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """The homography taking `a` to `b`, of determinant 1; `None` if they do not determine one."""
    matrix = solve(a, b)
    if matrix is None:
        return None
    determinant = float(np.linalg.det(matrix))
    return None if abs(determinant) < 1e-12 else np.asarray(matrix / np.cbrt(determinant))


def _motion(before: Gray, after: Gray, covered: NDArray[np.bool_]) -> tuple[float, float, float] | None:
    """Shift (right, down) and relative growth of the background from `before` to `after`; `None` if no
    quadrant can be matched. The same pixels are blanked in both, so that the outline of a person does not
    move."""
    height, width = before.shape[0] // 2, before.shape[1] // 2
    if min(height, width) < _MINIMUM_TILE:
        return None
    before, after = (np.where(covered, image[~covered].mean() if not covered.all() else 0.0, image)
                     for image in (before, after))  # fmt: skip
    shifts = {}
    for row in (0, 1):
        for column in (0, 1):
            tile = (slice(row * height, (row + 1) * height), slice(column * width, (column + 1) * width))
            if covered[tile].mean() > _MAXIMUM_MASKED:
                continue
            if (found := _shifts([before[tile]], [after[tile]])[0]) is not None:
                shifts[row, column] = found
    if not shifts:
        return None
    x, y = (float(np.median([s[axis] for s in shifts.values()])) for axis in (0, 1))
    # Neighbouring quadrants drift apart when the picture grows; their centres are half the image apart.
    growth = [
        (shifts[r, 1][0] - shifts[r, 0][0]) / width for r in (0, 1) if {(r, 0), (r, 1)} <= shifts.keys()
    ]
    growth += [
        (shifts[1, c][1] - shifts[0, c][1]) / height for c in (0, 1) if {(0, c), (1, c)} <= shifts.keys()
    ]
    return x, y, float(np.median(growth)) if len(growth) >= 2 else 0.0
