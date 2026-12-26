"""Finding long, thin, white lines in a picture."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from sprintsplit.core.geometry import Rect2, Vector2

type Matrix = NDArray[np.float64]


_WORKING_SIZE = 1920
"""Pictures are reduced to about this many pixels along their longer side (full HD: far lines are thin)."""
_LINE_WIDTH = 9
"""Pixels (reduced): brighter structures up to this wide count as lines."""
_ALONG = 61
"""Pixels (reduced) over which the brightness is averaged along each direction."""
_DIRECTIONS = 16
_BAND = 64
"""Rows (reduced) averaged at a time."""
_THREADS = 2
_MINIMUM_CONTRAST = 14.0
"""Grey levels a line must stand out by."""
_MINIMUM_LENGTH = 0.12
"""Share of the picture's diagonal a line must run unbroken (gaps below `_GAP`)."""
_GAP = 12.0
_MINIMUM_FILL = 0.6
_MAXIMUM_LINES = 60
_PERSON_PADDING = 0.15
_SECTION = 8
"""Pixels either side of a line found over which its cross-section is weighed."""


@dataclass(frozen=True, slots=True)
class ImageLine:
    """A straight line in the picture between two of its points (pixels, y up)."""

    start: Vector2
    end: Vector2

    @property
    def length(self) -> float:
        return self.start.distance_to(self.end)

    @property
    def middle(self) -> Vector2:
        return (self.start + self.end) * 0.5

    def homogeneous(self) -> Matrix:
        line = np.cross([self.start.x, self.start.y, 1.0], [self.end.x, self.end.y, 1.0])
        return np.asarray(line / np.linalg.norm(line[:2]))


# --- Finding lines --------------------------------------------------------------------------------------


def _along(top: NDArray[np.float32]) -> NDArray[np.float32]:
    """The brightness averaged along the best of `_DIRECTIONS` directions at every pixel."""
    h, w = top.shape
    best = np.zeros_like(top)
    shifts = [
        [
            (round(s * math.cos(math.pi * o / _DIRECTIONS)), round(s * math.sin(math.pi * o / _DIRECTIONS)))
            for s in range(-(_ALONG // 2), _ALONG // 2 + 1)
        ]
        for o in range(_DIRECTIONS)
    ]

    def rows(first: int) -> None:
        # A band of rows at a time stays in the cache; numpy lets go of the GIL while it adds.
        end = min(h, first + _BAND)
        for direction in shifts:
            total = np.zeros((end - first, w), dtype=top.dtype)
            for dx, dy in direction:  # rows y receive those of y - dy
                low, high = max(first, dy), min(end, h + dy)
                if low < high:
                    total[low - first : high - first, max(0, dx) : w + min(0, dx)] += top[
                        low - dy : high - dy, max(0, -dx) : w + min(0, -dx)
                    ]
            np.maximum(best[first:end], total / _ALONG, out=best[first:end])

    with ThreadPoolExecutor(_THREADS) as pool:
        list(pool.map(rows, range(0, h, _BAND)))
    return best


def _line_pixels(
    image: NDArray[np.uint8], people: Sequence[Rect2], ground: float | None
) -> tuple[NDArray[np.bool_], int]:
    """Pixels of the reduced picture that belong to white lines below `ground` (y up), and the reduction
    factor."""
    k = max(1, math.ceil(max(image.shape[:2]) / _WORKING_SIZE))
    h, w = image.shape[0] // k * k, image.shape[1] // k * k
    # Averaged, not every k-th pixel: a far line is only a pixel or two thick.
    small = image[:h, :w].astype(np.float32).reshape(h // k, k, w // k, k, 3).mean(axis=(1, 3))
    # The weakest channel: white is bright in all of them, a coloured patch (a yellow marking) is not. Thin
    # far lines take on the track's colour, so a limit on the saturation would lose them.
    white = ndimage.gaussian_filter(small.min(axis=2), 1.5)
    top = (white - ndimage.grey_opening(white, size=(_LINE_WIDTH, _LINE_WIDTH))).astype(np.float32)
    rows = small.shape[0]
    if ground is not None:  # window frames, railings and benches would crowd out the lane lines
        top[: max(0, int((image.shape[0] - ground) / k))] = 0
    for box in people:  # limbs are long and bright too
        pad = _PERSON_PADDING * max(box.width, box.height)
        top_row = max(0, int((image.shape[0] - box.max_y - pad) / k))
        bottom_row = min(rows, int((image.shape[0] - box.min_y + pad) / k) + 1)
        left, right = max(0, int((box.min_x - pad) / k)), int((box.max_x + pad) / k) + 1
        top[top_row:bottom_row, left:right] = 0
    mask = (_along(top) > _MINIMUM_CONTRAST) & (top > _MINIMUM_CONTRAST)
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= 40
    keep[0] = False
    return keep[labels], k


def _run(mask: NDArray[np.bool_], origin: Matrix, direction: Matrix) -> tuple[float, float, float]:
    """The longest stretch of the line with gaps below `_GAP`: its ends (along `direction`) and how much of
    it is line pixels."""
    h, w = mask.shape
    reach = math.hypot(w, h)
    steps = np.arange(-reach, reach, 1.0)
    points = origin[None] + steps[:, None] * direction[None]
    inside = (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
    steps, cells = steps[inside], points[inside].astype(int)
    hits = steps[mask[cells[:, 1], cells[:, 0]]]
    if len(hits) < 2:
        return 0.0, 0.0, 0.0
    breaks = np.flatnonzero(np.diff(hits) > _GAP)
    starts, ends = np.r_[0, breaks + 1], np.r_[breaks, len(hits) - 1]
    best = int(np.argmax(hits[ends] - hits[starts]))
    a, b = float(hits[starts[best]]), float(hits[ends[best]])
    return a, b, (ends[best] - starts[best] + 1) / max(b - a, 1.0)


def find_lines(
    image: NDArray[np.uint8], people: Sequence[Rect2] = (), ground: float | None = None
) -> list[ImageLine]:
    """Long straight white lines in `image` (upright RGB, first row at the top), in pixels with y up;
    `people` (boxes, y up) are left out, and with `ground` (y up, see `track_top`) all above it."""
    mask, k = _line_pixels(image, people, ground)
    h, w = mask.shape
    diagonal = math.hypot(w, h)
    rows, columns = np.nonzero(mask)
    if len(rows) == 0:
        return []
    thetas = np.deg2rad(np.arange(0, 180, 0.25))
    bins = int(2 * diagonal) + 2
    votes = np.zeros((len(thetas), bins))
    for i, theta in enumerate(thetas):
        rho = np.round(columns * math.cos(theta) + rows * math.sin(theta) + diagonal).astype(int)
        votes[i] = np.bincount(rho, minlength=bins)[:bins]
    votes = ndimage.uniform_filter(votes, size=3) * 9
    dilated = ndimage.binary_dilation(mask)
    points = np.column_stack([columns, rows]).astype(float)
    found: list[tuple[Matrix, Matrix, float, float]] = []
    for _ in range(4 * _MAXIMUM_LINES):
        i, j = (int(v) for v in np.unravel_index(int(np.argmax(votes)), votes.shape))
        if votes[i, j] < _MINIMUM_LENGTH * diagonal * _MINIMUM_FILL or len(found) >= _MAXIMUM_LINES:
            break
        votes[max(0, i - 8) : i + 9, max(0, j - 8) : j + 9] = 0
        normal = np.array([math.cos(thetas[i]), math.sin(thetas[i])])
        direction = np.array([-normal[1], normal[0]])
        origin = normal * (j - diagonal)
        a, b, fill = _run(dilated, origin, direction)
        if b - a < _MINIMUM_LENGTH * diagonal or fill < _MINIMUM_FILL:
            continue
        # Refined through the line pixels of that stretch.
        offset = points - origin
        along, off = offset @ direction, offset @ normal
        near = points[(np.abs(off) < 2.5) & (along >= a) & (along <= b)]
        if len(near) < 10:
            continue
        centre = near.mean(axis=0)
        direction = np.linalg.svd(near - centre, full_matrices=False)[2][0]
        spread = (near - centre) @ direction
        start, end = centre + direction * spread.min(), centre + direction * spread.max()
        if any(_duplicate(start, end, other) for other in found):
            continue
        found.append((start, end, float(spread.max() - spread.min()), fill))
    height = image.shape[0]
    gray = ndimage.gaussian_filter(image.astype(np.float32).mean(axis=2), 1.0)
    result = []
    for s, e, _, _ in found:
        start, end = _subpixel(gray, s * k, e * k)
        result.append(
            ImageLine(
                Vector2(float(start[0]), height - float(start[1])),
                Vector2(float(end[0]), height - float(end[1])),
            )
        )
    return result


def _subpixel(gray: NDArray[np.float32], start: Matrix, end: Matrix) -> tuple[Matrix, Matrix]:
    """The line through the brightness centre of its cross-sections in the full picture (columns, rows):
    the reduced picture places it a pixel or two off, which tilts it."""
    length = float(np.linalg.norm(end - start))
    along = (end - start) / length
    normal = np.array([-along[1], along[0]])
    offsets = np.arange(-_SECTION, _SECTION + 1, dtype=float)
    centres = []
    for t in np.arange(0, length, 6.0):
        middle = start + along * t
        points = middle[None] + offsets[:, None] * normal[None]
        profile = ndimage.map_coordinates(gray, [points[:, 1], points[:, 0]], order=1, mode="nearest")
        weight = np.clip(profile - np.median(profile), 0, None)
        if weight.sum() > 3 * _MINIMUM_CONTRAST:
            centres.append(middle + normal * float(weight @ offsets / weight.sum()))
    if len(centres) < 10:
        return start, end
    found = np.array(centres)
    centre = found.mean(axis=0)
    direction = np.linalg.svd(found - centre)[2][0]
    return (
        centre + direction * float((start - centre) @ direction),
        centre + direction * float((end - centre) @ direction),
    )


def _duplicate(start: Matrix, end: Matrix, other: tuple[Matrix, Matrix, float, float]) -> bool:
    """Both sides of one thick line, or a line found again: nearly parallel and close."""
    a, b = other[0], other[1]
    one, two = (end - start) / np.linalg.norm(end - start), (b - a) / np.linalg.norm(b - a)
    if abs(float(one @ two)) < math.cos(math.radians(2)):
        return False
    normal = np.array([-two[1], two[0]])
    return abs(float((start + end) / 2 @ normal - a @ normal)) < 5
