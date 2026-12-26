"""Mapping image pixels to metres on the running plane.

A calibration is the points the user set and where they are in the world; the 3×3 matrix is computed from
them, so that points stay movable and a stored file cannot contradict itself. World coordinates are metres,
y up.

The mapping holds on the plane the points lie in. Set them where the athlete runs (the middle of their lane),
not on a nearer or farther line: sizes shrink with the distance to the camera. A homography of the ground is
valid for points on the ground, i.e. the feet; hips and the centre of mass lie above that plane.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.camera import CameraSample, pans
from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.homography import map_points, solve
from sprintsplit.core.lens import Lens
from sprintsplit.core.model import Joint, PoseCandidate, PoseSequence, Side
from sprintsplit.core.perspective import PinholeCamera, ground_mapping
from sprintsplit.core.serialization import (
    JSONObject,
    read_field,
    read_float,
    read_int,
    read_list,
    read_object,
    read_str,
    to_enum,
)

PIXEL_UNCERTAINTY = 1.0
"""How precisely a point is set, in pixels.

shortcut: assumed, not measured; check on real recordings.
"""

BODY_HEIGHT_UNCERTAINTY = 0.07
"""Share of a distance: body proportions differ between people by about this much.

shortcut: assumed (literature: 5–8 %); measure against a known distance on real recordings.
"""

_SEGMENTS = (
    (Joint.shoulder, Joint.hip, 0.288),
    (Joint.hip, Joint.knee, 0.245),
    (Joint.knee, Joint.ankle, 0.246),
)
"""Segment lengths as shares of the body height (Drillis & Contini)."""

_GRID_LINES = 200
"""No more lines per direction, whatever length was typed."""

type Matrix = NDArray[np.float64]


def body_height_pixels(poses: PoseSequence) -> float:
    """The athlete's height in image pixels, from the lengths of trunk, thigh and shank.

    A segment is longest on screen when it is parallel to the image plane, so the upper quartile over all
    frames is taken (not the maximum: that is keypoint noise); the median over the segments drops an outlier.
    """
    estimates = []
    for first, second, share in _SEGMENTS:
        lengths = [
            a.distance_to(b)
            for frame in poses.frames
            if frame.pose is not None
            for side in Side
            if (a := frame.pose.position(first(side))) is not None
            and (b := frame.pose.position(second(side))) is not None
        ]
        if lengths:
            estimates.append(float(np.percentile(lengths, 75)) / share)
    if not estimates:
        raise InvalidDataError("no body segment visible in any frame")
    return float(np.median(estimates))


class CalibrationSource(StrEnum):
    SCALE = "scale"
    """Two points a known distance apart: no perspective."""
    LANES = "lanes"
    """Lane lines found in the picture (or set by the user) and the lane width; the points are two per line,
    their world positions follow from the camera fitted to the lines."""
    BODY_HEIGHT = "bodyHeight"
    """A scale derived from the athlete's height, as a fallback."""


def straight_pose(pose: PoseCandidate, lens: Lens) -> PoseCandidate:
    """`pose` as a pinhole camera would show it."""
    return PoseCandidate(
        {j: dataclasses.replace(k, position=lens.straight(k.position)) for j, k in pose.joints.items()}
    )


def straight_poses[Athlete: PoseSequence | None](athlete: Athlete, lens: Lens | None) -> Athlete:
    if athlete is None or lens is None:
        return athlete
    frames = tuple(
        f if f.pose is None else dataclasses.replace(f, pose=straight_pose(f.pose, lens))
        for f in athlete.frames
    )
    return dataclasses.replace(athlete, frames=frames)


def _between(sequence: PoseSequence, frames: tuple[int, int]) -> PoseSequence:
    first, last = frames
    kept = (f if first <= f.index <= last else dataclasses.replace(f, pose=None) for f in sequence.frames)
    return dataclasses.replace(sequence, frames=tuple(kept))


def _dlt(image: Matrix, world: Matrix) -> Matrix:
    """The homography taking `image` to `world` (both (n, 2), n ≥ 4).

    shortcut: every point counts, outliers included; add RANSAC for points found automatically.
    """
    matrix = solve(image, world, flattest=1e-6)
    if matrix is None:
        raise InvalidDataError("calibration points do not determine a plane (three of them on a line?)")
    # Points beyond the horizon would lie behind the camera: the correspondences do not fit.
    depth = image @ matrix[2, :2] + matrix[2, 2]
    if not (np.all(depth > 0) or np.all(depth < 0)):
        raise InvalidDataError("calibration points are not in matching order")
    return np.asarray(matrix / np.linalg.norm(matrix))


def _array(points: Sequence[Vector2]) -> Matrix:
    return np.array([[p.x, p.y] for p in points], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Calibration:
    """One camera position. Image points are pixels of the upright image, origin bottom-left, y up."""

    source: CalibrationSource
    image_points: tuple[Vector2, ...]
    world_points: tuple[Vector2, ...]
    """Metres, one per image point."""
    frame_index: int
    """The video frame the points were set in."""
    image_width: int
    image_height: int
    recorded: str | None = None
    """Creation time of the video; with the size it tells whether another video may share the camera."""
    focal_length: float | None = None
    """Pixels; known from the video or fitted to the lane lines, else taken from the homography."""
    lane_width: float | None = field(default=None, compare=False)
    """Metres between the lane lines, if the world's y axis has lines at whole multiples of it: the athlete
    runs about in the middle of their lane, which tells their plane."""
    bow: float | None = field(default=None, compare=False)
    """How far the lane lines are bent (`linetrace.TrackLines.bow`) beyond what `lens` tells, if known."""
    lens: Lens | None = None
    """How the picture is bent, if known."""
    path: tuple[CameraSample, ...] = ()
    """How a panning camera moved, told by the cones (`conepath`), in the picture without the bends of
    `lens`: it stands in for the background's movement and holds from its first to its last frame. Empty for a
    camera that stands."""
    reach: tuple[int, int] | None = None
    """With a `path`: the first and last frame in which the athlete is near enough to the cones to measure."""
    between: tuple[int, int] | None = None
    """Within `reach`: the first and last frame between the outermost cones, where it is most exact."""

    def fails_panning(self, samples: Sequence[CameraSample]) -> bool:
        """Whether no length can be told as the camera pans. From the body height the athlete is the scale,
        and they come nearer and go away (a sprinter came out at 77 km/s). A camera known in one picture only
        is carried on by the background, which slips on a track (30 m/s). A scale is taken as it was set."""
        if self.path or self.source is CalibrationSource.SCALE:
            return False
        return pans(samples, self.image_width)

    def straightened(self, sequence: PoseSequence) -> tuple[PoseSequence, PinholeCamera | None]:
        """`sequence` and the camera without the bends of the `lens`, as the `path` holds for them."""
        camera = self.camera()
        return straight_poses(sequence, self.lens), camera and dataclasses.replace(camera, lens=None)

    def carried(
        self, samples: Sequence[CameraSample], reference: int, forward: bool = False
    ) -> Callable[[Vector2, int], Vector2] | None:
        """`ground_mapping` between the picture of `reference` and the others, by the `path` if known."""
        mapped = ground_mapping(self.moves(samples), reference, self.image_width, forward)
        lens = self.lens if self.path else None
        if mapped is None or lens is None:
            return mapped
        return lambda point, index: lens.bent(mapped(lens.straight(point), index))

    def moves(self, samples: Sequence[CameraSample]) -> Sequence[CameraSample]:
        """How the camera moved: the `path`, else the `samples` of the background."""
        return self.path or samples

    def followed(self, sequence: PoseSequence) -> PoseSequence:
        """`sequence` without the poses from where the camera is not known."""
        return (
            _between(sequence, (self.path[0].frame_index, self.path[-1].frame_index))
            if self.path
            else sequence
        )

    def in_reach(self, sequence: PoseSequence) -> PoseSequence:
        """`sequence` without the poses whose lengths cannot be told."""
        return sequence if self.reach is None else _between(sequence, self.reach)

    @property
    def is_plane(self) -> bool:
        """Whether this maps the ground by a homography (with perspective)."""
        return self.source is CalibrationSource.LANES

    def __post_init__(self) -> None:
        count = len(self.image_points)
        if count != len(self.world_points):
            raise InvalidDataError("every calibration point needs an image and a world position")
        if (count < 4) if self.is_plane else (count != 2):
            raise InvalidDataError(f"{self.source} calibration with {count} points")
        values = [v for p in (*self.image_points, *self.world_points) for v in (p.x, p.y)]
        if not all(math.isfinite(v) for v in values):
            raise InvalidDataError("calibration points must be finite")
        if self.image_width <= 0 or self.image_height <= 0:
            raise InvalidDataError("calibration without image size")
        _ = self.matrix  # raises for points that do not determine it
        _ = self.relative_uncertainty  # and for a view so flat that a pixel off does not either

    @staticmethod
    def scale(
        first: Vector2,
        second: Vector2,
        distance: float,
        frame_index: int,
        image_width: int,
        image_height: int,
        recorded: str | None = None,
    ) -> Calibration:
        """Two image points `distance` metres apart; the axes stay those of the image."""
        length = first.distance_to(second)
        if not (length > 0 and 0 < distance < math.inf):
            raise InvalidDataError("a scale needs two different points a positive distance apart")
        return Calibration(
            CalibrationSource.SCALE,
            (first, second),
            (Vector2(0, 0), (second - first) * (distance / length)),
            frame_index,
            image_width,
            image_height,
            recorded,
        )

    @staticmethod
    def body_height(
        pixels: float,
        height: float,
        frame_index: int,
        image_width: int,
        image_height: int,
        recorded: str | None = None,
    ) -> Calibration:
        """A scale from a person `height` metres tall spanning `pixels`; the image points mark no place."""
        if not (0 < pixels < math.inf and 0 < height < math.inf):
            raise InvalidDataError("a body height calibration needs a positive height")
        return Calibration(
            CalibrationSource.BODY_HEIGHT,
            (Vector2(0, 0), Vector2(pixels, 0)),
            (Vector2(0, 0), Vector2(height, 0)),
            frame_index,
            image_width,
            image_height,
            recorded,
        )

    def grid(self) -> tuple[tuple[Vector2, Vector2], ...]:
        """Lines every metre across the area spanned by the world points, as image segments: a wrong point or
        length shows at a glance. Empty unless this is a homography."""
        if not self.is_plane:
            return ()
        world = _array(self.world_points)
        (left, bottom), (right, top) = world.min(axis=0).tolist(), world.max(axis=0).tolist()

        def steps(start: float, end: float) -> list[float]:
            whole = range(min(math.ceil(end - start), _GRID_LINES))
            return [start + i for i in whole] + [end]

        ends = [(Vector2(x, bottom), Vector2(x, top)) for x in steps(left, right)]
        ends += [(Vector2(left, y), Vector2(right, y)) for y in steps(bottom, top)]
        shown = self._shower()
        return tuple((shown(a), shown(b)) for a, b in ends)

    def _straight(self, point: Vector2) -> Vector2:
        return point if self.lens is None else self.lens.straight(point)

    @property
    def _straight_points(self) -> Matrix:
        return _array([self._straight(point) for point in self.image_points])

    @property
    def matrix(self) -> Matrix:
        """Image pixels (straightened, with a `lens`) to metres (homogeneous)."""
        image, world = self._straight_points, _array(self.world_points)
        if self.is_plane:
            return _dlt(image, world)
        pixels = float(np.linalg.norm(image[1] - image[0]))
        metres = float(np.linalg.norm(world[1] - world[0]))
        if pixels == 0 or metres == 0:
            raise InvalidDataError("calibration points coincide")
        s = metres / pixels
        shift = world[0] - s * image[0]
        return np.array([[s, 0, shift[0]], [0, s, shift[1]], [0, 0, 1]])

    def camera(self) -> PinholeCamera | None:
        """The camera seeing the ground like this; `None` without perspective (a scale, or straight from
        above)."""
        if not self.is_plane:
            return None
        return PinholeCamera.from_homography(
            self.matrix, self.image_width, self.image_height, self.focal_length, self.lens
        )

    def mapper(self) -> Callable[[Vector2], Vector2]:
        """`to_world` with the matrix computed once, for many points."""
        matrix = self.matrix
        return lambda point: Vector2(*map_points(matrix, _array([self._straight(point)]))[0].tolist())

    def coverage(self) -> Callable[[Vector2], bool]:
        """Whether a point lies on the same side of the horizon as the calibration points; beyond it the
        mapping gives meaningless positions. The matrix is computed once, for many points."""
        row = self.matrix[2]

        def side(point: Vector2) -> float:
            seen = self._straight(point)
            return float(row[0] * seen.x + row[1] * seen.y + row[2])

        reference = side(self.image_points[0])
        return lambda point: reference * side(point) > 0

    def to_world(self, point: Vector2) -> Vector2:
        return self.mapper()(point)

    def _shower(self) -> Callable[[Vector2], Vector2]:
        """`to_image` with the matrix inverted once, for many points."""
        inverse, lens = np.linalg.inv(self.matrix), self.lens

        def shown(point: Vector2) -> Vector2:
            seen = Vector2(*map_points(inverse, _array([point]))[0].tolist())
            return seen if lens is None else lens.bent(seen)

        return shown

    def to_image(self, point: Vector2) -> Vector2:
        return self._shower()(point)

    def distance(self, first: Vector2, second: Vector2) -> float:
        """Metres between two image points on the calibrated plane."""
        return self.to_world(first).distance_to(self.to_world(second))

    @property
    def reprojection_error(self) -> float:
        """Root mean square distance in metres between the given and the mapped world points."""
        mapped = map_points(self.matrix, self._straight_points)
        return float(np.sqrt(((mapped - _array(self.world_points)) ** 2).sum(axis=1).mean()))

    @property
    def relative_uncertainty(self) -> float:
        """Expected error of a long distance as a share of it, from the precision of setting the points and
        how well they fit; for a body height, from how much proportions differ."""
        if self.source is CalibrationSource.BODY_HEIGHT:
            return BODY_HEIGHT_UNCERTAINTY
        image, world = self._straight_points, _array(self.world_points)
        a, b = max(
            itertools.combinations(range(len(world)), 2),
            key=lambda pair: float(np.linalg.norm(world[pair[0]] - world[pair[1]])),
        )
        length = float(np.linalg.norm(world[a] - world[b]))
        if self.source is CalibrationSource.SCALE:
            return math.sqrt(2) * PIXEL_UNCERTAINTY / float(np.linalg.norm(image[a] - image[b]))
        total = self.reprojection_error**2
        for i, axis in itertools.product(range(len(image)), range(2)):
            moved = image.copy()
            moved[i, axis] += PIXEL_UNCERTAINTY
            ends = map_points(_dlt(moved, world), image[[a, b]])
            total += (float(np.linalg.norm(ends[0] - ends[1])) - length) ** 2
        return math.sqrt(total) / length

    def to_dict(self) -> JSONObject:
        result: JSONObject = {
            "source": self.source.value,
            "imagePoints": [p.to_dict() for p in self.image_points],
            "worldPoints": [p.to_dict() for p in self.world_points],
            "frameIndex": self.frame_index,
            "imageWidth": self.image_width,
            "imageHeight": self.image_height,
        }
        if self.recorded is not None:
            result["recorded"] = self.recorded
        if self.focal_length is not None:
            result["focalLength"] = self.focal_length
        if self.lane_width is not None:
            result["laneWidth"] = self.lane_width
        if self.bow is not None:
            result["bow"] = self.bow
        if self.lens is not None:
            result["lens"] = self.lens.to_dict()
        if self.path:
            result["path"] = [sample.to_dict() for sample in self.path]
        if self.reach is not None:
            result["reach"] = list(self.reach)
        if self.between is not None:
            result["between"] = list(self.between)
        return result

    @staticmethod
    def from_dict(data: object) -> Calibration:
        obj = read_object(data, "Calibration")
        image, world = (
            tuple(Vector2.from_dict(p) for p in read_list(read_field(obj, key), key))
            for key in ("imagePoints", "worldPoints")
        )

        def frames(key: str) -> tuple[int, int] | None:
            if key not in obj:
                return None
            first, last = read_list(obj[key], key)
            if not isinstance(first, int) or not isinstance(last, int):
                raise InvalidDataError(f"{key} is two frames")
            return first, last

        return Calibration(
            to_enum(read_field(obj, "source"), CalibrationSource, "calibration source"),
            image,
            world,
            read_int(obj, "frameIndex"),
            read_int(obj, "imageWidth"),
            read_int(obj, "imageHeight"),
            read_str(obj, "recorded") if "recorded" in obj else None,
            read_float(obj, "focalLength") if "focalLength" in obj else None,
            read_float(obj, "laneWidth") if "laneWidth" in obj else None,
            read_float(obj, "bow") if "bow" in obj else None,
            Lens.from_dict(obj["lens"]) if "lens" in obj else None,
            tuple(CameraSample.from_dict(s) for s in read_list(obj.get("path", []), "path")),
            frames("reach"),
            frames("between"),
        )
