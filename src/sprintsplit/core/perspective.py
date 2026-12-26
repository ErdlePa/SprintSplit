"""The camera behind a ground calibration, and the athlete's poses seen from the side without perspective.

A homography of the ground fixes the camera up to its focal length; with the principal point in the image
centre and square pixels the focal length follows from the homography as well (Zhang). Every joint is then
the point where its viewing ray meets the vertical plane the athlete runs in, a leg the one its foot stands
in: angles, heights and ways in that plane are true, however obliquely the camera looks at the lane.

World coordinates: metres, x along the ground calibration's x axis (along the lane), y across, z up.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.camera import CameraSample, follows_ground
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.kinematics import RunningDirection
from sprintsplit.core.lens import Lens
from sprintsplit.core.model import Joint, Keypoint, PoseCandidate, PoseFrame, PoseSequence, Side

type Matrix = NDArray[np.float64]

_FEET = tuple(j for side in Side for j in (Joint.ankle(side), Joint.big_toe(side), Joint.heel(side)))
GROUND_SHARE = 0.15
"""Share of the frames in which a sprinter's foot, the lower one, is on the ground at least: where it is
nearest the camera that often, it stands (in flight it looks farther away, the more so the lower the
camera)."""
MAXIMUM_STANCE = 0.15
"""Metres a foot is taken to stand at most beside the athlete's plane: farther is the feet's noise."""


def turns(vectors: Matrix) -> Matrix:
    """The rotations by each row of `vectors` (axis times angle, radians)."""
    angles = np.linalg.norm(vectors, axis=1)
    axes = vectors / np.where(angles < 1e-12, 1.0, angles)[:, None]
    cross = np.zeros((len(vectors), 3, 3))
    cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = -axes[:, 2], axes[:, 1], -axes[:, 0]
    cross[:, 1, 0], cross[:, 2, 0], cross[:, 2, 1] = axes[:, 2], -axes[:, 1], axes[:, 0]
    turns = (
        np.eye(3)
        + np.sin(angles)[:, None, None] * cross
        + (1 - np.cos(angles))[:, None, None] * cross @ cross
    )
    turns[angles < 1e-12] = np.eye(3)
    return np.asarray(turns)


def focal_from_homography(world_to_image: Matrix, centre: Vector2) -> float | None:
    """The focal length in pixels that makes the ground's axes perpendicular and equally scaled; `None` if
    the ground is seen without perspective (straight from above), where it cannot be told."""
    shift = np.array([[1, 0, -centre.x], [0, 1, -centre.y], [0, 0, 1]], dtype=np.float64)
    h = shift @ world_to_image
    h = h / np.linalg.norm(h)
    (a1, a2, _), (b1, b2, _), (c1, c2, _) = h.tolist()
    # Unknown u = 1/f²: (a1 a2 + b1 b2) u + c1 c2 = 0 and (a1² + b1² - a2² - b2²) u + c1² - c2² = 0.
    rows = np.array([[a1 * a2 + b1 * b2], [a1**2 + b1**2 - a2**2 - b2**2]])
    rhs = -np.array([c1 * c2, c1**2 - c2**2])
    if float(np.linalg.norm(rhs)) < 1e-9 * float(np.linalg.norm(rows)):
        return None
    u = float(np.linalg.lstsq(rows, rhs, rcond=None)[0][0])
    return 1 / math.sqrt(u) if u > 0 else None


@dataclass(frozen=True, slots=True)
class PinholeCamera:
    """`rotation` takes world directions to the camera's (x right, y up, z ahead); `position` is the camera
    centre in the world, above the ground."""

    focal: float
    centre: Vector2
    rotation: tuple[tuple[float, ...], ...]
    position: tuple[float, float, float]
    lens: Lens | None = None
    """How the picture is bent, if known: taken out of image points and put into them again."""
    # Fixed arrays that every projected point needs.
    _axes: Matrix = dataclasses.field(init=False, repr=False, compare=False)
    _origin: Matrix = dataclasses.field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_axes", np.array(self.rotation))
        object.__setattr__(self, "_origin", np.array(self.position))

    @staticmethod
    def from_homography(
        image_to_world: Matrix,
        image_width: int,
        image_height: int,
        focal: float | None = None,
        lens: Lens | None = None,
    ) -> PinholeCamera | None:
        """The camera that sees the ground as `image_to_world` maps it (from the picture without the bends of
        `lens`); `focal` (pixels) if known, else from the homography. `None` without perspective."""
        centre = Vector2(image_width / 2, image_height / 2)
        world_to_image = np.linalg.inv(image_to_world)
        f = focal or focal_from_homography(world_to_image, centre)
        if f is None or not math.isfinite(f) or f <= 0:
            return None
        k_inverse = np.array([[1 / f, 0, -centre.x / f], [0, 1 / f, -centre.y / f], [0, 0, 1]])
        g = k_inverse @ world_to_image
        scale = 2 / (np.linalg.norm(g[:, 0]) + np.linalg.norm(g[:, 1]))
        if g[2, 2] * scale < 0:  # the world origin lies ahead of the camera
            scale = -scale
        r1, r2, t = g[:, 0] * scale, g[:, 1] * scale, g[:, 2] * scale
        u, _, vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
        rotation = u @ vt
        position = -rotation.T @ t
        if position[2] < 0:  # the ground's axes span it the other way round: z is up after all
            rotation = rotation @ np.diag([1.0, 1.0, -1.0])
            position = -rotation.T @ t
        return PinholeCamera(
            f,
            centre,
            tuple(tuple(float(v) for v in row) for row in rotation),
            (float(position[0]), float(position[1]), float(position[2])),
            lens,
        )

    def ray(self, point: Vector2) -> tuple[float, float, float]:
        # In plain numbers: every joint of a clip comes through here, one by one, and for a single point NumPy
        # takes several times longer.
        point = point if self.lens is None else self.lens.straight(point)
        x, y = (point.x - self.centre.x) / self.focal, (point.y - self.centre.y) / self.focal
        (a, b, c), (d, e, f), (g, h, i) = self.rotation
        return a * x + d * y + g, b * x + e * y + h, c * x + f * y + i

    def ground(self, point: Vector2) -> Vector2 | None:
        """Where the image point lies on the ground; `None` above the horizon."""
        ray, c = self.ray(point), self.position
        if ray[2] >= 0:
            return None
        s = -c[2] / ray[2]
        return Vector2(c[0] + s * ray[0], c[1] + s * ray[1])

    def on_plane(self, point: Vector2, across: float) -> Vector2 | None:
        """Where the image point lies on the vertical plane `y = across` along the lane: `(x, height)`.
        `None` if that plane is not ahead of the camera there."""
        ray, c = self.ray(point), self.position
        if abs(ray[1]) < 1e-12:
            return None
        s = (across - c[1]) / ray[1]
        if s <= 0:
            return None
        return Vector2(c[0] + s * ray[0], c[2] + s * ray[2])

    def project(self, x: float, y: float, z: float) -> Vector2 | None:
        """The image point of a world point; `None` behind the camera."""
        right, up, ahead = (self._axes @ (np.array([x, y, z]) - self._origin)).tolist()
        if ahead <= 0:
            return None
        seen = Vector2(self.centre.x + self.focal * right / ahead, self.centre.y + self.focal * up / ahead)
        return seen if self.lens is None else self.lens.bent(seen)


def background_offsets(samples: Sequence[CameraSample], reference: int) -> Callable[[int], Vector2]:
    """How far the picture of a frame has moved against the one of frame `reference`: subtracting it puts a
    point where it would be without panning (shortcut: the zoom is ignored)."""
    if not samples:
        return lambda index: Vector2(0, 0)
    at = np.array([c.frame_index for c in samples], dtype=float)
    xs, ys = np.array([c.x for c in samples]), np.array([c.y for c in samples])

    def position(index: int) -> Vector2:
        return Vector2(float(np.interp(index, at, xs)), float(np.interp(index, at, ys)))

    origin = position(reference)
    return lambda index: position(index) - origin


type _Moves = Callable[[int], NDArray[np.float64]]
"""The homography taking the picture of the reference frame to that of a frame."""


def ground_moves(samples: Sequence[CameraSample], reference: int, image_width: float) -> _Moves | None:
    """How the ground moved from the picture of frame `reference` on; `None` unless it was followed while the
    camera moved."""
    if not follows_ground(samples, image_width):
        return None
    found = [s for s in samples if s.ground is not None]  # a sample without it is bridged
    at = np.array([s.frame_index for s in found], dtype=float)
    matrices = np.array([s.ground for s in found], dtype=float)

    def ground(index: int) -> NDArray[np.float64]:
        # Neighbouring samples differ little: their matrices (determinant 1) are blended number by number.
        return np.array([np.interp(index, at, matrices[:, k]) for k in range(9)]).reshape(3, 3)

    origin = np.linalg.inv(ground(reference))
    return lambda index: ground(index) @ origin


def _through(moves: _Moves, forward: bool) -> Callable[[Vector2, int], Vector2]:
    @functools.cache  # the same for all joints of a frame
    def matrix(index: int) -> NDArray[np.float64]:
        return moves(index) if forward else np.linalg.inv(moves(index))

    def mapped(point: Vector2, index: int) -> Vector2:
        x, y, w = (matrix(index) @ np.array([point.x, point.y, 1.0])).tolist()
        return Vector2(x / w, y / w) if abs(w) > 1e-12 else point

    return mapped


def through(matrix: NDArray[np.float64], start: Vector2, end: Vector2) -> tuple[Vector2, Vector2] | None:
    """The part of the line from `start` to `end` that the homography `matrix` keeps in front of the camera,
    mapped; `None` if none of it. A point behind the camera would show mirrored through the horizon."""
    a, b = (matrix @ np.array([p.x, p.y, 1.0]) for p in (start, end))
    near = 1e-3 * max(abs(a[2]), abs(b[2]))
    if a[2] <= near and b[2] <= near:
        return None
    if a[2] <= near or b[2] <= near:
        cut = (near - a[2]) / (b[2] - a[2])
        if a[2] <= near:
            a = a + cut * (b - a)
        else:
            b = a + cut * (b - a)
    return Vector2(float(a[0] / a[2]), float(a[1] / a[2])), Vector2(float(b[0] / b[2]), float(b[1] / b[2]))


def ground_mapping(
    samples: Sequence[CameraSample], reference: int, image_width: float, forward: bool = False
) -> Callable[[Vector2, int], Vector2] | None:
    """Where a point of the ground in the picture of a frame lies in the picture of frame `reference`, as the
    ground was followed; `forward` the other way round. `None` unless the camera moved and the samples
    follow the ground (see `follows_ground`)."""
    moves = ground_moves(samples, reference, image_width)
    return None if moves is None else _through(moves, forward)


def ground_points(
    samples: Sequence[CameraSample], reference: int, image_width: float
) -> Callable[[Vector2, int], Vector2]:
    """`ground_mapping`, or where the ground was not followed the point less the background's shift."""
    moved = background_offsets(samples, reference)
    return ground_mapping(samples, reference, image_width) or (lambda point, index: point - moved(index))


def plane_mapping(
    samples: Sequence[CameraSample],
    reference: int,
    camera: PinholeCamera,
    across: float,
    forward: bool = False,
) -> Callable[[Vector2, int], Vector2] | None:
    """As `ground_mapping`, for points of the vertical plane `y = across` along the lane; `camera` is the one
    of frame `reference`.

    A camera held in the hand does not only turn but moves a little, which shifts the near ground more than
    the athlete some metres away. Knowing the ground's plane, its homography tells both apart (it is the
    turn `Q` plus the move `c` over the camera's height); the plane's homography follows from them.
    """
    moves = ground_moves(samples, reference, 2 * camera.centre.x)
    height, distance = camera.position[2], across - camera.position[1]
    if moves is None or height <= 0 or abs(distance) < 1e-6:
        return None
    lens = np.array([[camera.focal, 0, camera.centre.x], [0, camera.focal, camera.centre.y], [0, 0, 1]])
    unlens = np.linalg.inv(lens)
    rotation = np.array(camera.rotation)
    up, side = rotation @ np.array([0.0, 0.0, 1.0]), rotation @ np.array([0.0, 1.0, 0.0])
    along = np.cross(side, up)
    basis = np.column_stack([side, along, np.cross(side, along)])

    def plane(index: int) -> NDArray[np.float64]:
        # On the ground (normal `up`, `height` below): M = λ·Q·(I + c·upᵀ / height), c in the camera's axes.
        m = unlens @ moves(index) @ lens
        a, b = m @ side, m @ along
        scale = (np.linalg.norm(a) + np.linalg.norm(b)) / 2
        u, _, vt = np.linalg.svd(np.column_stack([a / scale, b / scale, np.cross(a, b) / scale**2]) @ basis.T)
        turn = u @ vt
        moved = turn.T @ m @ up / scale - up  # c / height
        return np.asarray(lens @ turn @ (np.eye(3) - height / distance * np.outer(moved, side)) @ unlens)

    return _through(plane, forward)


def unpanned(
    samples: Sequence[CameraSample],
    reference: int,
    focal: float,
    centre: Vector2,
    forward: bool = False,
) -> Callable[[Vector2, int], Vector2]:
    """Where an image point of a frame lies in the picture of frame `reference`, for a camera that turns
    (pans and tilts) about itself; `forward` the other way round. The background's offset tells how far it
    turned (shortcut: no roll, no zoom, no lens; see `ground_mapping` and `plane_mapping` for a camera held in
    the hand)."""
    moved = background_offsets(samples, reference)

    @functools.cache  # the same for all joints of a frame
    def turned(index: int) -> tuple[Vector2, list[list[float]] | None]:
        """How far the background moved, and the turn that brings the view's centre there."""
        m = moved(index)
        if m.x == 0 and m.y == 0:
            return m, None
        to = np.array([m.x / focal, m.y / focal, 1.0])
        to /= np.linalg.norm(to)
        axis = np.array([-to[1], to[0], 0.0])
        sine, cosine = float(np.linalg.norm(axis)), float(to[2])
        axis /= sine
        cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        turn = np.eye(3) + sine * cross + (1 - cosine) * cross @ cross
        return m, (turn if forward else turn.T).tolist()

    def back(point: Vector2, index: int) -> Vector2:
        m, turn = turned(index)
        if turn is None:
            return point
        x, y = (point.x - centre.x) / focal, (point.y - centre.y) / focal
        right, up, ahead = (a * x + b * y + c for a, b, c in turn)
        if ahead <= 0:
            return point + m if forward else point - m
        return Vector2(centre.x + focal * right / ahead, centre.y + focal * up / ahead)

    return back


@dataclass(frozen=True, slots=True)
class SideView:
    """The athlete's poses on the plane they run in, in metres: x along the lane, y up."""

    poses: PoseSequence
    direction: RunningDirection | None
    """Along the plane's x; `None` if the athlete stays put."""
    lane: float
    """Where across the lane (world y) the plane lies."""
    mirrored: bool
    """Whether the plane's x runs leftward in the picture."""
    camera: PinholeCamera
    depths: Mapping[Side, float]
    """Where across the lane the plane of each leg lies."""
    forward: Callable[[Vector2, int], Vector2] = dataclasses.field(compare=False, repr=False)
    """Where a point of the reference frame's picture shows in that of another frame."""

    def facing(self, image_direction: RunningDirection) -> RunningDirection:
        """The running direction along the plane: as the athlete moves in it, else from the picture's."""
        if self.direction is not None:
            return self.direction
        if not self.mirrored:
            return image_direction
        return (
            RunningDirection.LEFTWARD
            if image_direction is RunningDirection.RIGHTWARD
            else RunningDirection.RIGHTWARD
        )

    def image_point(self, point: Vector2, index: int) -> Vector2 | None:
        """Where a point of the plane (metres) shows in the picture of frame `index`. shortcut: a point of a
        leg shows up to about a percent of its way from the picture's centre off, as its own plane lies a
        little nearer or farther."""
        seen = self.camera.project(point.x, self.lane, point.y)
        return None if seen is None else self.forward(seen, index)

    def on_lane(self, point: Vector2, side: Side) -> Vector2:
        """A point of the leg `side` as it lies on the lane's plane, for two feet side by side (in the
        blocks), which the planes of the legs would set apart along the lane."""
        x, across, height = self.camera.position
        scale = (self.lane - across) / (self.depths[side] - across)
        return Vector2(x + (point.x - x) * scale, height + (point.y - height) * scale)


def _on_ground(across: Sequence[float], camera: float) -> float:
    """Where a foot stands across the lane: of the places it seems to touch the ground, those nearest the
    camera (at `camera` across); in flight it seems to land further away."""
    share = GROUND_SHARE if camera <= float(np.median(across)) else 1 - GROUND_SHARE
    return float(np.percentile(across, 100 * share))


_RAN = 0.1
"""Share of half the picture's width somebody has to move to tell which way they run."""


def _standing(
    sequence: PoseSequence,
    camera: PinholeCamera,
    reference: int,
    samples: Sequence[CameraSample],
    lane_width: float | None,
    plane: float | None = None,
) -> tuple[float, dict[Side, float]] | None:
    """Where across the lane the athlete's plane lies (see `side_view`), and each foot, moved along with it;
    `None` without feet on the ground."""
    feet_back = ground_mapping(samples, reference, 2 * camera.centre.x) or unpanned(
        samples, reference, camera.focal, camera.centre
    )
    across: dict[Side, list[float]] = {side: [] for side in Side}
    for frame in sequence.frames:
        if frame.pose is None:
            continue
        feet = [(p, j) for j in _FEET if (p := frame.pose.position(j)) is not None]
        if not feet:
            continue
        lowest, joint = min(feet, key=lambda f: f[0].y)
        if (ground := camera.ground(feet_back(lowest, frame.index))) is not None and joint.side is not None:
            across[joint.side].append(ground.y)
    if not any(across.values()):
        return None
    # Between the feet, however often each was seen.
    stood = {side: _on_ground(found, camera.position[1]) for side, found in across.items() if found}
    middle = statistics.fmean(stood.values())
    if plane is None and lane_width:
        plane = (math.floor(middle / lane_width) + 0.5) * lane_width
    shift = 0.0 if plane is None else plane - middle
    return middle + shift, {side: value + shift for side, value in stood.items()}


def athlete_lane(
    sequence: PoseSequence,
    camera: PinholeCamera,
    reference: int,
    samples: Sequence[CameraSample],
    lane_width: float | None,
) -> float | None:
    """`SideView.lane` of `side_view` without a `plane`, in a fraction of its time."""
    found = _standing(sequence, camera, reference, samples, lane_width)
    return None if found is None else found[0]


def side_view(
    sequence: PoseSequence,
    camera: PinholeCamera,
    reference: int,
    samples: Sequence[CameraSample] = (),
    plane: float | None = None,
    lane_width: float | None = None,
    step_width: float | None = None,
) -> SideView | None:
    """`sequence` (image pixels) on the athlete's plane. Its place across the lane is `plane` (metres
    across), else the middle of the lane the feet were on the ground in, if the lane lines lie `lane_width`
    apart: a runner is about in the middle, and how far across the feet seem to land is the least certain
    thing about a low camera. Otherwise it is where the feet were. The legs lie on planes of their own, as
    far to either side as their feet landed relative to the other foot (the footprints: one foot lands right
    of the middle, one left), or with a `step_width` that far apart (metres) around the plane, the left one on
    the left of their way (which seemed nearer the camera was often the wrong one, and made steps up to 6 %
    longer or shorter). `reference` is the frame the calibration holds for. `None` without
    feet on the ground."""
    found = _standing(sequence, camera, reference, samples, lane_width, plane)
    if found is None:
        return None
    lane, stood = found
    back = unpanned(samples, reference, camera.focal, camera.centre)
    if step_width is not None and len(stood) == 2:
        half = math.copysign(step_width / 2, stood[Side.LEFT] - stood[Side.RIGHT])
        way = [back(c, f.index).x for f in sequence.frames if f.pose and (c := f.pose.hip_center) is not None]
        if len(way) > 1 and abs(way[-1] - way[0]) > _RAN * camera.centre.x:
            # Who runs to the right in the picture has their left side away from the camera.
            away = math.copysign(step_width / 2, lane - camera.position[1])
            half = away if way[-1] > way[0] else -away
        stood = {Side.LEFT: lane + half, Side.RIGHT: lane - half}
    # Each leg in the plane its foot stands in: the one nearer the camera, put on the athlete's plane, would
    # come out larger and lower, which tilts the lines from it to the body (the take-off angle) by degrees.
    legs = {
        joint: lane + max(-MAXIMUM_STANCE, min(MAXIMUM_STANCE, stood[side] - lane)) if side in stood else lane
        for side in Side
        for joint in Joint.leg(side)
    }

    planes = {at: plane_mapping(samples, reference, camera, at) or back for at in {lane, *legs.values()}}

    def flat(frame: PoseFrame) -> PoseFrame:
        if frame.pose is None:
            return frame
        joints = {}
        for joint, keypoint in frame.pose.joints.items():
            at = legs.get(joint, lane)
            position = camera.on_plane(planes[at](keypoint.position, frame.index), at)
            if position is not None:
                joints[joint] = Keypoint(position, keypoint.confidence, keypoint.is_interpolated)
        return dataclasses.replace(frame, pose=PoseCandidate(joints) if joints else None)

    depths = {side: legs[Joint.ankle(side)] for side in Side}
    poses = dataclasses.replace(
        sequence, frames=tuple(flat(f) for f in sequence.frames), image_width=1, image_height=1
    )
    hips = [c.x for f in poses.frames if f.pose is not None and (c := f.pose.hip_center) is not None]
    direction = None
    if len(hips) > 1 and abs(hips[-1] - hips[0]) > 0.5:
        direction = RunningDirection.RIGHTWARD if hips[-1] > hips[0] else RunningDirection.LEFTWARD
    middle = statistics.median(hips) if hips else 0.0
    ends = [camera.project(x, lane, 0.0) for x in (middle, middle + 1)]
    mirrored = ends[0] is not None and ends[1] is not None and ends[1].x < ends[0].x
    forward = plane_mapping(samples, reference, camera, lane, forward=True) or unpanned(
        samples, reference, camera.focal, camera.centre, forward=True
    )
    return SideView(poses, direction, lane, mirrored, camera, depths, forward)
