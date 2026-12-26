import dataclasses
import math
from collections.abc import Sequence

import numpy as np

from sprintsplit.core.calibration import Calibration, CalibrationSource
from sprintsplit.core.camera import CameraSample
from sprintsplit.core.conepath import follow
from sprintsplit.core.cones import ConeRow
from sprintsplit.core.events import Contact, EventKind, KeyframeEvent
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.lens import Lens
from sprintsplit.core.model import Joint, Keypoint, PoseCandidate, PoseFrame, PoseSequence, Side
from sprintsplit.core.modes import RunMode
from sprintsplit.core.perspective import PinholeCamera
from sprintsplit.core.placement import calibrated_view

_DOWN, _OFF = EventKind.TOUCHDOWN, EventKind.TOE_OFF
WIDTH, HEIGHT, FOCAL, LANE = 1920, 1080, 1480.0, 1.21


def test_a_panning_camera_is_followed_by_the_cones() -> None:
    for lens in (None, Lens(0.054, -0.037, WIDTH, HEIGHT)):
        check_pan(lens)


def check_pan(lens: Lens | None) -> None:
    """A handheld camera pans along with a runner at 10 m/s past two rows of ten cones; the calibration starts
    from one picture with a focal length 4 % off."""
    rng = np.random.default_rng(3)
    frames = range(0, 121)  # 120 fps
    runner = [-0.5 + 10 * i / 120 for i in frames]

    def camera(i: int) -> PinholeCamera:
        x, y, z = 4.5 + 0.1 * i / 120, -8.0, 1.6
        yaw, pitch = math.atan2(runner[i] - x, -y), 0.03
        ahead = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch)])
        right = np.cross(ahead, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        axes = np.array([right, np.cross(right, ahead), ahead])
        return PinholeCamera(
            FOCAL, Vector2(WIDTH / 2, HEIGHT / 2), tuple(tuple(r) for r in axes.tolist()), (x, y, z), lens
        )

    def shown(i: int, x: float, y: float, z: float = 0.0) -> Vector2:
        point = camera(i).project(x, y, z)
        assert point is not None
        return point

    off = {y: rng.normal(0, 0.005, 10) for y in (0.0, LANE)}  # nobody sets them to the millimetre

    def cones(i: int, y: float, among: Sequence[int] = range(10)) -> list[Vector2]:
        seen = [shown(i, x + float(off[y][x]), y) for x in among]
        return [
            p + Vector2(*rng.normal(0, 0.7, 2).tolist()) for p in seen if 0 < p.x < WIDTH and 0 < p.y < HEIGHT
        ]

    spots = {i: (*cones(i, 0.0), *cones(i, LANE), Vector2(700, 90)) for i in range(0, 121, 3)}

    def pose(i: int, across: float = LANE / 2) -> PoseFrame:
        hip = Keypoint(shown(i, runner[i], LANE / 2, 0.95), 1.0)
        toe = Keypoint(shown(i, runner[i], across, 0.02), 1.0)
        joints = {
            Joint.LEFT_HIP: hip,
            Joint.RIGHT_HIP: hip,
            Joint.LEFT_BIG_TOE: toe,
            Joint.RIGHT_BIG_TOE: toe,
        }
        return PoseFrame(i, i / 120, PoseCandidate(joints))

    athlete = PoseSequence(tuple(pose(i) for i in frames), 120.0, WIDTH, HEIGHT)
    origin = shown(0, 4.5, 20.0)
    background = tuple(CameraSample(i, shown(i, 4.5, 20.0).x - origin.x, 0.0, 0.0) for i in range(0, 121, 12))
    ends = [(x, y) for x in (3.0, 6.0) for y in (0.0, LANE)]
    single = Calibration(
        CalibrationSource.LANES,
        tuple(shown(60, x, y) for x, y in ends),
        tuple(Vector2(x, y) for x, y in ends),
        60,
        WIDTH,
        HEIGHT,
        focal_length=1.04 * FOCAL,
        lane_width=LANE,
        lens=lens,
    )
    rows = [ConeRow(tuple(shown(60, x, y) for x in range(2, 8)), tuple(range(6))) for y in (0.0, LANE)]

    found = follow(single, rows, spots, athlete, background, LANE)
    assert found is not None
    assert found.focal_length is not None
    assert abs(found.focal_length / FOCAL - 1) < 0.01
    assert found.reach == (0, 120)
    assert found.between is not None  # 0 m to 9 m, the runner starting at -0.5 m
    assert np.allclose(found.between, (6, 114), atol=1)
    assert Calibration.from_dict(found.to_dict()) == found
    view = calibrated_view(athlete, found, background, None)
    assert view is not None
    way = [f.pose.hip_center.x for f in view.poses.frames if f.pose is not None and f.pose.hip_center]
    assert abs(abs(way[-1] - way[0]) - 10.0) < 0.05
    # A planted point stays where it is, in the picture the calibration holds for and back.
    back = found.carried(background, found.frame_index)
    assert back is not None
    for i in (12, 110):
        place = found.to_world(back(shown(i, 5.0, LANE), i))
        assert place.distance_to(found.to_world(shown(found.frame_index, 5.0, LANE))) < 0.05
    assert view.image_point(Vector2(way[30], 0.95), 30) is not None
    # Cones that only a few pictures show hold the camera of these.
    late = {i: (0.0, LANE) for i in spots if i >= 105}
    rarely = {
        i: tuple(p for y in (0.0, LANE) for p in cones(i, y, (8, 9) if i in late else range(8)))
        for i in spots
    }
    held = follow(single, rows, rarely, athlete, background, LANE)
    assert held is not None
    carried = held.carried(background, held.frame_index)
    assert carried is not None
    for i in late:
        place = held.to_world(carried(shown(i, 8.5, LANE / 2), i))
        assert place.distance_to(held.to_world(shown(held.frame_index, 8.5, LANE / 2))) < 0.1
    # Far from the cones the footprints do not tell where in the lane the athlete runs.
    drifting = dataclasses.replace(
        athlete, frames=tuple(pose(i, LANE / 2 if i < 60 else 0.9 * LANE) for i in frames)
    )
    contacts = [
        Contact(*(KeyframeEvent(k, side, i / 120, i) for k, i in ((_DOWN, t), (_OFF, t + 12))))
        for side, t in ((Side.LEFT, 10), (Side.RIGHT, 35), (Side.LEFT, 70), (Side.RIGHT, 95))
    ]
    near = dataclasses.replace(found, reach=(0, 60))
    lanes = [calibrated_view(drifting, c, background, RunMode.TOP_SPEED, contacts) for c in (near, found)]
    assert lanes[0] is not None
    assert lanes[1] is not None
    assert abs(lanes[0].lane - LANE / 2) < 0.05
    assert abs(lanes[1].lane - LANE / 2) > 0.15
    # Only one row, or cones that never show, tell no camera; the caller keeps the single picture's.
    assert follow(single, rows[:1], spots, athlete, background, LANE) is None
    assert follow(single, rows, dict.fromkeys(spots, ()), athlete, background, LANE) is None
    # Without the cones' path nothing can be measured in a pan.
    assert dataclasses.replace(found, path=(), reach=None).fails_panning(background)
    assert not found.fails_panning(background)
