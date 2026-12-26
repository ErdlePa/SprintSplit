import dataclasses

import pytest

from sprintsplit.core.athlete import AthletePoses
from sprintsplit.core.camera import CameraSample
from sprintsplit.core.errors import NoPersonDetectedError
from sprintsplit.core.following import AthleteSelection
from sprintsplit.core.geometry import Rect2, Vector2
from sprintsplit.core.kinematics import RunningDirection
from sprintsplit.core.model import PoseCandidate
from sprintsplit.core.prospects import uncut
from sprintsplit.core.quality import QualityIssue, RecordingQuality
from sprintsplit.core.tracking import PoseTracker, RawDetections, Track
from tests.core.synthetic import SyntheticRunner, placed, with_poses

RUNNER = SyntheticRunner()
COACH = SyntheticRunner(speed_pixels_per_second=0, start_x=1750, hip_height=450)


def scene(missing: range = range(0)) -> list[list[PoseCandidate]]:
    """A standing coach plus the running athlete, in alternating order."""
    detections = []
    for i, t in enumerate(RUNNER.times):
        people = [COACH.pose(0)]
        if i not in missing:
            people.insert(i % 2, RUNNER.pose(t))
        detections.append(people)
    return detections


def raw(detections: list[list[PoseCandidate]], failed_frames: int = 0) -> RawDetections:
    return RawDetections(tuple(RUNNER.times), tuple(map(tuple, detections)), 120, 1920, 1080, failed_frames)


def followed(people: list[list[PoseCandidate]], track_id: int | None = None) -> list[PoseCandidate | None]:
    """The athlete's pose in every frame."""
    return [f.pose for f in AthletePoses.make(raw(people), track_id=track_id).raw.frames]


def hips(pose: PoseCandidate) -> Vector2:
    assert pose.hip_center is not None
    return pose.hip_center


def test_the_athlete_is_picked_followed_and_rated() -> None:
    assert Rect2(0, 0, 2, 2).intersection_over_union(Rect2(1, 0, 3, 2)) == pytest.approx(1 / 3)
    detections, running = raw(scene()), [RUNNER.pose(t) for t in RUNNER.times]
    auto = AthletePoses.make(detections)
    assert auto.direction is RunningDirection.RIGHTWARD
    assert [f.pose for f in auto.raw.frames] == running
    # The user clicks somebody else.
    clicked = PoseTracker.track_at(hips(COACH.pose(0)), 0, detections.tracks())
    assert clicked is not None
    manual = AthletePoses.make(detections, track_id=clicked.id)
    assert (manual.track_id, manual.direction) == (clicked.id, None)  # the coach stands still
    assert PoseTracker.track_at(Vector2(5000, 5000), 0, detections.tracks()) is None
    assert AthletePoses.from_dict(manual.to_dict()) == manual
    # A background that moves right faster than the athlete does: they run to the left, the camera faster.
    camera = (CameraSample(0, 0, 0, 0), CameraSample(len(running) - 1, 5000, 0, 0))
    backwards = AthleteSelection.select(dataclasses.replace(detections, camera=camera), auto.track_id)
    assert backwards.direction is RunningDirection.LEFTWARD
    # Somebody jogging past the whole time loses to the sprinter crossing the picture in a third of it.
    jogger = SyntheticRunner(speed_pixels_per_second=150, start_x=1300)
    people = [[jogger.pose(t), *running[i : i + (60 <= i < 100)]] for i, t in enumerate(RUNNER.times)]
    assert followed(people)[80] == running[80]
    # A track handed to somebody sitting, a third their size, is not the fastest.
    sitting = placed(COACH.pose(0), scale=0.35)
    handed = Track(1, (*running[:40], *[sitting] * (len(running) - 40)))
    assert PoseTracker.main_track([handed, Track(0, tuple(running))]) is not handed

    # Lost for longer than the tracker bridges: it starts a new track, the athlete is followed into it.
    split = raw(scene(missing=range(50, 65)))
    assert len(split.tracks()) == 3
    after = [f.pose for f in AthletePoses.make(split).raw.frames]
    assert after == [None if 50 <= i < 65 else p for i, p in enumerate(running)]
    # A person far away appearing during a loss: the tracker jumps over, the athlete does not. Clicking them
    # in that very track starts there.
    height = 2.5 * (running[60].bounding_box or Rect2(0, 0, 0, 0)).height
    stranger, people = placed(running[60], Vector2(0, height)), scene(missing=range(52, 66))
    people[60].append(stranger)
    after = followed(people)
    assert stranger not in after
    assert after[70] == running[70]
    holding = next(t for t in raw(people).tracks() if t.pose(60) == stranger)
    assert holding.pose(40) == running[40]
    assert AthleteSelection.select(raw(people), holding.id, start=60).raw.frames[60].pose == stranger
    # Lost right next to somebody else, who is within reach: that person stays that person.
    neighbour = placed(running[50], Vector2(200, 0))
    people = [[p, neighbour] if i < 50 else [p] if i == 50 else [neighbour] for i, p in enumerate(running)]
    assert followed(people, 0) == [p if i <= 50 else None for i, p in enumerate(running)]

    # Somebody standing where a sprinter lost for a moment would be by now is not the sprinter.
    sprinter = SyntheticRunner(speed_pixels_per_second=2000, start_x=100)
    fast = [sprinter.pose(t) for t in sprinter.times]
    people = [[p] if i < 50 else [fast[62]] if i >= 62 else [] for i, p in enumerate(fast)]
    assert not any(followed(people, 0)[50:])
    # Somebody small in the background, whom the sprinter passes closely, does not end the track.
    far_off = placed(fast[30], scale=0.45, about=hips(fast[30]))
    after = followed([[p, far_off] if i != 32 else [far_off] for i, p in enumerate(fast)], 0)
    assert [i for i in range(60) if after[i] != fast[i]] == [32]
    # Somebody waiting about as tall hides the sprinter for a moment: the sprinter goes on behind them.
    waiting = placed(fast[48], scale=0.7, about=hips(fast[48]))
    after = followed([[p, waiting] for p in fast])
    assert (after[:48], after[60:80]) == (fast[:48], fast[60:80])
    # A track that begins on somebody small where the sprinter comes in: the sprinter is followed.
    small = placed(running[10], scale=0.15, about=hips(running[10]))
    assert followed([[small] if i < 10 else [p] for i, p in enumerate(running)])[60] == running[60]
    # Run out of the picture, the sprinter's track is handed to somebody stepping out from behind them.
    out = next(i for i, p in enumerate(fast) if hips(p).x > 1890)
    behind = placed(fast[out], Vector2(-20, -70))
    after = followed([[p] if i <= out else [behind] for i, p in enumerate(fast)])
    assert after[out] == fast[out]
    assert not any(after[out + 1 :])
    # Found twice in every frame, the second time less sure: one person.
    doubles = []
    for present, p in zip(scene(), running, strict=True):
        less = {j: dataclasses.replace(k, confidence=k.confidence / 2) for j, k in p.joints.items()}
        doubles.append([*present, placed(PoseCandidate(less), Vector2(4, 0))])
    assert followed(doubles) == running
    # Found again from an earlier analysis: by the track that shows them first, not by one that was the
    # waiting person's before and holds them longer.
    own = Track(0, (*fast[:20], *[None] * (len(fast) - 20)))
    handed = Track(1, (*[waiting] * 20, *fast[20:]))
    assert [(t.id, i) for t, i in PoseTracker.matching(tuple(fast), [handed, own])] == [(0, 0), (1, 20)]
    with pytest.raises(NoPersonDetectedError):
        followed([list[PoseCandidate]() for _ in running])

    # A box that ends at the knees for some frames is made whole for the pose model.
    boxes = [Rect2(x, 640 if 20 <= i < 28 else 570, x + 90, 790) for i, x in enumerate(range(0, 960, 16))]
    whole = uncut([[b] for b in boxes], [i / 120 for i in range(len(boxes))], [[True]] * len(boxes))
    assert [found.min_y for [found] in whole] == [570] * len(boxes)

    # The recording is rated: too slow and lost at times, too small, failed frames.
    sequence = RUNNER.sequence()
    good = RecordingQuality.assess(sequence, failed_frames=1)
    assert (good.issues, good.score) == ((), 1)
    slow = SyntheticRunner(frame_rate=30).sequence()
    bad = RecordingQuality.assess(with_poses(slow, dict.fromkeys(range(0, len(slow), 3))))
    assert {QualityIssue.FRAME_RATE_TOO_LOW, QualityIssue.LOW_COVERAGE} <= set(bad.issues)
    assert bad.score < 0.5
    tiny = RecordingQuality.assess(dataclasses.replace(sequence, image_height=5000))
    assert tiny.issues == (QualityIssue.ATHLETE_TOO_SMALL,)
    assert QualityIssue.DETECTION_ERRORS in RecordingQuality.assess(sequence, failed_frames=20).issues
    # A clip that begins before the athlete runs into the picture lacks nothing, unless they stand there.
    through = SyntheticRunner(speed_pixels_per_second=2000, start_x=40, duration=0.9).sequence()
    late = tuple(dataclasses.replace(f, index=f.index + 60, time=f.time + 0.5) for f in through)
    early = tuple(dataclasses.replace(f, pose=None) for f in through.frames[:60])
    assert RecordingQuality.assess(dataclasses.replace(through, frames=(*early, *late))).issues == ()
    still = SyntheticRunner(speed_pixels_per_second=0, start_x=150).sequence()
    unseen = RecordingQuality.assess(with_poses(still, dict.fromkeys(range(60))))
    assert QualityIssue.LOW_COVERAGE in unseen.issues
