import dataclasses

import numpy as np

from sprintsplit.core.edges import through_the_edges
from sprintsplit.core.gait import follow_strides
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.leftright import LeftRightCorrector
from sprintsplit.core.model import Joint, Keypoint, PoseCandidate, PoseSequence, Side
from sprintsplit.core.outliers import OutlierFilter
from sprintsplit.core.smoothing import ConfidenceFilter, GapFiller
from tests.core.synthetic import SyntheticRunner, mirrored, placed, with_poses


def shifted(pose: PoseCandidate | None, joint: Joint, by: Vector2) -> PoseCandidate:
    """The pose with one joint found in the wrong place."""
    assert pose is not None
    keypoint = pose.joints[joint]
    return pose.replacing(joint, dataclasses.replace(keypoint, position=keypoint.position + by))


def max_error(a: PoseSequence, b: PoseSequence, joint: Joint) -> float:
    return float(np.nanmax(np.linalg.norm(a.track_array(joint) - b.track_array(joint), axis=1)))


def test_weak_wrong_and_missing_keypoints_are_put_right() -> None:
    clean = SyntheticRunner().sequence()
    poses = [f.pose for f in clean if f.pose is not None]
    ankle, knee = Joint.LEFT_ANKLE, Joint.LEFT_KNEE
    weak = dataclasses.replace(poses[3].joints[knee], confidence=0.1)
    out = ConfidenceFilter(0.3).apply(with_poses(clean, {3: poses[3].replacing(knee, weak)}))
    assert out.frames[3].position(knee) is None
    assert out.frames[3].position(Joint.RIGHT_KNEE) is not None

    # Short gaps (33 ms) are filled, long ones (333 ms) are not: that would invent motion.
    gaps: dict[int, PoseCandidate | None] = {i: poses[i].replacing(ankle, None) for i in range(10, 14)}
    gaps |= {i: poses[i].replacing(Joint.RIGHT_ANKLE, None) for i in range(40, 80)}
    out = GapFiller(0.1).apply(with_poses(clean, gaps | {20: None}))
    for i in range(10, 14):
        filled = out.frames[i].pose
        assert filled is not None
        assert filled.joints[ankle].is_interpolated
        assert filled.joints[ankle].position.distance_to(poses[i].joints[ankle].position) < 15
    assert all(out.frames[i].position(Joint.RIGHT_ANKLE) is None for i in range(40, 80))
    assert out.frames[20].position(Joint.ROOT) is not None

    # A knee jumping off for a frame, a wrist taken far off for four, an ankle off for eight: put back on
    # their way, nothing else touched.
    assert OutlierFilter().apply(clean) == clean
    wrong = {knee: (range(30, 31), Vector2(0, 120)), Joint.RIGHT_WRIST: (range(50, 54), Vector2(200, -60))}
    wrong[ankle] = (range(80, 88), Vector2(0, 150))
    glitches = {i: shifted(poses[i], j, by) for j, (frames, by) in wrong.items() for i in frames}
    out = OutlierFilter().apply(with_poses(clean, glitches))
    for i, (before, frame) in enumerate(zip(poses, out, strict=True)):
        assert frame.pose is not None
        assert frame.pose.joints.keys() == before.joints.keys()
        for joint, keypoint in frame.pose.joints.items():
            touched = joint in wrong and i in wrong[joint][0]
            assert keypoint.is_interpolated == touched
            assert keypoint.position.distance_to(before.joints[joint].position) < (12 if touched else 1e-9)
    # Single wrong ones before and after a run of good ones, a bone of which is distorted once: no jump.
    singles = {i: shifted(poses[i], j, Vector2(0, -160)) for i, j in ((40, ankle), (48, knee), (56, ankle))}
    out = OutlierFilter().apply(with_poses(clean, singles))
    assert [f.index for f in out if f.pose and f.pose.joints[ankle].is_interpolated] == [40, 56]
    # Both legs drawn on the right one for a while: the left leg is not left there.
    doubled = {}
    for i in range(100, 116):
        right = placed(poses[i], Vector2(3, 0)).joints
        doubled[i] = PoseCandidate(
            {**poses[i].joints, knee: right[knee.mirrored], ankle: right[ankle.mirrored]}
        )
    out = OutlierFilter().apply(with_poses(clean, doubled))
    for i in range(100, 116):
        for joint in (knee, ankle):
            found = out.frames[i].position(joint)
            assert found is None or found.distance_to(poses[i].joints[joint].position) < 25

    # Missing for longer, a leg comes back where the same leg is a stride before and after: a left knee bent
    # more than the right stays so, as the analysis is to tell. The right leg is ~60 px off.
    stride = 2 / SyntheticRunner().step_frequency
    lopsided = SyntheticRunner(left_knee_bend=20).sequence()
    truth = {i: f.pose for i, f in enumerate(lopsided) if f.pose is not None}
    gone = with_poses(lopsided, {i: truth[i].replacing(ankle, None) for i in range(55, 75)})
    out, _ = follow_strides(gone, stride, np.full(len(lopsided), 360.0))
    for i in range(55, 75):
        found = out.frames[i].position(ankle)
        assert found is not None
        assert found.distance_to(truth[i].joints[ankle].position) < 25

    # The detector puts the joints out of a picture 700 wide on its edge and loses the athlete as the hips
    # leave it; shown, the athlete runs on as a stride before, out of the picture.
    width = 700.0
    whole = SyntheticRunner(duration=1.4).sequence()
    cut: dict[int, PoseCandidate | None] = {}
    for i, frame in enumerate(whole):
        assert frame.pose is not None
        on_edge = {
            j: dataclasses.replace(k, position=Vector2(min(k.position.x, width - 1), k.position.y))
            for j, k in frame.pose.joints.items()
        }
        cut[i] = PoseCandidate(on_edge) if frame.pose.joints[Joint.ROOT].position.x <= width else None
    shown = through_the_edges(dataclasses.replace(with_poses(whole, cut), image_width=width), stride)
    present = [(f.pose, g.pose) for f, g in zip(shown, whole, strict=True) if f.pose and g.pose]
    assert all(
        k.position.distance_to(b.joints[j].position) < 14 for a, b in present for j, k in a.joints.items()
    )
    assert all(k.position.x > width for k in present[-1][0].joints.values())
    inside = SyntheticRunner(start_x=400).sequence()  # away from the edges: as detected
    assert through_the_edges(inside, stride) == inside


def test_left_right_corrector_repairs_swapped_legs_and_keeps_clean_data() -> None:
    truth = SyntheticRunner().sequence()
    assert LeftRightCorrector().apply(truth) == truth
    swapped: dict[int, PoseCandidate | None] = {}
    for i in [*range(15, 19), 33, *range(70, 76)]:  # bursts where the legs do not overlap
        pose = truth.frames[i].pose
        assert pose is not None
        joints = dict(pose.joints)
        for j in Joint.leg(Side.LEFT):
            if j in joints or j.mirrored in joints:
                joints[j], joints[j.mirrored] = pose.joints[j.mirrored], pose.joints[j]
        swapped[i] = PoseCandidate(joints)
    seq = with_poses(truth, swapped)
    assert max_error(seq, truth, Joint.LEFT_ANKLE) > 50
    out = LeftRightCorrector().apply(seq)
    assert max_error(out, truth, Joint.LEFT_ANKLE) < 1e-9
    assert max_error(out, truth, Joint.RIGHT_KNEE) < 1e-9

    # Exchanged where the feet cross and kept so up to the next crossing: a leg does not turn back halfway.
    apart = [abs(f.position(Joint.LEFT_ANKLE).x - f.position(Joint.RIGHT_ANKLE).x) for f in truth]  # type: ignore[union-attr]
    crossings = [i for i in range(1, len(apart) - 1) if apart[i - 1] > apart[i] <= apart[i + 1]]
    for i in range(crossings[1] + 1, crossings[2] + 1):
        pose = truth.frames[i].pose
        assert pose is not None
        swapped[i] = mirrored(pose)
    # Right after the crossing, the detector puts both legs on one, as it does.
    doubled = swapped[crossings[1] + 2]
    assert doubled is not None
    for j in Joint.leg(Side.LEFT)[1:]:
        if j in doubled.joints:
            doubled = doubled.replacing(j.mirrored, doubled.joints[j])
    swapped[crossings[1] + 2] = doubled
    seq = with_poses(truth, swapped)
    out = LeftRightCorrector().apply(seq)
    assert max_error(with_poses(out, {crossings[1] + 2: None}), truth, Joint.LEFT_ANKLE) < 1e-9

    # A start: one foot waits in the block while the other comes past it and stops; then the waiting one
    # leaves. The other way round would look smoother, but a swapped label would not have stayed put.
    def leg(side: Side, i: int, start: float, first: int, last: int, end: float) -> dict[Joint, Keypoint]:
        x = start + (end - start) * min(max((i - first) / (last - first), 0.0), 1.0)
        heights = zip(Joint.leg(side)[:3], (240.0, 120.0, 0.0), strict=True)
        return {j: Keypoint(Vector2(x, y), 0.9) for j, y in heights}

    start = with_poses(
        SyntheticRunner().sequence(),
        {
            i: PoseCandidate(leg(Side.LEFT, i, 605, 6, 14, 480) | leg(Side.RIGHT, i, 500, 18, 26, 200))
            for i in range(60)
        },
    )
    start = dataclasses.replace(start, frames=start.frames[:60])
    assert LeftRightCorrector().apply(start) == start

    # The detector loses a planted foot for two frames as the other leg passes: once with the legs exchanged,
    # once with both on the passing leg.
    def passing(i: int) -> PoseCandidate:
        joints: dict[Joint, Keypoint] = {}
        for side, x in ((Side.LEFT, 500.0), (Side.RIGHT, 800.0 - 10 * i)):
            joints |= leg(side, 0, x, 0, 1, x)
            joints[Joint.big_toe(side)] = Keypoint(Vector2(x - 30, 0), 0.9)
        return PoseCandidate(joints)

    clean = with_poses(start, {i: passing(i) for i in range(60)})
    exchanged = mirrored(passing(20))
    one = passing(21).joints
    both = PoseCandidate({j: k if j.side is Side.RIGHT else one[j.mirrored] for j, k in one.items()})
    out = LeftRightCorrector().apply(with_poses(clean, {20: exchanged, 21: both}))
    lost = out.frames[21].pose
    assert lost is None or Joint.LEFT_BIG_TOE not in lost.joints
    assert with_poses(out, {21: None}) == with_poses(clean, {21: None})

    # Longer, the detector finds the other toe on the footprint: the foot is the same.
    kept: dict[int, PoseCandidate | None] = {i: mirrored(passing(i)) for i in range(10, 25)}
    assert LeftRightCorrector().apply(with_poses(clean, kept)) == clean
    # Also where the first of them shows nothing but the foot, and so no order of the legs.
    bare = PoseCandidate({Joint.RIGHT_BIG_TOE: passing(10).joints[Joint.LEFT_BIG_TOE]})
    foot = LeftRightCorrector().apply(with_poses(clean, kept | {10: bare})).frames[10].pose
    assert foot is not None
    assert foot.joints.keys() == {Joint.LEFT_BIG_TOE}
    opening = PoseCandidate({Joint.RIGHT_BIG_TOE: passing(0).joints[Joint.LEFT_BIG_TOE]})
    foot = LeftRightCorrector().apply(with_poses(clean, {0: opening})).frames[0].pose
    assert foot is not None
    assert foot.joints.keys() == {Joint.LEFT_BIG_TOE}

    # Both feet rest, and both are lost in one frame: an exchange that restores only one of them is none.
    def standing(left: float, right: float) -> PoseCandidate:
        return PoseCandidate(
            {
                j: Keypoint(Vector2(x, 0), 0.9)
                for side, x in ((Side.LEFT, left), (Side.RIGHT, right))
                for j in (Joint.ankle(side), Joint.big_toe(side))
            }
            | {Joint.hip(side): Keypoint(Vector2(600, 240), 0.9) for side in Side}
        )

    still = with_poses(start, {i: standing(500, 800) for i in range(60)})
    out = LeftRightCorrector().apply(with_poses(still, {20: standing(800, 650)}))
    lost = out.frames[20].pose
    assert lost is not None
    assert not {Joint.LEFT_BIG_TOE, Joint.RIGHT_BIG_TOE} & lost.joints.keys()

    # Feet together: that one toe and then the other is missed is no exchange.
    one_each: dict[int, PoseCandidate | None] = dict.fromkeys(range(60), standing(500, 505))
    for i, missed in ((20, Joint.RIGHT_BIG_TOE), (25, Joint.LEFT_BIG_TOE)):
        kept_toes = {j: k for j, k in standing(500, 505).joints.items() if j is not missed}
        one_each[i] = PoseCandidate(kept_toes)
    together = with_poses(still, one_each)
    assert LeftRightCorrector().apply(together) == together
