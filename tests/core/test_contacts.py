import dataclasses
import itertools
import math

import numpy as np
import pytest

from sprintsplit.core.camera import CameraSample
from sprintsplit.core.configuration import ContactSettings, PostProcessingSettings
from sprintsplit.core.contacts import (
    _contact,
    _Foot,
    _on_ground,
    _Print,
    alternating_legs,
    detect_contacts,
    leg_length,
)
from sprintsplit.core.events import Contact, EventKind, KeyframeEvent
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.homography import map_points
from sprintsplit.core.kinematics import RunningDirection
from sprintsplit.core.model import Joint, Keypoint, PoseCandidate, PoseFrame, PoseSequence, Side
from sprintsplit.core.processing import PosePostProcessor
from sprintsplit.core.signals import FloatArray
from sprintsplit.core.topspeed import top_speed_keyframes
from tests.core.synthetic import SyntheticSprinter, mirrored, placed, with_poses

RIGHT = RunningDirection.RIGHTWARD


def processed(runner: SyntheticSprinter, noise: float) -> PoseSequence:
    chain = PosePostProcessor.configured(PostProcessingSettings(), runner.frame_rate)
    return chain.process(runner.sequence(noise))


def turned_after(runner: SyntheticSprinter) -> tuple[PoseSequence, list[float], list[FloatArray]]:
    """The run filmed by a camera that turns after the hips, abreast of the middle of the way; how far the
    background moved in each frame, and the homography from the untouched picture to it."""
    focal, sequence = 2000.0, runner.sequence(0)
    middle = runner.speed * runner.duration / 2
    angles = [math.atan((runner.hip(f.time).x - middle) / focal) for f in sequence.frames]
    ahead = np.linalg.inv([[focal, 0, middle], [0, focal, 540], [0, 0, 1]])
    lens = np.array([[focal, 0, 960], [0, focal, 540], [0, 0, 1]])
    views, frames = [], []
    for angle, frame in zip(angles, sequence.frames, strict=True):
        c, s = math.cos(angle), math.sin(angle)
        view = lens @ [[c, 0, -s], [0, 1, 0], [s, 0, c]] @ ahead
        assert frame.pose is not None
        joints = {
            j: dataclasses.replace(
                k, position=Vector2(*map_points(view, np.array([[k.position.x, k.position.y]]))[0])
            )
            for j, k in frame.pose.joints.items()
        }
        views.append(view)
        frames.append(dataclasses.replace(frame, pose=PoseCandidate(joints)))
    return (
        dataclasses.replace(sequence, frames=tuple(frames), image_width=1920),
        [-focal * a for a in angles],
        views,
    )


def test_contacts_are_found_within_a_frame() -> None:
    # The synthetic foot lands at 1.5 times the hip speed without slowing down, so its toe comes within the
    # footprint tolerance about 8 ms before it stands (real feet land slower): 10 ms, plus the frame a contact
    # may start or end before the first frame on or off the ground.
    # Halpe feet, ankle fallback, tilted camera, a foot that stands upright on the toe before it leaves: the
    # toe-off then.
    variants = [{}, {"feet": False}, {"slope": 0.04}, {"upright": 0.02}]
    for (rate, noise), variant in itertools.product(((120.0, 0.0), (240.0, 2.0)), variants):
        runner = SyntheticSprinter(frame_rate=rate, **variant)  # type: ignore[arg-type]
        sequence = processed(runner, noise)
        contacts = detect_contacts(sequence, RIGHT).contacts()
        assert [c.side for c in contacts] == [Side.LEFT, Side.RIGHT] * 3
        for contact in contacts:
            assert contact.side is not None
            down, off = min(runner.contacts(contact.side), key=lambda t: abs(t[0] - contact.touchdown.time))
            assert contact.touchdown.time == pytest.approx(down, abs=0.01 + 1 / rate)
            off -= runner.upright
            assert contact.toe_off.time == pytest.approx(off, abs=0.01 + 1 / rate)
            assert contact.touchdown.confidence > 0.7

    runner = SyntheticSprinter()
    sequence = processed(runner, 0)
    landed = detect_contacts(sequence, RIGHT).contacts()
    poses = [f.pose for f in sequence if f.pose is not None]
    # The detector exchanged the legs for two steps, from just before a touchdown to just after a toe-off:
    # the feet must take turns, so they are exchanged back.
    wrong = range(landed[1].touchdown.frame_index - 3, landed[2].toe_off.frame_index + 3)
    exchanged = with_poses(sequence, {i: mirrored(poses[i]) for i in wrong})
    assert alternating_legs(sequence, RIGHT) == frozenset()  # legs labelled right stay
    assert alternating_legs(exchanged, RIGHT) == frozenset(wrong)
    # A trimmed analysis keeps the other frames of the video, empty: they must not change anything.
    last = sequence.frames[-1]
    empty = tuple(PoseFrame(last.index + i, last.time + i / 120, None) for i in range(1, 600))
    longer = dataclasses.replace(sequence, frames=(*sequence.frames, *empty))
    assert detect_contacts(longer, RIGHT) == detect_contacts(sequence, RIGHT)
    # A camera that turns after the athlete sees the straight lane bent: every step is on the ground however
    # much of the clip is analysed, with the ground followed or just the background.
    wide = SyntheticSprinter(duration=2.4)
    clip, ways, views = turned_after(wide)
    truth = sorted((round(120 * down), round(120 * off)) for s in Side for down, off in wide.contacts(s))
    for followed, (first, end) in itertools.product((True, False), ((0, 288), (0, 200), (90, 288))):
        camera = [
            CameraSample(i, ways[i], 0, 0, tuple(views[i].ravel().tolist()) if followed else None)
            for i in range(first, end, 3)
        ]
        part = dataclasses.replace(clip, frames=clip.frames[first:end])
        landings = detect_contacts(part, RIGHT, camera=camera).contacts()
        inside = [(down, off) for down, off in truth if first + 3 < down and off + 3 < end]
        at = np.array([(c.touchdown.frame_index, c.toe_off.frame_index) for c in landings])
        assert len(landings) == len(inside)
        assert np.abs(at - inside).max() <= 2

    # A contact blurred so much (foot too high and sliding) that it is missed at first: looked for between the
    # neighbouring contacts of the other foot, it is found with a lowered confidence.
    down, off = runner.contacts(Side.LEFT)[3]
    foot, blurred = Joint.leg(Side.LEFT)[2:], {}
    for i, frame in enumerate(sequence):
        if down - 0.01 <= frame.time <= off + 0.01:
            shift = Vector2(0.5 * runner.speed * (frame.time - down), 0.05 * leg_length(sequence))
            moved = placed(poses[i], shift).joints
            blurred[i] = PoseCandidate({j: moved[j] if j in foot else k for j, k in poses[i].joints.items()})
    blurry = detect_contacts(with_poses(sequence, blurred), RIGHT)
    assert [c.side for c in blurry.contacts()] == [Side.LEFT, Side.RIGHT] * 3
    found = blurry.contacts()[2]
    assert (found.touchdown.time, found.toe_off.time) == pytest.approx((down, off), abs=1 / runner.frame_rate)
    assert 0.2 < found.touchdown.confidence < blurry.contacts()[1].touchdown.confidence

    # A short clip with a single contact of one foot only.
    short = processed(SyntheticSprinter(duration=0.4), 0)
    single = detect_contacts(short, RIGHT)
    assert [c.side for c in single.contacts()] == [Side.LEFT]
    assert top_speed_keyframes(short, RIGHT, single).of(side=Side.RIGHT) == []

    # Filmed so close that a picture shows two footprints: a foot resting in the air is still above the rest.
    prints = []
    for k in range(5):
        kinds = ((EventKind.TOUCHDOWN, 10 + 25 * k), (EventKind.TOE_OFF, 22 + 25 * k))
        contact = Contact(*(KeyframeEvent(kind, Side.LEFT, i / 120, i) for kind, i in kinds))
        prints.append(_Print(contact, 500.0 + 700 * k, 160.0 if k == 4 else 100.0))
    panned = np.array([[-28.0 * (i - 10), 0.0] for i in range(140)])
    close = PoseSequence(tuple(PoseFrame(i, i / 120, None) for i in range(140)), 120.0, 1000, 1000)
    grounded = _on_ground(close, prints, panned, np.full(140, 200.0), 200.0, ContactSettings(), ())
    assert grounded == [True] * 4 + [False]
    # The toe's keypoint leaves the footprint at frame 18, the foot stands upright at 27: while the body is at
    # the picture's edge the keypoint drifts and the roll-off decides, elsewhere the footprint does.
    flat, whole = np.zeros(40), np.full(40, True)
    rolling = np.r_[np.full(26, 70.0), 25.0, np.full(13, 5.0)]
    for neck, expected in ((10.0, 27), (900.0, 18)):
        pose = PoseCandidate({Joint.NECK: Keypoint(Vector2(neck, 500))})
        clip = PoseSequence(tuple(PoseFrame(i, i / 100, pose) for i in range(40)), 100, 1920, 1080)
        lifted = _Foot(flat, flat, flat, flat + 1, rolling, whole)
        rolled = _contact(clip, Side.LEFT, 0.05, 0.18, flat, lifted, ContactSettings())
        assert rolled is not None
        assert rolled.toe_off.frame_index == expected
    # One of just the shortest duration counts, wherever in the clip its times are rounded.
    standing = _Foot(flat, flat, flat, flat + 1, flat + 70, whole)
    for i in range(30):
        ends = i / 100, (i + 6) / 100
        assert _contact(clip, Side.LEFT, *ends, flat, standing, ContactSettings()) is not None

    assert detect_contacts(sequence, None).events == ()
    assert detect_contacts(PoseSequence((), 120, 1, 1), RIGHT).events == ()
