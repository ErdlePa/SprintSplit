import dataclasses
import itertools
import math
from collections.abc import Callable

import numpy as np
import pytest

from sprintsplit.core.blockstart import SetPosition, movement_onset
from sprintsplit.core.calibration import Calibration, CalibrationSource
from sprintsplit.core.camera import CameraSample
from sprintsplit.core.compute import angle_geometry, compute_metrics, measured_view, summarize
from sprintsplit.core.configuration import MetricSettings, PostProcessingSettings
from sprintsplit.core.contacts import detect_contacts
from sprintsplit.core.distances import center_of_mass_speeds, top_speed
from sprintsplit.core.edges import touching_edge
from sprintsplit.core.events import EventKind, EventSet, KeyframeEvent, measured_stride
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.kinematics import CenterOfMassModel, JointAngles, RunningDirection, Sex, angle_between
from sprintsplit.core.kinogram import time_in_front
from sprintsplit.core.metrics import METRICS, Unit
from sprintsplit.core.model import Joint, Keypoint, PoseCandidate, PoseSequence, Side
from sprintsplit.core.modes import RunMode, classify, detect_events
from sprintsplit.core.processing import PosePostProcessor
from sprintsplit.core.signals import Signal, extrema
from sprintsplit.core.slowmotion import slow_motion_factor
from sprintsplit.core.startsteps import start_steps
from sprintsplit.core.topspeed import top_speed_keyframes
from sprintsplit.pipeline.pipeline import Pipeline
from sprintsplit.pipeline.source import DetectionsPoseSource
from sprintsplit.storage.repository import DETECTIONS, AnalysisRepository
from tests.core.synthetic import SyntheticRunner, SyntheticSprinter, SyntheticStarter, placed, with_poses
from tests.golden.snapshot import FIXTURES

RIGHT = RunningDirection.RIGHTWARD


def processed(runner: SyntheticSprinter, noise: float = 0.0) -> PoseSequence:
    chain = PosePostProcessor.configured(PostProcessingSettings(), runner.frame_rate)
    return chain.process(runner.sequence(noise))


def test_block_starts_and_slow_motion_are_recognised() -> None:
    starter = SyntheticStarter()
    truth = {
        EventKind.MOVEMENT_ONSET: [starter.onset],
        EventKind.REAR_BLOCK_EXIT: [starter.onset + starter.REAR_EXIT],
        EventKind.FRONT_BLOCK_EXIT: [starter.onset + starter.FRONT_EXIT],
        # The fourth contact runs into the end of the data: its touchdown is seen, its toe-off is not.
        EventKind.TOUCHDOWN: [starter.onset + down for down, _ in starter.STEPS[:4]],
        EventKind.TOE_OFF: [starter.onset + off for _, off in starter.STEPS[:3]],
    }
    for noise in (0.0, 2.0):
        sequence = processed(starter, noise)
        estimate = classify(sequence, RIGHT)
        assert (estimate.mode, estimate.confidence) == (RunMode.BLOCK_START, 0.9)
        events = detect_events(sequence, RIGHT, estimate.mode)
        assert events.of(EventKind.SET_POSITION)[0].time < starter.onset
        for kind, times in truth.items():
            # Noise delays the onset the most: the slow beginning of the movement drowns in it. A contact is
            # the first frame on and the first off the ground, up to a frame after the foot landed or left.
            frames = 3 if noise and kind is EventKind.MOVEMENT_ONSET else 1
            frames += kind in (EventKind.TOUCHDOWN, EventKind.TOE_OFF)
            assert [e.time for e in events.of(kind)] == pytest.approx(times, abs=frames / 120), kind
        assert events.of(EventKind.REAR_BLOCK_EXIT)[0].side is Side.RIGHT
        # Every push-off is compared with the one before, the first with the push out of the blocks.
        angles: dict[str, list[float]] = {
            m.metric: [] for m in compute_metrics(sequence, RIGHT, events, estimate.mode)
        }
        for m in compute_metrics(sequence, RIGHT, events, estimate.mode):
            angles[m.metric].append(m.value)
        block, *pushes = (
            angles["blockStart.frontBlockExit.takeoffAngle"] + angles["blockStart.toeOff.takeoffAngle"]
        )
        rises = [after - before for before, after in itertools.pairwise([block, *pushes])]
        assert angles["blockStart.step.takeoffChange"] == pytest.approx(rises)
        # Without the second touchdown only the first contact can still be compared.
        second = events.of(EventKind.TOUCHDOWN)[1]
        cut_events = EventSet(tuple(e for e in events.events if e != second))
        found = compute_metrics(sequence, RIGHT, cut_events, estimate.mode)
        assert [m.value for m in found if m.metric == "blockStart.step.takeoffChange"] == pytest.approx(
            rises[:1]
        )
        # For the report: the block beside the first three steps, a step being its flight and its contact.
        view = measured_view(sequence, RIGHT, None)
        values = compute_metrics(sequence, RIGHT, events, estimate.mode)
        table = start_steps(view, events, values, None)
        assert table is not None
        assert table.block.values["maxKnee"] > 0
        landed, left = table.steps[0], events.of(EventKind.FRONT_BLOCK_EXIT)[0]
        assert landed.touchdown == events.of(EventKind.TOUCHDOWN)[0]
        assert landed.touchdown is not None
        assert landed.values["flightTime"] == pytest.approx(landed.touchdown.time - left.time)
        assert "stepLength" not in landed.values  # no lengths without a calibration
        # A front exit after a contact leaves the numbering of the steps open: none are given.
        late = dataclasses.replace(left, time=landed.touchdown.time + 0.05)
        moved = EventSet(tuple(late if e == left else e for e in events.events))
        unsure = start_steps(view, moved, values, None)
        assert unsure is not None
        assert unsure.exit_after_contact
        assert not any(step.values for step in unsure.steps)
        # Corrected to one frame: a step that lasts no time has no frequency.
        assert landed.push_off is not None
        at_once = [
            dataclasses.replace(e, time=left.time, frame_index=left.frame_index)
            for e in (landed.touchdown, landed.push_off)
        ]
        instant = start_steps(view, EventSet((left, *at_once)), values, None)
        assert instant is not None
        assert instant.steps[0].values["contactTime"] == 0
        assert "stepFrequency" not in instant.steps[0].values

    # A twitch in the set position, well before the start, is not its beginning.
    still = processed(starter)
    shaken = range(round((starter.onset - 0.35) * 120), round((starter.onset - 0.32) * 120))
    twitch = {i: placed(p, Vector2(8, 0)) for i in shaken if (p := still.frames[i].pose) is not None}
    early = SetPosition(start=0.0, end=0.3, confidence=1.0)
    moved_at = [movement_onset(s, early) for s in (still, with_poses(still, twitch))]
    assert moved_at[0] is not None
    assert moved_at[1] == pytest.approx(moved_at[0], abs=2 / 120)

    # Flying runs, a start cut off before the movement and one cut off within it, and a still clip.
    detections = (FIXTURES / "unit" / "synthetic-sprint" / "detections.json").read_bytes()
    source = DetectionsPoseSource(AnalysisRepository.decode(DETECTIONS, detections))
    golden = Pipeline().analyze(source).athlete
    assert classify(golden.processed, golden.direction).mode is RunMode.TOP_SPEED
    assert classify(processed(SyntheticSprinter()), RIGHT).mode is RunMode.TOP_SPEED
    full = processed(starter)
    for first, last, confidence in ((0.0, 0.7, 0.5), (0.9, 2.0, 0.4)):
        cut = dataclasses.replace(full, frames=tuple(f for f in full if first <= f.time <= last))
        estimate = classify(cut, RIGHT)
        assert (estimate.mode, estimate.confidence) == (RunMode.BLOCK_START, confidence)
        # Trimmed: the same, with the frames before the range kept empty.
        empty = tuple(dataclasses.replace(f, pose=None) for f in full if f.time < first)
        trimmed = dataclasses.replace(cut, frames=(*empty, *cut.frames))
        assert classify(trimmed, RIGHT) == estimate
    assert classify(PoseSequence((), 120, 1, 1), None).confidence < 0.6
    assert detect_events(full, None, RunMode.BLOCK_START) == EventSet()

    # Saved in slow motion or not: only the steps tell a file of 30 frames a second.
    for recorded, saved in ((120, 30), (240, 30), (240, 60), (30, 30), (120, 120)):
        sequence = processed(SyntheticSprinter(frame_rate=recorded), 0)
        in_time = tuple(dataclasses.replace(f, time=f.time * recorded / saved) for f in sequence.frames)
        in_file = dataclasses.replace(sequence, frames=in_time, frame_rate=float(saved))
        assert slow_motion_factor(in_file) == recorded / saved
    # Slowed down only after the first second: the times of neither part fit the other.
    whole = processed(SyntheticSprinter(frame_rate=240, duration=2.4), 0).frames
    partly = tuple(dataclasses.replace(f, time=i / 60) for i, f in enumerate((*whole[:240:4], *whole[240:])))
    assert slow_motion_factor(dataclasses.replace(sequence, frames=partly, frame_rate=60.0)) == 1
    # Saved four times slower a run is analysed in real time all the same, but a factor of the user's stays.
    detections = (FIXTURES / "unit" / "synthetic-sprint" / "detections.json").read_bytes()
    raw = AnalysisRepository.decode(DETECTIONS, detections)
    slowed = DetectionsPoseSource(raw.sped_up(1 / 4))
    for given, factor in ((None, 4), (2, 2)):
        result = Pipeline().analyze(dataclasses.replace(slowed, slow_motion_factor=given))
        assert result.manifest.slow_motion_factor == factor


def event(kind: EventKind, side: Side | None, time: float) -> KeyframeEvent:
    return KeyframeEvent(kind, side, time, round(time * 100))


def moved(sequence: PoseSequence, by: Callable[[float], float]) -> PoseSequence:
    """The runner that much farther along (pixels) at each time."""
    poses = {i: placed(f.pose, Vector2(by(f.time), 0)) for i, f in enumerate(sequence) if f.pose is not None}
    return with_poses(sequence, poses)


TD, TO = EventKind.TOUCHDOWN, EventKind.TOE_OFF


def test_angles_are_measured_at_keyframes_and_times_between_them() -> None:
    # A right-angled knee, vertical thigh, horizontal shank pointing backwards, upright trunk.
    points = {Joint.ROOT: (0, 100), Joint.LEFT_HIP: (0, 100), Joint.LEFT_KNEE: (0, 50)}
    points |= {Joint.LEFT_ANKLE: (-50, 50), Joint.NECK: (0, 200), Joint.LEFT_SHOULDER: (0, 190)}
    pose = PoseCandidate({j: Keypoint(Vector2(*p)) for j, p in points.items()})
    known = JointAngles(pose, RIGHT)
    left = Side.LEFT
    assert [known.knee(left), known.hip(left), known.trunk_lean()] == pytest.approx([90, 180, 0])
    assert [known.thigh(left), known.shank(left)] == pytest.approx([-90, 0])
    assert known.ankle(left) is None  # no toe keypoint
    # The centre of mass needs both thighs, and lies higher in women.
    assert CenterOfMassModel().center_of_mass(pose) is None
    pose = pose.replacing(Joint.RIGHT_KNEE, pose[Joint.LEFT_KNEE])
    man, woman = (CenterOfMassModel(sex).center_of_mass(pose) for sex in (Sex.MALE, Sex.FEMALE))
    assert man is not None
    assert woman is not None
    assert 50 < man.y < woman.y < 200

    # The keyframes at top speed, within a frame.
    sprinter = SyntheticSprinter()
    sprint = processed(sprinter)
    keyframes = top_speed_keyframes(sprint, RIGHT, detect_contacts(sprint, RIGHT))
    assert [e.step_index for e in keyframes.of(EventKind.MID_STANCE)] == list(range(6))
    # Extremes are found between the frames.
    instants = 0.003 + np.arange(60) / 100
    [peak] = extrema(
        Signal(instants, np.sin(2 * np.pi * instants)), minimum_distance=0.1, minimum_prominence=0.1
    )
    assert peak.time == pytest.approx(0.25, abs=1e-3)
    # Second left contact: mid stance below the centre of mass, then the extremes of the swing.
    down, off = 0.66, 0.77
    mid, lift, extension = (
        next(e for e in keyframes.of(kind, left) if e.step_index == 2)
        for kind in (EventKind.MID_STANCE, EventKind.MAX_KNEE_LIFT, EventKind.MAX_HIP_EXTENSION)
    )
    centre = CenterOfMassModel().center_of_mass(sprinter.pose(mid.time))
    assert centre is not None
    assert sprinter.speed * (down + off) / 2 + 40 == pytest.approx(centre.x, abs=sprinter.speed / 120)

    def thigh(time: float) -> float:
        angle = JointAngles(sprinter.pose(time), RIGHT).thigh(left)
        assert angle is not None
        return angle

    swing = [off + i / 2000 for i in range(600)]
    assert lift.time == pytest.approx(max(swing, key=thigh), abs=1 / 120)
    assert extension.time == pytest.approx(min(swing, key=thigh), abs=2 / 120)
    assert lift.frame_index == round(lift.time * 120)

    sequence = SyntheticRunner(frame_rate=100).sequence()
    contacts = (event(TD, left, 0.10), event(TO, left, 0.22), event(TD, Side.RIGHT, 0.35))
    lift = event(EventKind.MAX_KNEE_LIFT, left, 0.40)
    events = EventSet((*contacts, lift, event(TO, Side.RIGHT, 0.45)))
    values = compute_metrics(sequence, RIGHT, events, RunMode.TOP_SPEED)
    by_id = {(v.metric, v.side): v for v in values}
    landing = sequence.frames[10].pose
    assert landing is not None
    angles = JointAngles(landing, RIGHT)
    for name, angle in (("knee", angles.knee(left)), ("trunkLean", angles.trunk_lean())):
        value = by_id[f"topSpeed.touchdown.{name}", left]
        assert (value.value, value.step_index) == (angle, 0)
        assert value.uncertainty > 0
    times = {
        "contactTime": 0.12,
        "flightTime": 0.13,
        "stepTime": 0.25,
        "stepFrequency": 4,
        "dutyFactor": 0.48,
    }
    assert {n: by_id[f"topSpeed.step.{n}", left].value for n in times} == pytest.approx(times)
    assert by_id["topSpeed.step.contactTime", left].uncertainty == pytest.approx(0.01)
    contact = next(s for s in summarize(values) if s.metric == "topSpeed.step.contactTime")
    assert contact.mean == pytest.approx(0.11)

    # Every angle of the catalogue can be measured on complete poses, and the arcs drawn in the video span
    # the same angle as the number beside them.
    runner = sprint
    drawn_on = runner.frames[50].pose
    assert drawn_on is not None
    everything = EventSet(tuple(event(d.event, left, 0.5) for d in METRICS.values() if d.event is not None))
    for mode, prefix in ((RunMode.TOP_SPEED, "topSpeed"), (RunMode.BLOCK_START, "blockStart")):
        measured = [m for m in compute_metrics(runner, RIGHT, everything, mode) if METRICS[m.metric].event]
        wanted = {i for i, d in METRICS.items() if i.startswith(prefix) and d.event is not None}
        # The synthetic sprinter's neck stands in for the shoulders.
        assert all(i.endswith(".hip") for i in wanted - {m.metric for m in measured})
        for m in measured:
            g = angle_geometry(drawn_on, RIGHT, m.metric.rsplit(".", 1)[1], m.side or left)
            assert g is not None
            span = angle_between((g.vertex, g.first), (g.vertex, g.second))
            assert span == pytest.approx(abs(m.value)), m.metric

    # No take-off angle while the body runs out of the picture: its centre of mass is a guess there.
    frame = runner.frames[60]
    assert frame.pose is not None
    assert frame.pose.hip_center is not None
    out = 5 - frame.pose.hip_center.x
    push = EventSet((KeyframeEvent(TO, left, frame.time, frame.index),))
    for clip, inside in ((runner, True), (moved(runner, lambda t: out), False)):
        ids = {v.metric for v in compute_metrics(clip, RIGHT, push, RunMode.TOP_SPEED)}
        assert "topSpeed.toeOff.knee" in ids
        assert ("topSpeed.toeOff.takeoffAngle" in ids) is inside

    # In the set position both knees count, the trunk once.
    start = EventSet((event(EventKind.SET_POSITION, None, 0.05), event(EventKind.MOVEMENT_ONSET, None, 0.10)))
    found = compute_metrics(sequence, RIGHT, start, RunMode.BLOCK_START)
    assert {v.side for v in found if v.metric == "blockStart.setPosition.knee"} == set(Side)
    assert [v.side for v in found if v.metric == "blockStart.setPosition.trunkLean"] == [None]


def test_lengths_and_speeds_are_measured_with_a_calibration() -> None:
    sequence = processed(SyntheticSprinter())  # 2000 px/s, a step every 0.23 s; at 500 px/m: 0.92 m and 4 m/s
    events = detect_events(sequence, RIGHT, RunMode.TOP_SPEED)
    scale = Calibration.scale(Vector2(0, 100), Vector2(1000, 100), 2, 0, 1920, 1080)
    # The same plane mapped by a calibration of the ground, set against the running direction.
    corners = (Vector2(1000, 0), Vector2(0, 0), Vector2(0, 100), Vector2(1000, 100))
    world = (Vector2(0, 0), Vector2(2, 0), Vector2(2, 0.2), Vector2(0, 0.2))
    rectangle = Calibration(CalibrationSource.LANES, corners, world, 0, 1920, 1080)

    def means(calibration: Calibration | None) -> dict[str, float]:
        values = compute_metrics(sequence, RIGHT, events, RunMode.TOP_SPEED, None, calibration, 1.8)
        return {s.metric.rpartition(".")[2]: s.mean for s in summarize(values) if ".step." in s.metric}

    metres = means(scale)
    assert metres["stepLength"] == pytest.approx(0.92, abs=0.03)
    assert metres["velocity"] == pytest.approx(4, abs=0.15)
    assert metres["velocity"] == metres["comVelocity"]  # the body's way, not the feet's
    assert metres["comTravel"] == pytest.approx(0.92, abs=0.05)
    assert metres["stepLengthRelative"] == pytest.approx(metres["stepLength"] / 1.8)
    assert 0 < metres["hipHeight"] < 1.5
    assert abs(metres["touchdownDistance"]) < metres["stepLength"]
    assert abs(metres["footSpeed"]) < metres["velocity"]  # relative to the body, not to the ground
    assert means(rectangle) == pytest.approx(metres, abs=1e-3)  # feet barely differ in height
    assert "stepLength" not in means(None)

    # The centre of mass passes the foot at the distance and speed measured, unless it leaves the picture.
    stance = next(c for c in events.contacts() if c.touchdown.frame_index > 5)
    landing = sequence.frames[stance.touchdown.frame_index]
    assert landing.pose is not None
    assert stance.side is not None
    front, centre = time_in_front(sequence, RIGHT, stance), CenterOfMassModel().center_of_mass(landing.pose)
    foot = landing.position(Joint.big_toe(stance.side))
    assert centre is not None
    assert foot is not None
    assert front == pytest.approx((foot - centre).x / 2000, abs=0.012)
    assert time_in_front(sequence, RIGHT, stance, {stance.toe_off.frame_index}) is None

    # The speed at every frame, none where the body is cut by the picture.
    def middle(speeds: list[float | None]) -> float:
        return sorted(v for v in speeds if v is not None)[len(speeds) // 2]

    speeds = center_of_mass_speeds(sequence, scale, MetricSettings())
    assert middle(speeds) == pytest.approx(4, abs=0.15)
    squeezed = [v for v, edge in zip(speeds, touching_edge(sequence), strict=True) if edge]
    assert squeezed
    assert all(v is None for v in squeezed)
    # Braking and pushing off within each step (by 1 m/s here) shows in it. The top speed is without that
    # swing, as a 1080 Sprint gives it.
    swinging = moved(sequence, lambda t: 500 / (2 * math.pi / 0.23) * math.sin(2 * math.pi * t / 0.23))
    swung = center_of_mass_speeds(swinging, scale, MetricSettings())
    assert max(v or 0 for v in swung) - max(v or 0 for v in speeds) > 0.4
    for runner in (sequence, swinging):
        top = top_speed(runner, scale, MetricSettings(), events)
        assert top is not None
        assert top.value == pytest.approx(4, abs=0.1)
        assert 0 < top.uncertainty < 0.5
    # In a pan it is the one between the cones, where the place does not drift, unless no stride fits there.
    drifting = moved(sequence, lambda t: 500 * max(0.0, t - 0.8))
    for between, fastest in (((0, 96), 4), ((0, 20), 5), ((0, len(sequence)), 5)):
        top = top_speed(drifting, dataclasses.replace(scale, between=between), MetricSettings(), events)
        assert top is not None
        assert top.value == pytest.approx(fastest, abs=0.4)
    # A camera panning along keeps the runner in place in the picture: speed and steps stay the same.
    held = moved(sequence, lambda t: 2000 - 2000 * t)
    panned = [CameraSample(f.index, -2000 * f.time, 0, 0) for f in sequence.frames[::12]]
    assert middle(center_of_mass_speeds(held, scale, MetricSettings())) < 0.5
    assert middle(center_of_mass_speeds(held, scale, MetricSettings(), panned)) == pytest.approx(4, abs=0.15)
    values = compute_metrics(held, RIGHT, events, RunMode.TOP_SPEED, None, scale, camera=panned)
    [length] = [s.mean for s in summarize(values) if s.metric == "topSpeed.step.stepLength"]
    assert length == pytest.approx(metres["stepLength"], abs=0.01)
    assert all(v.uncertainty > 0 for v in values if METRICS[v.metric].unit is Unit.METERS)
    # A contact missing in between does not lengthen the stride; two the user put on one frame tell none.
    one, other = Side.LEFT, Side.RIGHT
    for downs, stride in (
        (((one, 0.1), (other, 0.3), (other, 0.7)), pytest.approx(0.4)),
        (((one, 0.1), (other, 0.1)), None),
    ):
        ground = EventSet(tuple(event(k, side, t + d) for side, t in downs for k, d in ((TD, 0), (TO, 0.09))))
        assert measured_stride(ground) == stride

    # The blocks' spacing; on a ground rectangle only the part along the track counts.
    start = EventSet((KeyframeEvent(EventKind.SET_POSITION, None, 0.2, 24),))
    left, right = (sequence.frames[24].position(Joint.big_toe(s)) for s in Side)
    assert left is not None
    assert right is not None
    for calibration, pixels in ((scale, left.distance_to(right)), (rectangle, abs(left.x - right.x))):
        found = compute_metrics(sequence, RIGHT, start, RunMode.BLOCK_START, None, calibration)
        [spacing] = [v.value for v in found if v.metric == "blockStart.start.blockSpacing"]
        assert spacing == pytest.approx(pixels / 500)
