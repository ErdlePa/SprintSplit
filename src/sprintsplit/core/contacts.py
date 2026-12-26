"""Ground contacts: touchdown and toe-off of both feet from the processed poses of a side view.

A foot on the ground stands still while the athlete moves on. Its toe (the ankle without foot keypoints)
stays on one spot, the footprint, from the touchdown until the toe-off. So a contact is found where the foot
nearly rests (slower than `still_ratio` of the hips); its footprint is the median position there, and the
contact lasts as long as the toe stays within `footprint_tolerance` of it. The touchdown is the first frame
on the ground, the toe-off the first one off it: the foot landed and left at some time in the frame before,
which the metrics count as an uncertainty of one frame.
A footprint above the ground line, or far from below the body, is no contact. The camera's panning is taken
out first, so that it does not move the footprints. What one picture shows of the ground is straight, but a
panned lane bends: the line goes through the footprints whose places the picture shows at the contact.

The feet alternate: where two contacts of one foot follow each other, the other foot's contact in between
was missed, and is looked for there as the stretch where that foot moves slowest, with ever more tolerant
thresholds.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.camera import CameraSample
from sprintsplit.core.configuration import ContactSettings
from sprintsplit.core.edges import body_at_edge
from sprintsplit.core.events import Contact, EventKind, EventSet, KeyframeEvent
from sprintsplit.core.homography import map_points
from sprintsplit.core.kinematics import RunningDirection, body_centre
from sprintsplit.core.model import Joint, PoseSequence, Side
from sprintsplit.core.perspective import background_offsets, ground_moves
from sprintsplit.core.signals import FloatArray, Signal


@dataclass(frozen=True, slots=True)
class GroundLine:
    """`y = intercept + slope * x`; a slope accounts for a tilted camera."""

    slope: float
    intercept: float

    def height(self, x: FloatArray, y: FloatArray) -> FloatArray:
        return np.asarray(y - (self.intercept + self.slope * x), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class _Foot:
    x: FloatArray
    """Toe (ankle without foot keypoints)."""
    y: FloatArray
    low: FloatArray
    """Lowest of heel and toe (ankle without them)."""
    confidence: FloatArray
    length: FloatArray
    """How far the heel lies from the toe across the picture (zero without them)."""
    raised: NDArray[np.bool_]
    """Whether the heel is above the toe."""


def _has_toes(sequence: PoseSequence) -> bool:
    """Whether both feet show their toes in most frames. One choice for both: toes and ankles lie at
    different heights and cannot share a ground line.

    shortcut: one choice per clip; a foot that loses its toe in some frames has no position there.
    """
    # Of the frames with the athlete: an empty rest of the clip says nothing about the pose model.
    seen = np.array([f.pose is not None for f in sequence.frames])
    return bool(seen.any()) and all(
        np.isfinite(sequence.track_array(Joint.big_toe(side))[seen, 1]).mean() >= 0.5 for side in Side
    )


def _foot(sequence: PoseSequence, side: Side, shift: FloatArray | None = None) -> _Foot:
    """`shift`: the background's movement per frame, taken out of the positions."""
    joint = Joint.big_toe(side) if _has_toes(sequence) else Joint.ankle(side)
    toe = sequence.track_array(joint)
    heel = sequence.track_array(Joint.heel(side)) if joint == Joint.big_toe(side) else toe
    if shift is not None:
        toe, heel = toe - shift, heel - shift
    confidence = []
    for frame in sequence.frames:
        k = None if frame.pose is None else frame.pose[joint]
        confidence.append(0.0 if k is None else k.confidence * (0.5 if k.is_interpolated else 1.0))
    return _Foot(
        toe[:, 0],
        toe[:, 1],
        np.fmin(toe[:, 1], heel[:, 1]),
        np.array(confidence),
        np.abs(heel[:, 0] - toe[:, 0]),
        heel[:, 1] > toe[:, 1],
    )


def _median(values: list[float]) -> float:
    finite = [v for v in values if np.isfinite(v)]
    return float(np.median(finite)) if finite else float("nan")


def _hip_x(sequence: PoseSequence) -> Signal:
    centres = [None if f.pose is None else f.pose.hip_center for f in sequence.frames]
    return Signal(sequence.times, np.array([np.nan if c is None else c.x for c in centres]))


def leg_length(sequence: PoseSequence) -> float:
    """Median length of thigh plus shank in pixels; NaN without a complete leg."""
    return _median(list(_legs(sequence)))


def _legs(sequence: PoseSequence) -> FloatArray:
    """Length of thigh plus shank in each frame, of both legs on average; NaN without a complete leg."""
    result = []
    for frame in sequence.frames:
        pose = frame.pose
        lengths = [] if pose is None else [n for s in Side if (n := pose.leg_length(s)) is not None]
        result.append(float(np.mean(lengths)) if lengths else np.nan)
    return np.array(result, dtype=np.float64)


_AROUND = 0.5
"""Seconds before and after a frame over which the athlete's size and speed in the picture are taken: they
change as the athlete comes nearer or goes away, a stride does not change them."""


def _around(times: FloatArray, values: FloatArray) -> FloatArray:
    """The median of `values` within `_AROUND` of each time; the overall one where there are none."""
    overall = _median(list(values))
    result = np.full(len(times), overall)
    for i, t in enumerate(times):
        near = values[np.abs(times - t) <= _AROUND]
        near = near[np.isfinite(near)]
        if len(near):
            result[i] = float(np.median(near))
    return result


def ground_line(
    points_x: FloatArray, points_y: FloatArray, leg_length: float, settings: ContactSettings
) -> GroundLine:
    """Robust line through the points of standing feet (`siegelslopes` tolerates half of them being wrong).

    Level if the points span less than a leg length, too little to tell a slope, or the slope is implausibly
    steep.
    """
    if np.ptp(points_x) >= leg_length:
        from scipy.stats import siegelslopes  # here: slow to load, see `app.main`

        fit = siegelslopes(points_y, points_x)
        if abs(fit.slope) <= settings.maximum_ground_slope:
            return GroundLine(float(fit.slope), float(fit.intercept))
    return GroundLine(0.0, float(np.median(points_y)))


def _shifts(sequence: PoseSequence, camera: Sequence[CameraSample]) -> FloatArray:
    """The background's movement in each frame, in image pixels."""
    if not sequence.frames:
        return np.zeros((0, 2))
    offset = background_offsets(camera, sequence.frames[0].index)
    return np.array([[(v := offset(f.index)).x, v.y] for f in sequence.frames], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class _Print:
    """A contact found from a stretch the foot rests in."""

    contact: Contact
    x: float
    low: float
    """Lowest point of the foot there, for the ground line."""
    unfinished: bool = False
    """The data ends while the foot is still down: its touchdown is seen, its toe-off is not."""


def detect_contacts(
    sequence: PoseSequence,
    direction: RunningDirection | None,
    settings: ContactSettings | None = None,
    camera: Sequence[CameraSample] = (),
) -> EventSet:
    """Touchdown and toe-off events of all complete contacts, numbered by `step_index` in the order of their
    touchdowns. `camera` is the background's movement. Empty without a running direction, a visible leg or a
    resting foot."""
    s = settings or ContactSettings()
    seen = _seen(sequence, direction, s, camera)
    if seen is None:
        return EventSet()
    found, speeds, feet, unfinished = seen

    def missed(side: Side, after: float, before: float) -> Contact | None:
        """The other foot's contact between a toe-off at `after` and a touchdown at `before`, a flight away
        from both: around the longest stretch it moves slower than a level (the lowest level that gives
        one), as long as it is slower than the hips, as a foot on the ground is and a swinging one is not."""
        signal = Signal(sequence.times, speeds[side])
        first, last = after + s.minimum_flight_time, before - s.minimum_flight_time
        slower = _runs(signal, 1.0, first, last)
        for level in _TOLERANCES:
            runs = _runs(signal, level, first, last)
            if not runs:
                continue
            core = max(runs, key=lambda r: r[1] - r[0])
            start, end = next((r for r in slower if r[0] <= core[0] and core[1] <= r[1]), core)
            if (
                end - start > s.maximum_duration
            ):  # as long as a contact lasts at most, around the slowest part
                middle, half = (core[0] + core[1]) / 2, s.maximum_duration / 2
                start, end = max(start, middle - half), min(end, middle + half)
            contact = _contact(sequence, side, start, end, speeds[side], feet[side], s)
            if contact is not None:
                return _scaled(contact, s.same_side_confidence_factor)
        return None

    events = _plausible(found, s, missed)
    # The toe-off of a contact the data ends in is where the data ends, not where the foot leaves.
    lone = {e.step_index for e in events.of(EventKind.TOUCHDOWN) if e.time in unfinished}
    return EventSet(
        tuple(e for e in events.events if not (e.kind is EventKind.TOE_OFF and e.step_index in lone))
    )


def _seen(
    sequence: PoseSequence,
    direction: RunningDirection | None,
    s: ContactSettings,
    camera: Sequence[CameraSample],
) -> tuple[list[Contact], dict[Side, FloatArray], dict[Side, _Foot], frozenset[float]] | None:
    """The contacts the feet show by resting, on the ground and below the body, with the feet's speeds
    (shares of the hips') and positions; `None` where nothing can be told."""
    if direction is None or len(sequence) < 3:
        return None
    leg = leg_length(sequence)
    shift = _shifts(sequence, camera)
    hips = Signal(sequence.times, _hip_x(sequence).values - shift[:, 0])
    hip_speed = _median(list(np.abs(hips.derivative().values)))
    if not (leg > 0 and hip_speed > 0):
        return None
    # As the athlete looks in each moment: one running towards the camera grows and seems to speed up.
    legs = _around(sequence.times, _legs(sequence))
    hip_speeds = _around(sequence.times, np.abs(hips.derivative().values))
    feet = {side: _foot(sequence, side, shift) for side in Side}
    speeds = {side: _speed(sequence, foot) / hip_speeds for side, foot in feet.items()}
    prints = [p for side in Side for p in _prints(sequence, side, feet[side], speeds[side], legs, s)]
    if not prints:
        return None
    grounded = _on_ground(sequence, prints, shift, legs, leg, s, camera)
    kept = [
        p
        for p, down in zip(prints, grounded, strict=True)
        if down
        and p.contact.side is not None
        and _near_body(sequence, feet[p.contact.side], p.contact, legs, s, shift)
    ]
    unfinished = frozenset(p.contact.touchdown.time for p in kept if p.unfinished)
    return [p.contact for p in kept], speeds, feet, unfinished


_FEWEST_PRINTS = 4
"""Prints the ground line goes through at least, if there are as many: a line through two of them passes
through the one in question too, however high it hangs."""


def _on_ground(
    sequence: PoseSequence,
    prints: Sequence[_Print],
    shift: FloatArray,
    legs: FloatArray,
    leg: float,
    s: ContactSettings,
    camera: Sequence[CameraSample],
) -> list[bool]:
    """Whether each print lies on the ground line, seen in the picture of its touchdown: through the prints
    whose places that picture shows (the nearest ones, if it shows few), carried there with the ground where
    the camera's samples follow it, else with the background's `shift`."""
    landed = [int(np.searchsorted(sequence.times, p.contact.touchdown.time - 1e-9)) for p in prints]
    places = np.array([[p.x, p.low] for p in prints])
    moves = ground_moves(camera, sequence.frames[0].index, sequence.image_width)
    at = [] if moves is None else [moves(sequence.frames[i].index) for i in landed]
    result = []
    for k, i in enumerate(landed):
        points = places + shift[i]
        shown = (points[:, 0] >= 0) & (points[:, 0] <= sequence.image_width)
        if np.count_nonzero(shown) < _FEWEST_PRINTS:
            shown[np.argsort(np.abs(points[:, 0] - points[k, 0]))[:_FEWEST_PRINTS]] = True
        shown[k] = True
        for j in np.flatnonzero(shown) if at else ():
            carry = at[k] @ np.linalg.inv(at[j])
            points[j] = map_points(carry, (places[j] + shift[landed[j]])[None])[0]
        ground = ground_line(points[shown, 0], points[shown, 1], leg, s)
        result.append(bool(ground.height(points[k, 0], points[k, 1]) <= s.height_ratio * legs[i]))
    return result


_SAME_FOOTPRINT = 0.3
"""Leg lengths within which two contacts of a foot are one footprint."""

_ANOTHER_STEP = 1.5
"""Two contacts this many usual steps apart or more have one in between that was not seen."""


def _way(steps: FloatArray) -> FloatArray:
    return np.asarray(np.linalg.norm(steps, axis=1), dtype=np.float64)


def _label_jumps(sequence: PoseSequence) -> FloatArray:
    """Per frame, how much farther (pixels) the legs' joints move from the frame before if their labels are
    exchanged from it on than if they are kept: negative where the detector exchanged them."""
    result = np.zeros(len(sequence))
    for joint in (Joint.knee, Joint.ankle, Joint.big_toe):
        left, right = (sequence.track_array(joint(side)) for side in Side)
        kept = _way(left[1:] - left[:-1]) + _way(right[1:] - right[:-1])
        exchanged = _way(left[1:] - right[:-1]) + _way(right[1:] - left[:-1])
        result[1:] += np.nan_to_num(exchanged - kept)
    return result


def alternating_legs(
    sequence: PoseSequence,
    direction: RunningDirection | None,
    camera: Sequence[CameraSample] = (),
    settings: ContactSettings | None = None,
) -> frozenset[int]:
    """The video frames of `sequence` in which the legs' labels are exchanged: there the feet would not
    take turns on the ground.

    A detector may keep the legs' labels exchanged for a few steps, which the
    order of the legs (`LeftRightCorrector`) does not show. But the feet alternate: two contacts of one
    foot a usual step apart are one of each (a contact missed would leave about two steps between them).
    Of the two ways to make the contacts of a stretch alternate, the one exchanging fewer frames wins; a
    contact exchanged takes the frames from the flight before it to that after it."""
    # A foot cannot land again that soon, but with the labels exchanged the other one does.
    s = dataclasses.replace(settings or ContactSettings(), minimum_swing_time=0.0)
    seen = _seen(sequence, direction, s, camera)
    if seen is None:
        return frozenset()
    times = sequence.times
    feet = seen[2]
    legs = _around(times, _legs(sequence))

    def one_footprint(a: Contact, b: Contact) -> bool:
        """The same foot, as `a` is labelled alike, rests in `b` where it did in `a`: a contact that fell into
        two, a foot that settles or rolls on. Another foot, labelled alike, would stand a step away."""
        if a.side is not b.side or a.side is None:
            return False
        i, j = (int(np.searchsorted(times, c.touchdown.time - 1e-9)) for c in (a, b))
        foot = feet[a.side]
        return bool(np.hypot(foot.x[j] - foot.x[i], foot.y[j] - foot.y[i]) <= _SAME_FOOTPRINT * legs[i])

    contacts: list[Contact] = []
    for contact in sorted(seen[0], key=lambda c: c.touchdown.time):
        if contacts and one_footprint(contacts[-1], contact):
            contacts[-1] = Contact(
                contacts[-1].touchdown, max(contacts[-1].toe_off, contact.toe_off, key=lambda e: e.time)
            )
            continue
        _add(contacts, contact, s)
    if len(contacts) < 3:
        return frozenset()
    starts = [c.touchdown.time for c in contacts]
    step = float(np.median(np.diff(starts)))
    # Exchanged in the flights between the contacts, which leaves the contacts whole, and there where it makes
    # the legs jump least: where the detector had exchanged them.
    jumps = _label_jumps(sequence)
    bounds = [0]
    for a, b in itertools.pairwise(contacts):
        first, last = (int(np.searchsorted(times, t - 1e-9)) for t in (a.toe_off.time, b.touchdown.time))
        bounds.append(first + int(np.argmin(jumps[first : last + 1])))
    bounds.append(len(times))
    blocks = [range(bounds[k], bounds[k + 1]) for k in range(len(contacts))]
    stretches: list[list[int]] = [[0]]
    for k in range(1, len(contacts)):
        if starts[k] - starts[k - 1] >= _ANOTHER_STEP * step:
            stretches.append([])
        stretches[-1].append(k)
    exchanged: set[int] = set()
    for stretch in stretches:
        ways = [
            [
                k
                for n, k in enumerate(stretch)
                if contacts[k].side is not (first if n % 2 == 0 else first.opposite)
            ]
            for first in Side
        ]
        fewest = min(ways, key=lambda wrong: sum(len(blocks[k]) for k in wrong))
        exchanged.update(i for k in fewest for i in blocks[k])
    return frozenset(sequence.frames[i].index for i in exchanged)


_TOLERANCES = (0.4, 0.6, 0.8)
"""Foot speeds, as shares of the hip speed, tried one after the other for a contact that was missed."""


def _speed(sequence: PoseSequence, foot: _Foot) -> FloatArray:
    """How fast the toe moves, in pixels per second."""
    vx = Signal(sequence.times, foot.x).derivative().values
    vy = Signal(sequence.times, foot.y).derivative().values
    return np.asarray(np.hypot(vx, vy), dtype=np.float64)


def _prints(
    sequence: PoseSequence, side: Side, foot: _Foot, speed: FloatArray, leg: FloatArray, s: ContactSettings
) -> list[_Print]:
    """A contact for each stretch the foot rests in: as long as the toe stays near the footprint, its median
    position there; of two without a swing between, the lower. Contacts that run into the start or end of the
    clip or a gap are left out: where they begin or end is not seen."""
    times, n = sequence.times, len(sequence.times)
    resting = speed < s.still_ratio  # NaN is not below
    result: list[_Print] = []
    i = 0
    while i < n:
        if not resting[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and resting[j + 1]:
            j += 1
        x, y = float(np.median(foot.x[i : j + 1])), float(np.median(foot.y[i : j + 1]))
        away = np.hypot(foot.x - x, foot.y - y) / (s.footprint_tolerance * leg)
        first, last = i, j
        while first > 0 and away[first - 1] < s.touchdown_tolerance_share:
            first -= 1
        while last + 1 < n and away[last + 1] < s.toe_off_tolerance_share:
            last += 1
        i = last + 1
        if first == 0 or not np.isfinite(away[first - 1]):
            continue
        # Where the data ends under the foot, only its touchdown is seen; across a gap nothing is.
        unfinished = last == n - 1 or not np.isfinite(away[last + 1])
        if unfinished and (last < n - 1 and np.isfinite(foot.x[last + 1 :]).any()):
            continue
        start, end = float(times[first]), float(times[last if unfinished else last + 1])
        contact = _contact(sequence, side, start, end, speed, foot, s)
        if contact is None:
            continue
        found = _Print(contact, x, float(np.nanmin(foot.low[first : last + 1])), unfinished)
        # A foot lands once per stride: of two rests without a swing between, the lower one is on the ground
        # (the other is a foot hanging still in the air before it comes down, or after it left).
        if result and start - result[-1].contact.toe_off.time < s.minimum_swing_time:
            before = result[-1]
            span = found.contact.toe_off.time - before.contact.touchdown.time
            if (
                abs(found.low - before.low) <= s.footprint_tolerance * leg[first]
                and span <= s.maximum_duration
            ):
                # The foot settles on its footprint (rolls on): one contact from the first rest on.
                result[-1] = _Print(
                    Contact(before.contact.touchdown, found.contact.toe_off),
                    found.x,
                    min(found.low, before.low),
                    found.unfinished,
                )
            elif found.low < before.low:
                result[-1] = found
            continue
        result.append(found)
    return result


def _between(times: FloatArray, values: FloatArray, i: int, j: int, level: float = 1.0) -> float:
    """When `values` crosses `level` between the samples `i` and `j`, interpolated linearly."""
    a, b = values[i] - level, values[j] - level
    if not (np.isfinite(a) and np.isfinite(b)) or a == b:
        return float(times[j])
    return float(times[i] + a / (a - b) * (times[j] - times[i]))


def _runs(signal: Signal, level: float, after: float, before: float) -> list[tuple[float, float]]:
    """When the signal is below `level` between the times `after` and `before`, ends found between the
    frames; a run reaching a limit ends there."""
    inside = np.flatnonzero((signal.times > after) & (signal.times < before)).tolist()
    result: list[tuple[float, float]] = []
    start: float | None = None
    for i in inside:
        below = bool(signal.values[i] < level)  # NaN is not below
        if below and start is None:
            start = after if i == inside[0] else _between(signal.times, signal.values, i - 1, i, level)
        elif not below and start is not None:
            result.append((start, _between(signal.times, signal.values, i - 1, i, level)))
            start = None
    if start is not None:
        result.append((start, before))
    return result


def _scaled(contact: Contact, factor: float) -> Contact:
    return Contact(
        *(
            dataclasses.replace(e, confidence=round(e.confidence * factor, 3))
            for e in (contact.touchdown, contact.toe_off)
        )
    )


def _contact(
    sequence: PoseSequence,
    side: Side,
    start: float,
    end: float,
    speed: FloatArray,
    foot: _Foot,
    s: ContactSettings,
) -> Contact | None:
    """The contact whose foot reaches the ground between the frames before and at `start` and leaves it
    between those before and at `end`: from the first frame on the ground to the first one off it, if that
    lasts as long as a contact does. Its confidence is that of the toe, times the share of frames in which the
    foot is slower than the hips (as a foot on the ground is)."""
    times = sequence.times
    down, off = (int(np.searchsorted(times, t - 1e-9)) for t in (start, end))
    # A contact of just the minimum counts, however its times are rounded.
    shortest = s.minimum_duration - 1e-6
    if off >= len(times) or not shortest <= times[off] - times[down] <= s.maximum_duration:
        return None
    speeds, confidences = speed[down:off], foot.confidence[down:off]
    agreement = float(np.mean(speeds < 1)) if len(speeds) else 0.0
    quality = float(np.mean(confidences)) if len(confidences) else 0.0
    confidence = round(agreement * quality, 3)
    upright = _upright(foot, down, off)
    if upright == off:
        if body_at_edge(sequence.frames[off].pose, sequence.image_width, sequence.image_height):
            off = _upright_later(times, foot, down, off, s)
    elif times[upright] - times[down] >= shortest:  # still as long as a contact lasts at least
        off = upright
    return Contact(
        event_at(sequence, EventKind.TOUCHDOWN, side, float(times[down]), confidence),
        event_at(sequence, EventKind.TOE_OFF, side, float(times[off]), confidence),
    )


_UPRIGHT = 0.25
"""Share of the flat foot's length across the picture left when it stands (nearly, 75°) upright."""


def _flat_length(foot: _Foot, down: int, off: int) -> float:
    """How long the foot looks while flat on the ground, in the first half of the contact; 0 if not seen."""
    flat = foot.length[down : (down + off) // 2 + 1]
    flat = flat[np.isfinite(flat)]
    return float(np.median(flat)) if len(flat) else 0.0


def _upright(foot: _Foot, down: int, off: int) -> int:
    """The frame the foot leaves the ground: the first of the contact in which it stands upright on the toes
    (it pushes no more), else `off`, the first one off its footprint. How long the foot looks while flat on
    the ground, in the first half of the contact, tells how upright it stands, whichever way it points."""
    length = _flat_length(foot, down, off)
    if length <= 0:
        return off
    for k in range((down + off) // 2 + 1, off):
        if foot.raised[k] and foot.length[k] <= _UPRIGHT * length:
            return k
    return off


_FLAT = 0.75
"""Share of the flat foot's length across the picture above which the foot has not begun to roll off."""


def _upright_later(times: FloatArray, foot: _Foot, down: int, off: int, s: ContactSettings) -> int:
    """The toe-off of a foot that is still flat at `off`: as the athlete runs out of the picture the toe's
    keypoint drifts off the footprint while the foot stands. The first frame it then stands upright in, else
    `off`."""
    length = _flat_length(foot, down, off)
    if not foot.length[off] >= _FLAT * length > 0:
        return off
    for k in range(off + 1, len(times)):
        if times[k] - times[down] > s.maximum_duration or not np.isfinite(foot.length[k]):
            break
        if foot.raised[k] and foot.length[k] <= _UPRIGHT * length:
            return k
    return off


def event_at(
    sequence: PoseSequence,
    kind: EventKind,
    side: Side | None,
    time: float,
    confidence: float,
    step_index: int | None = None,
) -> KeyframeEvent:
    """An automatic event at the video frame nearest to `time`, with that frame's time: an event is only
    known to a frame, and the metrics count it uncertain by one."""
    nearest = sequence.frame_index_nearest(time)
    assert nearest is not None  # only called for sequences with frames
    frame = sequence.frames[nearest]
    return KeyframeEvent(kind, side, frame.time, frame.index, round(confidence, 3), step_index=step_index)


def support_foot_x(sequence: PoseSequence, side: Side) -> FloatArray:
    """Horizontal position of the part of the foot that carries the athlete (toe, else ankle)."""
    return _foot(sequence, side).x


def _near_body(
    sequence: PoseSequence,
    foot: _Foot,
    contact: Contact,
    leg: FloatArray,
    s: ContactSettings,
    shift: FloatArray,
) -> bool:
    """A foot on the ground carries the body: at some time of the contact the centre of mass is nearly above
    it (a long first step of a start leaves it far behind by the toe-off). `shift` is the background's
    movement, taken out of the foot already."""
    times = sequence.times
    inside = np.flatnonzero((times >= contact.touchdown.time) & (times < contact.toe_off.time))
    apart = []
    for i in inside:
        pose = sequence.frames[i].pose
        centre = None if pose is None else body_centre(pose)
        if centre is not None and np.isfinite(foot.x[i]):
            apart.append(abs(foot.x[i] - (centre.x - shift[i, 0])) / leg[i])
    return not apart or min(apart) <= s.maximum_body_distance_ratio


def _add(contacts: list[Contact], contact: Contact, s: ContactSettings) -> None:
    """Adds the next contact in time; without a flight since the last one only the better of both stays."""
    if contacts and contact.touchdown.time - contacts[-1].toe_off.time < s.minimum_flight_time:
        if contact.touchdown.confidence > contacts[-1].touchdown.confidence:
            contacts[-1] = contact
    else:
        contacts.append(contact)


def _plausible(
    contacts: list[Contact], s: ContactSettings, missed: Callable[[Side, float, float], Contact | None]
) -> EventSet:
    """Drops contacts too close to a better one, looks for the other foot between two contacts of the same
    (`missed`, with a lowered confidence), lowers the confidence where the feet still do not alternate and
    numbers the rest."""
    close: list[Contact] = []
    for contact in sorted(contacts, key=lambda c: c.touchdown.time):
        _add(close, contact, s)
    kept: list[Contact] = []
    for contact in close:
        before = kept[-1] if kept else None
        if before is not None and before.side is contact.side and contact.side is not None:
            found = missed(contact.side.opposite, before.toe_off.time, contact.touchdown.time)
            if found is not None:
                kept.append(found)
        kept.append(contact)
    doubted = {
        i
        for pair in itertools.pairwise(enumerate(kept))
        if pair[0][1].side is pair[1][1].side
        for i, _ in pair
    }
    events = []
    for step, contact in enumerate(kept):
        factor = s.same_side_confidence_factor if step in doubted else 1.0
        for event in (contact.touchdown, contact.toe_off):
            events.append(
                dataclasses.replace(event, confidence=round(event.confidence * factor, 3), step_index=step)
            )
    return EventSet(tuple(events))
