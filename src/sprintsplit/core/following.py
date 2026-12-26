"""Following the athlete through the tracks: over losses, past others, until they leave the picture."""

from __future__ import annotations

import dataclasses
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from sprintsplit.core.configuration import (
    TrackingSettings,
)
from sprintsplit.core.edges import EDGE
from sprintsplit.core.errors import NoPersonDetectedError
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.kinematics import RunningDirection
from sprintsplit.core.model import PoseCandidate, PoseSequence
from sprintsplit.core.perspective import background_offsets
from sprintsplit.core.tracking import (
    OTHER_SIZE,
    PoseTracker,
    RawDetections,
    Track,
    similar_height,
)

_MOTION_WINDOW = 0.2
"""Seconds of the athlete's way over which where they go next is judged."""
_LEAVING = 0.4
"""Body heights a sprinter's hips travel past the picture's edge until the sprinter has left it altogether."""
_RUNNING = 1.0
"""Body heights per second a sprinter heading out of the picture moves at least; whoever is slower stays."""
_DROP = 0.05
"""Body heights by which the hips of a sprinter leaving the picture may seem to rise or sink from one frame
to the next."""
_NEARER = 0.5
"""Somebody else this much nearer (share) to where the athlete should be is the athlete."""
_SAME_BOX = 0.5
"""Overlap (intersection over union) of two boxes that are one person."""
_OTHER_PACE = 1.5
"""How much faster or slower (body heights per second) somebody else's track may move around the moment than
the athlete lately for the athlete to be taken up in it: nobody standing starts at full speed."""


_KEPT = 0.9
"""Share of the athlete's frames that following them again from their first one must keep. A few less are none
lost: they lie at the picture's edge, where the poses are doubtful."""


def _centre(pose: PoseCandidate) -> Vector2 | None:
    box = pose.bounding_box
    return None if box is None else box.center


def _expected(way: Sequence[tuple[float, Vector2, float]], time: float) -> tuple[Vector2, float]:
    """Where the athlete should be at `time` and how tall they look, going on as on their `way` (times, box
    centres and heights) lately: a sprinter does not stop dead, nor does somebody standing start at full
    speed, and a size changes from one frame to the next only where the detector sees part of them."""
    last_time, last, _ = way[-1]
    recent = [step for step in way if abs(last_time - step[0]) <= _MOTION_WINDOW]
    height = statistics.median(h for _, _, h in recent)
    if len(recent) < 3 or recent[0][0] == last_time:
        return last, height
    velocity = (last - recent[0][1]) * (1 / (last_time - recent[0][0]))
    return last + velocity * (time - last_time), height


def _tall(pose: PoseCandidate) -> float | None:
    box = pose.bounding_box
    return None if box is None else box.height


def _fits(
    pose: PoseCandidate,
    last: PoseCandidate,
    expected: Vector2 | None,
    typical: float | None,
    reach: float,
    factor: float,
) -> bool:
    """Whether `pose` may be the athlete last seen as `last`: of a size like theirs then and lately
    (`typical`), and within `reach` (body heights) of where they should be by now (`expected`)."""
    height = _tall(pose)
    if height is None or not _similar_size(last, pose, factor):
        return False
    if expected is None or typical is None:
        return True
    similar = max(height, typical) <= factor * max(min(height, typical), 1.0)
    return similar and _off_course(pose, expected) <= reach * typical


def _alike(
    track: Track,
    frame: int,
    times: Sequence[float],
    way: Sequence[tuple[float, Vector2, float]],
    typical: float | None,
) -> bool:
    """Whether `track` around `frame` looks about as tall as the athlete lately (`typical`) and moves about
    as they did on their `way`."""
    if typical is None:
        return True
    near = [
        (times[k], centre, height)
        for k, pose in enumerate(track.poses)
        if pose is not None
        and abs(times[k] - times[frame]) <= _MOTION_WINDOW
        and (centre := _centre(pose)) is not None
        and (height := _tall(pose)) is not None
    ]
    if not near:
        return True
    height = statistics.median(h for _, _, h in near)
    if max(height, typical) > OTHER_SIZE * max(min(height, typical), 1.0):
        return False
    theirs, ours = _velocity(near), _velocity(way)
    return theirs is None or ours is None or (theirs - ours).length <= _OTHER_PACE * typical


def _velocity(way: Sequence[tuple[float, Vector2, float]]) -> Vector2 | None:
    """Pixels per second over the last `_MOTION_WINDOW` of `way`, if it is that long, about."""
    last_time, last, _ = way[-1]
    recent = [step for step in way if abs(last_time - step[0]) <= _MOTION_WINDOW]
    if len(recent) < 3 or abs(last_time - recent[0][0]) < _MOTION_WINDOW / 2:
        return None
    return (last - recent[0][1]) * (1 / (last_time - recent[0][0]))


def _off_course(pose: PoseCandidate, expected: Vector2) -> float:
    centre = _centre(pose)
    return math.inf if centre is None else centre.distance_to(expected)


def _gap(a: PoseCandidate, b: PoseCandidate) -> tuple[float, float]:
    """Distance of the box centres and the larger box height; infinite without boxes."""
    one, other = a.bounding_box, b.bounding_box
    if one is None or other is None:
        return float("inf"), 0.0
    return one.center.distance_to(other.center), max(one.height, other.height)


def _within(last: PoseCandidate, pose: PoseCandidate, reach: float) -> bool:
    """`reach` in box heights."""
    distance, height = _gap(last, pose)
    return distance <= reach * height


def _similar_size(last: PoseCandidate, pose: PoseCandidate, factor: float) -> bool:
    one, other = last.bounding_box, pose.bounding_box
    if one is None or other is None:
        return False
    return similar_height(one, other, factor)


def _same_person(
    last: PoseCandidate, others: Sequence[PoseCandidate], pose: PoseCandidate, expected: Vector2 | None
) -> bool:
    """Whether of everybody seen with the athlete the last time, the athlete is closest to `pose`, having gone
    on to where they are `expected` by now: somebody closer to where another person was is that person. A box
    mostly on the athlete's then is the athlete seen twice (or part of them), not somebody else; nor is `pose`
    somebody of another size (a bystander far behind, or a trolley taken for one)."""
    box = last.bounding_box
    apart = [
        other
        for other in others
        if other is last
        or box is None
        or other.bounding_box is None
        or (
            box.intersection_over_union(other.bounding_box) < _SAME_BOX
            and _similar_size(other, pose, OTHER_SIZE)
        )
    ]

    def far(other: PoseCandidate) -> float:
        return _off_course(pose, expected) if other is last and expected is not None else _gap(other, pose)[0]

    return min(apart, key=far) is last


def _twice(athlete: PoseCandidate | None, other: PoseCandidate) -> bool:
    """Whether `other` is mostly on the athlete: them seen twice, or part of them, not somebody else."""
    one, box = None if athlete is None else athlete.bounding_box, other.bounding_box
    return one is not None and box is not None and one.intersection_over_union(box) >= _SAME_BOX


def _stood_there(
    pose: PoseCandidate,
    athlete: Sequence[PoseCandidate | None],
    detections: RawDetections,
    last_frame: int,
    step: int,
    settings: TrackingSettings,
) -> bool:
    """Whether somebody else about as tall was seen where `pose` is, shortly before the athlete was lost: a
    bystander the detector missed just in the last frame. `step` leads from `last_frame` back along the way
    walked."""
    i = last_frame
    while 0 <= i < len(athlete) and (
        abs(detections.times[i] - detections.times[last_frame]) <= settings.maximum_search_duration
    ):
        if any(
            other is not athlete[i]
            and _within(pose, other, 0.25)
            and _similar_size(other, pose, OTHER_SIZE)
            and not _twice(athlete[i], other)
            for other in detections.detections[i]
        ):
            return True
        i += step
    return False


def _distinct(detections: RawDetections, tracker: PoseTracker) -> tuple[RawDetections, list[Track]]:
    """The distinct persons only, among whom the athlete is followed, and the tracks made of them."""
    distinct = tuple(tuple(tracker.distinct(people)) for people in detections.detections)
    detections = dataclasses.replace(detections, detections=distinct)
    return detections, detections.tracks(tracker)


def _followed(
    anchors: list[Track],
    tracks: list[Track],
    detections: RawDetections,
    settings: TrackingSettings,
    start: int | None = None,
    background: Callable[[int], Vector2] | None = None,
) -> list[Track]:
    """Each anchor as `_follow` sees it, under its own id. With the `background` it begins where the track is
    fastest: the athlete is chosen for that, however long the track holds somebody they pass."""
    owner = {id(p): track for track in tracks for p in track.poses if p is not None}
    result = []
    for anchor in anchors:
        first = start if background is None else anchor.fastest_frame(background)
        result.append(Track(anchor.id, _follow(anchor, owner, detections, settings, first)))
    return result


def _follow(
    anchor: Track,
    owner: Mapping[int, Track],
    detections: RawDetections,
    settings: TrackingSettings,
    start: int | None,
) -> tuple[PoseCandidate | None, ...]:
    """The athlete's pose per frame, from frame `start` of `anchor` (else its first one of the size it
    mostly shows) walking both ways.

    A pose is accepted only near the last accepted one, so a track that jumps to somebody else is left. Where
    the athlete is lost that way or altogether, the area of the last skeleton is searched in the following
    frames, as if the user picked the person there: the track found is followed from then on. Once the
    athlete's hips reach the edge they head for at a run, they are out of the picture `_LEAVING` body heights
    on, and their hips do not jump up or down meanwhile; nobody is followed after that: the detector likes to
    hand their track to somebody standing there or coming out from behind them.
    """
    result: list[PoseCandidate | None] = [None] * len(anchor.poses)
    if start is None or anchor.pose(start) is None:
        start = anchor.first_usual_frame
    if start is None:
        return tuple(result)
    result[start] = anchor.poses[start]

    for frames in (range(start + 1, len(result)), range(start - 1, -1, -1)):
        current, last, last_frame = anchor, anchor.poses[start], start
        # When the athlete's hips reached the edge they head for, and the seconds they take to leave.
        leaving: tuple[float, float] | None = None
        assert last is not None
        # How they came there, as their track shows it.
        way = [
            (detections.times[k], c, h)
            for k in (range(start + 1) if frames.step > 0 else range(len(result) - 1, start - 1, -1))
            if abs(detections.times[k] - detections.times[start]) <= _MOTION_WINDOW
            and (p := anchor.poses[k]) is not None
            and (c := _centre(p)) is not None
            and (h := _tall(p))
        ]
        for i in frames:
            if leaving is not None and abs(detections.times[i] - leaving[0]) > leaving[1] + 1e-9:
                break  # whoever the track holds after that is somebody else
            elapsed = abs(detections.times[i] - detections.times[last_frame])
            reach = min(
                settings.athlete_reach + settings.athlete_speed * elapsed, settings.athlete_maximum_reach
            )
            adjacent = i == last_frame + frames.step
            pose = current.pose(i)
            seen = detections.detections[last_frame]
            expected, typical = _expected(way, detections.times[i]) if way else (None, None)

            def plausible(
                candidate: PoseCandidate,
                last: PoseCandidate = last,
                expected: Vector2 | None = expected,
                typical: float | None = typical,
                reach: float = reach,
            ) -> bool:
                return _fits(candidate, last, expected, typical, reach, settings.maximum_height_change)

            # The tracker may hand the track to somebody passing close by: who was nearer to them is them,
            # and so is somebody else much nearer to where the athlete should be by now.
            if pose is not None and not (
                _within(last, pose, reach)
                and plausible(pose)
                and _same_person(last, seen, pose, expected)
                and (
                    adjacent or not _stood_there(pose, result, detections, last_frame, -frames.step, settings)
                )
                and (
                    expected is None
                    or not any(
                        other is not pose
                        and plausible(other)
                        and _off_course(other, expected) < _NEARER * _off_course(pose, expected)
                        and _within(last, other, reach)
                        for other in detections.detections[i]
                    )
                )
            ):
                pose = None
            if pose is None and (adjacent or elapsed <= settings.maximum_search_duration):
                distance = float("inf")
                for candidate in detections.detections[i]:
                    far = _gap(last, candidate)[0] if expected is None else _off_course(candidate, expected)
                    if (
                        far < distance
                        and _within(last, candidate, reach)
                        and plausible(candidate)
                        and _same_person(last, seen, candidate, expected)
                        and not _stood_there(
                            candidate, result, detections, last_frame, -frames.step, settings
                        )
                        and (
                            owner[id(candidate)] is current
                            or _alike(owner[id(candidate)], i, detections.times, way, typical)
                        )
                    ):
                        pose, distance = candidate, far
                if pose is not None:
                    current = owner[id(pose)]
            if (
                pose is not None
                and leaving is not None
                and typical
                and (hip := pose.hip_center) is not None
                and (before := last.hip_center) is not None
                and abs(hip.y - before.y) > _DROP * typical
            ):
                break  # a sprinter's hips keep their height while leaving: somebody else's do not
            if pose is not None:
                result[i], last, last_frame = pose, pose, i
                if (c := _centre(pose)) is not None and (h := _tall(pose)):
                    way.append((detections.times[i], c, h))
                if leaving is None and way:
                    out = _ran_out(
                        pose, way, frames.step, elapsed, detections.image_width, detections.image_height
                    )
                    if out is not None:
                        leaving = (detections.times[i], out)
    return tuple(result)


def _ran_out(
    pose: PoseCandidate,
    way: Sequence[tuple[float, Vector2, float]],
    step: int,
    frame: float,
    width: float,
    height: float,
) -> float | None:
    """Whether the athlete, seen as `pose` at the end of their `way` (walked forward in time if `step` is
    positive, else back, `frame` seconds a step), runs out of the picture there: hips at the edge they are
    heading for, or past it by the next frame. If so, the seconds they take to leave it altogether."""
    hip = pose.hip_center
    velocity = _velocity(way)
    tall = way[-1][2]
    if hip is None or velocity is None or abs(velocity.x) < _RUNNING * tall:
        return None
    margin = max(EDGE * max(width, height), abs(velocity.x) * frame)
    heading = velocity.x * step  # along the walk
    if (hip.x < margin and heading < 0) or (hip.x > width - margin and heading > 0):
        return _LEAVING * tall / abs(velocity.x)
    return None


@dataclass(frozen=True, slots=True)
class AthleteSelection:
    """Output of the stage `select_athlete`: which track is the athlete and where they run."""

    track_id: int
    raw: PoseSequence
    """The athlete's unprocessed poses."""
    direction: RunningDirection | None
    """`None` if the athlete hardly moves."""

    @staticmethod
    def find_again(
        previous: Sequence[PoseCandidate | None], detections: RawDetections, settings: TrackingSettings
    ) -> tuple[int, int] | None:
        """The id of the track to follow for the person of `previous` (the athlete's raw poses of an earlier
        run) and the frame to begin in, for `select`; `None` if no track shows them. Of the tracks that may be
        theirs the one is taken from which following shows them most."""
        detections, tracks = _distinct(detections, PoseTracker(settings))
        person = Track(-1, tuple(previous))
        found = PoseTracker.matching(previous, tracks)
        if not found:
            return None

        def shown(candidate: tuple[Track, int]) -> float:
            track, frame = candidate
            return sum(_followed([track], tracks, detections, settings, frame)[0].overlaps(person).values())

        track, frame = found[0] if len(found) == 1 else max(found, key=shown)
        return track.id, frame

    @staticmethod
    def select(
        detections: RawDetections,
        track_id: int | None = None,
        settings: TrackingSettings | None = None,
        start: int | None = None,
    ) -> AthleteSelection:
        """Picks the track with `track_id`, or the athlete automatically if there is no such track.

        `start` is a frame in which that track shows the athlete for certain (the one the user clicked):
        following begins there.

        Raises `NoPersonDetectedError` if the video contains no person at all.
        """
        settings = settings or TrackingSettings()
        detections, tracks = _distinct(detections, PoseTracker(settings))
        chosen = next((t for t in tracks if t.id == track_id), None)
        background = background_offsets(detections.camera, 0)
        if chosen is not None:
            track: Track | None = _followed([chosen], tracks, detections, settings, start)[0]
        else:
            # Judged after following, so that a lost and found athlete does not lose to a bystander.
            found = _followed(tracks, tracks, detections, settings, background=background)
            track = PoseTracker.main_track(found, background)
            # Again from their first frame: the same way whichever track led to them.
            if track is not None and (first := track.first_usual_frame) is not None:
                own = next(t for t in tracks if t.poses[first] is track.poses[first])
                again = _followed([own], tracks, detections, settings, first)[0]
                if again.coverage >= _KEPT * track.coverage:  # else they were lost on the way from there
                    track = again
        if track is None:
            raise NoPersonDetectedError("no person detected in any frame")
        raw = detections.raw_sequence(track)
        return AthleteSelection(
            track.id,
            raw,
            RunningDirection.detect(raw, settings.minimum_direction_displacement, background),
        )
