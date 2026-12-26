"""Who could be the athlete, judged by the detector's boxes alone: only they get a pose.

The pose model costs about as much per person as the person search per frame, and at a block start most
persons in the picture are bystanders. The athlete is chosen from the skeletons later (`AthleteSelection`);
this only leaves out who is clearly somebody else: everybody far from every person that moves like a
sprinter.
"""

from __future__ import annotations

import bisect
import statistics
from collections.abc import Sequence

import numpy as np

from sprintsplit.core.camera import CameraSample
from sprintsplit.core.configuration import TrackingSettings
from sprintsplit.core.geometry import Rect2
from sprintsplit.core.model import PoseCandidate
from sprintsplit.core.perspective import background_offsets
from sprintsplit.core.tracking import PoseTracker, athlete_score, peak_speed

_RIVALS = 0.2
"""Persons scoring at least this share of the most athlete-like one (`athlete_score`) count as possible
athletes too. In the test clips the athlete always scored highest and bystanders at most a third of that."""
_NEARBY = 0.3
"""Box heights around a possible athlete's box within which everybody gets a pose: following the athlete
weighs the skeletons around them, and a lost athlete is found again there."""
_NEARBY_TIME = 0.1
"""Seconds before and after for which that holds."""
_CUT_TIME = 0.2
"""Seconds before and after a box within which others tell whether it is cut off."""
_CUT_HEIGHTS = (0.5, 0.85)
"""Shares of the others' height between which it is: cut at the knees it keeps about 0.7, and lifting both
feet takes about 0.1 from a runner's. Below, the other is somebody nearer the camera."""
_SAME_TOP = 0.08
"""How far, in box heights, the tops of two boxes of one person lie apart at most."""
_SAME_PLACE, _FASTEST = 0.3, 8.0
"""How far they lie apart across the picture at most, in box heights, and per second between them: sprinters
run up to about 7 body heights a second."""
_TWICE = 0.15
"""Box heights within which two boxes of a frame are one person found twice."""
_SMALLER = 0.35
"""Share of the height of somebody whole beside it that a box of somebody else has at least."""
_OFTEN_WHOLE = 0.5
"""Frames showing somebody whole for each that shows them short: a sprinter was cut off in up to half of the
frames, somebody sitting is short in all."""
_FEWEST_WHOLE = 3
"""Longer boxes it takes: a single one may hold two persons."""


def posed(
    boxes: Sequence[Sequence[Rect2]],
    times: Sequence[float],
    camera: Sequence[CameraSample],
    settings: TrackingSettings,
    previous: Sequence[PoseCandidate | None] = (),
) -> list[list[bool]]:
    """Per frame and box of `boxes` (image pixels, y up) whether that person gets a pose. `previous` is the
    athlete of an earlier analysis (a pose per frame): whoever stands where they stood keeps theirs."""
    tracks = PoseTracker(settings).link(boxes, onward=False)
    chosen: list[list[Rect2]] = [[] for _ in boxes]
    for track in _possible_athletes(tracks, boxes, camera):
        for f, k in enumerate(track):
            if k is not None:
                chosen[f].append(boxes[f][k])
    result = []
    for f, found in enumerate(boxes):
        window = range(
            bisect.bisect_left(times, times[f] - _NEARBY_TIME),
            bisect.bisect_right(times, times[f] + _NEARBY_TIME),
        )
        near = [box for g in window for box in chosen[g]]
        before = pose.bounding_box if f < len(previous) and (pose := previous[f]) is not None else None
        result.append(
            [
                any(_touch(box.inset_by(-_NEARBY * box.height), other) for other in near)
                or (before is not None and box.contains(before.center))
                for box in found
            ]
        )
    return result


def uncut(
    boxes: Sequence[Sequence[Rect2]], times: Sequence[float], chosen: Sequence[Sequence[bool]]
) -> list[list[Rect2]]:
    """The `chosen` of `boxes` per frame, those that leave out the legs reaching down to the feet.

    Before a busy background the detector now and then ends a sprinter's box at the knees for some frames; the
    pose model then puts both feet on the edge of what it sees, and ground contacts end early or are lost.
    Such a box has its top where the boxes just before and after have theirs, but these reach much lower.
    They have to lie on a way that leads through it, else they are a sprinter's passing somebody who sits; so
    they are where the frame shows somebody whole beside it, or the box is short nearly always."""
    result = []
    for f, found in enumerate(boxes):
        window = range(
            bisect.bisect_left(times, times[f] - _CUT_TIME),
            bisect.bisect_right(times, times[f] + _CUT_TIME),
        )
        whole = []
        for box, wanted in zip(found, chosen[f], strict=True):
            if not wanted:
                continue
            beside, longer, short = False, list[tuple[float, Rect2]](), set[int]()
            for g in window:
                for other in boxes[g]:
                    share = box.height / max(other.height, 1e-9)
                    tall = max(box.height, other.height)
                    if abs(other.max_y - box.max_y) > _SAME_TOP * tall:
                        continue
                    aside = abs(other.center.x - box.center.x) / tall
                    if g == f and _SMALLER < share < _CUT_HEIGHTS[1]:
                        beside |= _TWICE < aside <= _SAME_PLACE + _FASTEST * _CUT_TIME
                    if aside > _SAME_PLACE + _FASTEST * abs(times[g] - times[f]):
                        continue
                    if _CUT_HEIGHTS[0] < share < _CUT_HEIGHTS[1]:
                        longer.append((times[g] - times[f], other))
                    elif _CUT_HEIGHTS[1] <= share <= 1 / _CUT_HEIGHTS[1]:
                        short.add(g)
            seldom = len({t for t, _ in longer}) >= _OFTEN_WHOLE * len(short)
            if not beside and seldom and len(longer) >= _FEWEST_WHOLE and _leads_through(longer, box):
                lowest = statistics.median(other.min_y for _, other in longer)
                box = Rect2(box.min_x, min(box.min_y, lowest), box.max_x, box.max_y)
            whole.append(box)
        result.append(whole)
    return result


def _leads_through(longer: Sequence[tuple[float, Rect2]], box: Rect2) -> bool:
    """Whether the way of the `longer` boxes (seconds from now) leads through `box` now."""
    times = np.array([t for t, _ in longer])
    xs = np.array([other.center.x for _, other in longer])
    now = float(xs.mean())
    if np.ptp(times) > 0:
        now = float(np.polyfit(times, xs, 1)[1])
    return bool(abs(now - box.center.x) <= _SAME_PLACE * statistics.median(b.height for _, b in longer))


def _possible_athletes(
    tracks: list[list[int | None]], boxes: Sequence[Sequence[Rect2]], camera: Sequence[CameraSample]
) -> list[list[int | None]]:
    """The most athlete-like track and those scoring nearly as high (`athlete_score`)."""
    if not tracks:
        return []
    background = background_offsets(camera, 0)
    seen = [{f: boxes[f][k] for f, k in enumerate(track) if k is not None} for track in tracks]
    heights = [statistics.median(b.height for b in found.values()) for found in seen]
    tallest = max(heights)
    speeds = [
        peak_speed(
            {f: b.center.x - background(f).x for f, b in found.items()},
            {f: b.height for f, b in found.items()},
        )
        for found in seen
    ]
    fastest = max(speeds)
    scores = [
        athlete_score(
            len(found) / len(boxes),
            height / tallest,
            abs(found[max(found)].center.x - found[min(found)].center.x) / tallest,
            speed / fastest if fastest > 0 else 1.0,
        )
        for found, height, speed in zip(seen, heights, speeds, strict=True)
    ]
    best = max(scores)
    return [t for t, score in zip(tracks, scores, strict=True) if score >= _RIVALS * best]


def _touch(a: Rect2, b: Rect2) -> bool:
    return a.min_x <= b.max_x and b.min_x <= a.max_x and a.min_y <= b.max_y and b.min_y <= a.max_y
