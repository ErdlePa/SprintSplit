"""Linking per-frame person detections into tracks and choosing the athlete among them.

Pose detectors return every person in the image (coaches, athletes in neighbouring lanes, spectators). The
tracker associates detections frame to frame by bounding-box overlap and centre distance; the athlete is the
track with the best combination of coverage, size and horizontal travel.
"""

from __future__ import annotations

import dataclasses
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from sprintsplit.core.camera import CameraSample
from sprintsplit.core.configuration import (
    TrackingSettings,
)
from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.geometry import Rect2, Vector2
from sprintsplit.core.model import PoseCandidate, PoseFrame, PoseSequence
from sprintsplit.core.serialization import (
    JSONObject,
    read_field,
    read_float,
    read_int,
    read_list,
    read_object,
    to_float,
)

OTHER_SIZE = 1.5
"""How much taller or smaller somebody else's box is than usual for a person."""


def similar_height(one: Rect2, other: Rect2, factor: float) -> bool:
    return max(one.height, other.height) <= factor * max(min(one.height, other.height), 1.0)


@dataclass(frozen=True, slots=True)
class Track:
    """One person over the clip: a detection per frame index (`None` where the person was not found)."""

    id: int
    poses: tuple[PoseCandidate | None, ...]

    def pose(self, frame: int) -> PoseCandidate | None:
        return self.poses[frame] if 0 <= frame < len(self.poses) else None

    def overlaps(self, other: Track) -> dict[int, float]:
        """The frames in which both show the same person, by the overlap of their boxes, with that overlap."""
        result = {}
        for i, (a, b) in enumerate(zip(self.poses, other.poses, strict=False)):
            if a is None or b is None or (one := a.bounding_box) is None or (two := b.bounding_box) is None:
                continue
            if (shared := one.intersection_over_union(two)) >= 0.5:
                result[i] = shared
        return result

    @property
    def coverage(self) -> float:
        return sum(p is not None for p in self.poses) / len(self.poses) if self.poses else 0.0

    @property
    def median_height(self) -> float:
        heights = sorted(b.height for p in self.poses if p is not None and (b := p.bounding_box) is not None)
        return heights[len(heights) // 2] if heights else 0.0

    @property
    def first_usual_frame(self) -> int | None:
        """The first frame showing whom the track mostly holds: it may begin on somebody small the athlete
        passes. `None` without a pose."""
        usual = self.median_height
        seen = [(i, b.height) for i, p in enumerate(self.poses) if p is not None and (b := p.bounding_box)]
        first = next((i for i, p in enumerate(self.poses) if p is not None), None)
        return next((i for i, height in seen if abs(height / usual - 1) < OTHER_SIZE - 1), first)

    @property
    def horizontal_travel(self) -> float:
        """Absolute horizontal distance between the first and the last hip position."""
        xs: list[float] = []
        for p in self.poses:
            if p is None:
                continue
            center = p.hip_center or (box.center if (box := p.bounding_box) is not None else None)
            if center is not None:
                xs.append(center.x)
        return abs(xs[-1] - xs[0]) if xs else 0.0

    def speed(self, background: Callable[[int], Vector2]) -> float:
        """The highest horizontal speed over `_SPEED_WINDOW` consecutive frames (their median step), per frame
        and in body heights, with the
        camera's panning (`background`, see `background_offsets`) taken out. 0 for a track shorter than
        that: a person seen for a moment is no athlete, and a start waited for does not slow the athlete."""
        return self._fastest(background)[0]

    def fastest_frame(self, background: Callable[[int], Vector2]) -> int | None:
        """A frame in which the track is as fast as `speed` says; `None` for one that is too short."""
        return self._fastest(background)[1]

    def _fastest(self, background: Callable[[int], Vector2]) -> tuple[float, int | None]:
        hips = {
            i: center.x - background(i).x
            for i, p in enumerate(self.poses)
            if p is not None and (center := p.hip_center or (b.center if (b := p.bounding_box) else None))
        }
        heights = {i: b.height for i, p in enumerate(self.poses) if p is not None and (b := p.bounding_box)}
        return _fastest(hips, heights)


def _fastest(xs: Mapping[int, float], heights: Mapping[int, float]) -> tuple[float, int | None]:
    """`Track.speed` of a person at horizontal positions `xs` (panning taken out) with box `heights`, both
    by frame index, and the frame in the middle of the stretch they were that fast in."""
    # Per frame, so that a jump of the track (another person taken over) counts once, not as speed:
    # the median step of a window of consecutive frames, in the heights of whoever was seen then (a
    # track that took over somebody smaller would look faster in the heights of that one).
    steps = {i: xs[i + 1] - xs[i] for i in xs if i + 1 in xs}
    windows = (
        range(a, a + _SPEED_WINDOW) for a in steps if all(k in steps for k in range(a, a + _SPEED_WINDOW))
    )
    return max(
        (
            (abs(statistics.median(steps[k] for k in w)) / height, w[_SPEED_WINDOW // 2])
            for w in windows
            if (height := statistics.median(heights.get(k, 0.0) for k in w)) > 0
        ),
        key=lambda found: found[0],
        default=(0.0, None),
    )


def peak_speed(xs: Mapping[int, float], heights: Mapping[int, float]) -> float:
    """The speed of `_fastest`."""
    return _fastest(xs, heights)[0]


def athlete_score(coverage: float, size: float, travel: float, fast: float) -> float:
    """How much a person looks like the athlete (see `PoseTracker.main_track`): `coverage` share of frames,
    `size` and `travel` in the tallest person's heights, `fast` share of the fastest person's speed."""
    return math.sqrt(coverage) * (0.5 * size + 0.5 * min(travel, 3) / 3 + 0.25) * (0.1 + fast**2)


_CLICK_MARGIN = 10.0
"""Pixels around a person's box in which a click still hits them."""
_SPEED_WINDOW = 12
"""Frames over which a person's speed is measured."""


def _unpanned(index: int) -> Vector2:
    return Vector2(0, 0)


_TRACK_WINDOW = 8
"""Frames over which it is judged where a person goes next."""


@dataclass(slots=True)
class _OpenTrack:
    id: int
    found: list[int | None]
    last_box: Rect2
    last_frame: int
    way: list[tuple[int, Vector2]] = dataclasses.field(default_factory=list)
    """Frames and box centres so far."""

    def expected(self, frame: int) -> Rect2:
        """Where the person's box should be by `frame`, going on as lately."""
        recent = self.way[-_TRACK_WINDOW - 1 :]
        first = next(step for step in recent if self.last_frame - step[0] <= _TRACK_WINDOW)
        frames = self.last_frame - first[0]
        if frames < _TRACK_WINDOW // 2:
            return self.last_box
        box, moved = self.last_box, (self.way[-1][1] - first[1]) * ((frame - self.last_frame) / frames)
        return Rect2(box.min_x + moved.x, box.min_y + moved.y, box.max_x + moved.x, box.max_y + moved.y)


@dataclass(frozen=True, slots=True)
class PoseTracker:
    """Links detections into tracks (greedy assignment by overlap and centre distance)."""

    settings: TrackingSettings = field(default_factory=TrackingSettings)

    def distinct(self, people: Sequence[PoseCandidate]) -> list[PoseCandidate]:
        """`people` without duplicates, in their order. The detector often finds a person twice: once more in
        a box around them and a neighbour, whose skeleton then lies largely on theirs. The more confident
        skeleton stays; else the athlete's duplicate passes for a bystander standing where they are."""
        kept: list[PoseCandidate] = []
        for pose in sorted(people, key=lambda p: -p.mean_confidence):
            if not any(self._duplicate(pose, other) for other in kept):
                kept.append(pose)
        return [p for p in people if any(p is k for k in kept)]

    def _duplicate(self, pose: PoseCandidate, other: PoseCandidate) -> bool:
        box, other_box = pose.bounding_box, other.bounding_box
        shared = pose.joints.keys() & other.joints.keys()
        if box is None or other_box is None or not shared:
            return False
        reach = self.settings.duplicate_joint_distance * max(box.height, other_box.height)
        close = sum(pose.joints[j].position.distance_to(other.joints[j].position) <= reach for j in shared)
        return close >= self.settings.duplicate_joint_share * len(shared)

    def tracks(self, detections: list[list[PoseCandidate]]) -> list[Track]:
        """Tracks ordered by id; `detections` holds all persons detected in each frame, duplicates are left
        out."""
        people = [self.distinct(found) for found in detections]
        linked = self.link([[p.bounding_box for p in found] for found in people])
        return [
            Track(i, tuple(None if k is None else people[f][k] for f, k in enumerate(found)))
            for i, found in enumerate(linked)
        ]

    def link(self, boxes: Sequence[Sequence[Rect2 | None]], onward: bool = True) -> list[list[int | None]]:
        """Boxes per frame linked into tracks, ordered by their first box: per track and frame the index of
        its box in that frame, `None` where it has none. `onward`: a person is looked for where they go next
        and is of about the same size there; not for the detector's own boxes, which change their width and
        double too often to tell a way."""
        n = len(boxes)
        open_tracks: list[_OpenTrack] = []
        closed: list[_OpenTrack] = []
        next_id = 0
        for f, found in enumerate(boxes):
            for o in open_tracks:
                if f - o.last_frame > self.settings.maximum_missed_frames + 1:
                    closed.append(o)
            open_tracks = [
                o for o in open_tracks if f - o.last_frame <= self.settings.maximum_missed_frames + 1
            ]
            candidates: list[tuple[float, int, int]] = []
            for di, box in enumerate(found):
                if box is None:
                    continue
                for ti, o in enumerate(open_tracks):
                    if onward and not similar_height(o.last_box, box, self.settings.maximum_height_change):
                        continue
                    there = o.expected(f) if onward else o.last_box
                    jump = box.center.distance_to(there.center)
                    allowed = (
                        self.settings.maximum_relative_jump
                        * max(o.last_box.height, box.height)
                        * (f - o.last_frame)
                    )
                    if jump <= allowed:
                        score = box.intersection_over_union(there) + (1 - jump / max(allowed, 1))
                        if onward:
                            score += min(box.height, there.height) / max(box.height, there.height, 1e-9)
                        candidates.append((score, ti, di))
            candidates.sort(key=lambda c: -c[0])
            used_tracks: set[int] = set()
            used_dets: set[int] = set()
            for _, ti, di in candidates:
                if ti in used_tracks or di in used_dets:
                    continue
                used_tracks.add(ti)
                used_dets.add(di)
                o = open_tracks[ti]
                o.found[f] = di
                o.last_box = found[di]  # type: ignore[assignment]  # only boxes are candidates
                o.last_frame = f
                o.way.append((f, o.last_box.center))
            for di, box in enumerate(found):
                if box is not None and di not in used_dets:
                    track: list[int | None] = [None] * n
                    track[f] = di
                    open_tracks.append(_OpenTrack(next_id, track, box, f, [(f, box.center)]))
                    next_id += 1
        return [o.found for o in sorted(closed + open_tracks, key=lambda o: o.id)]

    @staticmethod
    def main_track(tracks: list[Track], background: Callable[[int], Vector2] = _unpanned) -> Track | None:
        """The most likely athlete: the fastest, large, present in many frames and moving horizontally.

        Speed counts most: a sprinter crosses the picture in a fraction of a second, whereas somebody
        jogging or walking past stays much longer.
        """
        max_height = max((t.median_height for t in tracks), default=0.0)
        if max_height <= 0:
            return tracks[0] if tracks else None
        speeds = {t.id: t.speed(background) for t in tracks}
        max_speed = max(speeds.values())

        def score(t: Track) -> float:
            fast = speeds[t.id] / max_speed if max_speed > 0 else 1.0
            return athlete_score(
                t.coverage, t.median_height / max_height, t.horizontal_travel / max_height, fast
            )

        return max(tracks, key=score)

    @staticmethod
    def matching(previous: Sequence[PoseCandidate | None], tracks: list[Track]) -> list[tuple[Track, int]]:
        """The tracks that may show the same person as `previous` (one entry per frame, also of another run),
        each with a frame in which it does, by box overlap: the one that shows them first, from where
        `previous` is as large as usual, and the one that shows them longest. The first may be somebody
        passing them just then, the longest may have been somebody else's before."""
        person = Track(-1, tuple(previous))
        if (first := person.first_usual_frame) is None:
            return []
        shared = {t.id: t.overlaps(person) for t in tracks}
        result = []
        for frame in range(first, len(previous)):
            best = max(tracks, key=lambda t: shared[t.id].get(frame, 0.0), default=None)
            if best is not None and frame in shared[best.id]:
                result.append((best, frame))
                break
        longest = max(tracks, key=lambda t: sum(shared[t.id].values()), default=None)
        if longest is not None and shared[longest.id] and all(t is not longest for t, _ in result):
            result.append((longest, min(shared[longest.id])))
        return result

    @staticmethod
    def track_at(point: Vector2, frame: int, tracks: list[Track]) -> Track | None:
        """The smallest track whose bounding box contains `point` at `frame` (the user clicked it)."""
        hits = [
            (box.area, t)
            for t in tracks
            if (p := t.pose(frame)) is not None
            and (box := p.bounding_box) is not None
            and box.inset_by(-_CLICK_MARGIN).contains(point)
        ]
        return min(hits, key=lambda h: h[0])[1] if hits else None


@dataclass(frozen=True, slots=True)
class RawDetections:
    """Everything the pose detector produced for one video: all persons in every frame.

    Persisted so that the athlete can be re-selected or the post-processing re-run without repeating pose
    detection.
    """

    times: tuple[float, ...]
    """Real-time presentation timestamps (seconds) of the analysed frames."""
    detections: tuple[tuple[PoseCandidate, ...], ...]
    """All detected persons per frame (same length as `times`)."""
    frame_rate: float
    image_width: float
    image_height: float
    failed_frames: int = 0
    """Frames in which pose detection failed with an error; their entry in `detections` is empty."""
    analysed_range: tuple[int, int] | None = None
    """First frame and end (exclusive) the user restricted the analysis to; `None` for the whole video.
    There is still one entry per video frame, the others are empty."""
    camera: tuple[CameraSample, ...] = ()
    """How the background moved; empty for detections from before it was measured."""
    unposed: tuple[tuple[Rect2, ...], ...] = ()
    """The detector's boxes of the persons whose poses were not estimated, per frame (image pixels, y up):
    nobody who could be the athlete. Empty for detections that have everybody's pose."""

    def __post_init__(self) -> None:
        if self.analysed_range is not None and not (
            0 <= self.analysed_range[0] < self.analysed_range[1] <= len(self.times)
        ):
            raise InvalidDataError(f"range {self.analysed_range} outside {len(self.times)} frames")
        if len(self.times) != len(self.detections) or not 0 <= self.failed_frames <= len(self.times):
            raise InvalidDataError(
                f"inconsistent frame counts: {len(self.times)} times, {len(self.detections)} detections, "
                f"{self.failed_frames} failed frames"
            )
        if self.unposed and len(self.unposed) != len(self.times):
            raise InvalidDataError(
                f"{len(self.unposed)} frames of persons without pose, {len(self.times)} times"
            )

    def tracks(self, tracker: PoseTracker | None = None) -> list[Track]:
        return (tracker or PoseTracker()).tracks([list(d) for d in self.detections])

    def sped_up(self, factor: float) -> RawDetections:
        """The same with the times of a video that runs `factor` times slower than it was."""
        if factor == 1:
            return self
        times = tuple(t / factor for t in self.times)
        return dataclasses.replace(self, times=times, frame_rate=self.frame_rate * factor)

    def raw_sequence(self, track: Track) -> PoseSequence:
        """Unprocessed pose sequence of one track."""
        frames = tuple(
            PoseFrame(i, t, p) for i, (t, p) in enumerate(zip(self.times, track.poses, strict=True))
        )
        return PoseSequence(frames, self.frame_rate, self.image_width, self.image_height)

    def to_dict(self) -> JSONObject:
        result: JSONObject = {
            "times": list(self.times),
            "detections": [[p.to_dict() for p in people] for people in self.detections],
            "frameRate": self.frame_rate,
            "imageWidth": self.image_width,
            "imageHeight": self.image_height,
            "failedFrames": self.failed_frames,
        }
        if self.analysed_range is not None:
            result["analysedRange"] = list(self.analysed_range)
        if self.camera:
            result["camera"] = [c.to_dict() for c in self.camera]
        if self.unposed:
            result["unposed"] = [[b.to_dict() for b in boxes] for boxes in self.unposed]
        return result

    @staticmethod
    def from_dict(data: object) -> RawDetections:
        obj = read_object(data, "RawDetections")
        return RawDetections(
            tuple(to_float(t, "times") for t in read_list(read_field(obj, "times"), "times")),
            tuple(
                tuple(PoseCandidate.from_dict(p) for p in read_list(people, "detections"))
                for people in read_list(read_field(obj, "detections"), "detections")
            ),
            read_float(obj, "frameRate"),
            read_float(obj, "imageWidth"),
            read_float(obj, "imageHeight"),
            # Files written before failure counting was introduced have no `failedFrames`.
            read_int(obj, "failedFrames") if "failedFrames" in obj else 0,
            _range_from(obj),
            tuple(CameraSample.from_dict(c) for c in read_list(obj.get("camera", []), "camera")),
            tuple(
                tuple(Rect2.from_dict(b) for b in read_list(boxes, "unposed"))
                for boxes in read_list(obj.get("unposed", []), "unposed")
            ),
        )

    def unposed_track(self, point: Vector2, frame: int, tracker: PoseTracker) -> dict[int, Rect2]:
        """The boxes, by frame, of the person without pose at `point` in `frame` (the user clicked them),
        linked as the tracker links skeletons; empty if there is none."""
        if not self.unposed:
            return {}
        boxes = [list(found) for found in self.unposed]
        for track in tracker.link(boxes, onward=False):
            k = track[frame] if 0 <= frame < len(track) else None
            if k is not None and boxes[frame][k].inset_by(-_CLICK_MARGIN).contains(point):
                return {f: boxes[f][i] for f, i in enumerate(track) if i is not None}
        return {}

    def posing(self, poses: Mapping[int, Sequence[tuple[Rect2, PoseCandidate]]]) -> RawDetections:
        """These detections with the persons of `poses` (per frame: an unposed box and its pose) posed."""
        detections, unposed = list(self.detections), list(self.unposed)
        for f, found in poses.items():
            detections[f] = (*detections[f], *(pose for _, pose in found))
            unposed[f] = tuple(b for b in unposed[f] if all(b != box for box, _ in found))
        return dataclasses.replace(self, detections=tuple(detections), unposed=tuple(unposed))


def _range_from(obj: Mapping[str, object]) -> tuple[int, int] | None:
    if "analysedRange" not in obj:
        return None
    values = read_list(obj["analysedRange"], "analysedRange")
    if len(values) != 2:
        raise InvalidDataError("analysedRange needs a first frame and an end")
    ends = {"first": values[0], "end": values[1]}
    return read_int(ends, "first"), read_int(ends, "end")
