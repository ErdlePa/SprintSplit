"""The settings that steer the stored stages or are varied in tests and comparisons.

Stored with every analysis result, so a result can be reproduced and the pipeline can tell which stages a
changed setting affects. Fixed numbers of a single method stay in its module, explained there; the pipeline
does not notice when one changes, so raise the versions (`pipeline.versions`). Missing or unknown fields fall
back to their defaults, so results stored before a field existed stay readable.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from sprintsplit.core.serialization import JSONObject, read_bool, read_float, read_int, read_object


def _camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(part.capitalize() for part in rest)


_READERS = {"bool": read_bool, "int": read_int, "float": read_float}
"""Reader per declared field type (annotations are strings here, see `from __future__`)."""


def _settings_to_dict(settings: Any) -> JSONObject:
    return {_camel(f.name): getattr(settings, f.name) for f in dataclasses.fields(settings)}


def _settings_from_dict[T](cls: type[T], data: object, what: str) -> T:
    """Reads the fields present in `data`, typed like their defaults; the rest keep their default."""
    obj: Mapping[str, object] = read_object({} if data is None else data, what)
    default: Any = cls()
    values: dict[str, object] = {}
    for f in dataclasses.fields(default):
        key = _camel(f.name)
        if key not in obj:
            continue
        values[f.name] = _READERS[str(f.type)](obj, key)
    return dataclasses.replace(default, **values)  # type: ignore[no-any-return]


@dataclass(frozen=True, slots=True)
class DetectionSettings:
    """Finding persons and joints (stage `extract_poses`).

    Changing these does not trigger a recomputation: pose detection runs once per video.
    """

    minimum_person_score: float = 0.3
    """Detector boxes below this score are ignored."""
    tile_share: float = 0.6
    """The detector also looks at two tiles, each this share of the longer side: its picture is so small that
    it misses a crouched athlete in the blocks. 0 turns the tiles off."""
    maximum_box_overlap: float = 0.55
    """Boxes of whole picture and tiles that overlap more than this (intersection over union) are one."""
    maximum_box_containment: float = 0.8
    """A box lying by more than this share inside a better one is a part of that person: its skeleton would be
    a ghost that the athlete is lost to."""


@dataclass(frozen=True, slots=True)
class TrackingSettings:
    """Linking detections into tracks and choosing the athlete (stage `select_athlete`)."""

    maximum_missed_frames: int = 10
    """Frames a track may go undetected before it is closed."""
    maximum_relative_jump: float = 0.5
    """Maximum centre jump per frame relative to the box height."""
    minimum_direction_displacement: float = 10.0
    """Minimum net hip displacement (pixels) for a running direction to be reported."""
    # Following the athlete across losses and switches, in box heights.
    # shortcut: fitted to synthetic motion, no comparison of appearance; tune with real recordings.
    athlete_reach: float = 0.5
    """How far from the last skeleton the athlete is looked for right away; not below the tracker's jump."""
    athlete_speed: float = 7.0
    """Growth of that reach per second without the athlete (a sprinter covers about 6 heights)."""
    athlete_maximum_reach: float = 2.5
    """The reach grows no further: somebody farther away is not taken for the athlete."""
    maximum_search_duration: float = 0.5
    """Seconds after the last skeleton during which the athlete is looked for."""
    maximum_height_change: float = 2.0
    """Factor by which the athlete's box height may differ from the last skeleton: a much smaller or larger
    person (sitting nearby, standing farther back) is somebody else."""
    duplicate_joint_distance: float = 0.1
    """Joints of two skeletons closer than this (in box heights) are the same joint."""
    duplicate_joint_share: float = 0.5
    """Two skeletons in one frame sharing at least this share of their joints are one person found twice."""


@dataclass(frozen=True, slots=True)
class PostProcessingSettings:
    """Clean-up of the athlete's poses (stage `post_process`)."""

    minimum_confidence: float = 0.3
    """Keypoints below this confidence are discarded."""
    left_right_prior: float = 0.03
    """What a frame with left and right limbs swapped against the detection costs, in leg lengths: of two
    equally smooth labellings the detected one is kept."""
    maximum_gap_duration: float = 0.1
    """Longest gap (seconds) that is interpolated."""
    outlier_deviation_ratio: float = 0.25
    """Share of the leg length a keypoint may lie off the path of its neighbours in time before it is
    dropped."""
    outlier_window: float = 0.1
    """Seconds before and after a keypoint whose neighbours give its path."""
    maximum_bone_stretch: float = 1.6
    """A bone this much longer than usual around that time drops its outer keypoint."""
    bone_length_window: float = 1.0
    """Seconds around a frame a bone's usual length is taken from (the athlete may come closer)."""
    long_outlier_deviation_ratio: float = 0.35
    """Share of the leg length keypoints jump off by, and back within `long_outlier_window` seconds, to be
    dropped together (with a limb bone at them distorted)."""
    long_outlier_window: float = 0.2
    """Longest time (seconds) keypoints are dropped together for."""
    outlier_refill_duration: float = 0.3
    """Seconds a limb's dropped keypoint is put back for, along with its parent joint."""
    smoothing_enabled: bool = True
    smoothing_cutoff: float = 10.0
    """Smoothing cutoff frequency (Hz) for high frame rates."""
    maximum_cutoff_to_frame_rate_ratio: float = 0.4
    """The cutoff never exceeds this share of the frame rate (stays below Nyquist)."""
    maximum_camera_drift: float = 0.01
    """Share of the image width the background may leave its place before the camera counts as moving."""
    maximum_camera_zoom: float = 0.01
    """Relative change of size of the background that counts as zooming."""

    def cutoff(self, frame_rate: float) -> float:
        """Effective smoothing cutoff for a frame rate."""
        return min(self.smoothing_cutoff, self.maximum_cutoff_to_frame_rate_ratio * frame_rate)


@dataclass(frozen=True, slots=True)
class EventSettings:
    """Keyframe events and their corrections."""

    override_match_tolerance: float = 0.15
    """Seconds an automatic event may have shifted and still receive the user's correction."""
    deletion_match_tolerance: float = 0.04
    """The same for deletions; tighter, so that a neighbouring real event is not removed."""
    uncertain_confidence: float = 0.5
    """Events below this confidence are marked as uncertain."""


@dataclass(frozen=True, slots=True)
class ContactSettings:
    """Ground contact detection: a foot on the ground rests on its footprint. Distances are shares of the leg
    length; fitted on 60 fps test clips against the frames.

    shortcut: tune them on annotated recordings.
    """

    still_ratio: float = 0.25
    """Foot speed, as a share of the hip speed, below which the foot rests on the ground."""
    footprint_tolerance: float = 0.08
    """How far the toe may be off its footprint and still be on the ground (a foot rolls over the toes)."""
    touchdown_tolerance_share: float = 0.3
    """Share of `footprint_tolerance` within which the toe counts as having touched down: the foot comes
    down on its footprint, so that the full tolerance would see the touchdown before the foot is on it."""
    toe_off_tolerance_share: float = 0.7
    """The same for the toe-off: the foot has left the ground a frame or two before it is that far
    away. Both shares fitted to the contacts users corrected in start clips (touchdown 20 ms early, toe-off
    10 ms late before); at top speed the touchdown has its own share (`KeyframeSettings`)."""
    height_ratio: float = 0.1
    """A footprint higher than this above the ground line through all of them is no contact."""
    minimum_duration: float = 0.06
    """Seconds: nobody's foot is on the ground for less, not even at top speed."""
    maximum_duration: float = 0.25
    minimum_flight_time: float = 0.02
    """Seconds between a toe-off and the next touchdown."""
    minimum_swing_time: float = 0.15
    """Seconds a foot is at least in the air between two of its contacts: the other foot's contact and two
    flights."""
    maximum_body_distance_ratio: float = 0.6
    """Horizontal distance of the foot from the centre of mass, as a share of the leg, that the centre of mass
    comes within at some time of the contact."""
    maximum_ground_slope: float = 0.6
    """Footprints along a straight lane lie on a straight line in the picture too: level from the side, steep
    seen obliquely from in front or behind."""
    same_side_confidence_factor: float = 0.5
    """Applied to two contacts of the same foot in a row (one was probably missed in between)."""


@dataclass(frozen=True, slots=True)
class KeyframeSettings:
    """Keyframes between and within the contacts (top speed)."""

    minimum_thigh_prominence: float = 3.0
    """Degrees a thigh angle extremum must stand out by."""
    maximum_swing_duration: float = 0.45
    """Seconds searched at most after a toe-off; the next contact of the same foot ends the search."""
    fallback_confidence_factor: float = 0.7
    """Applied to a mid stance that had to be taken as the middle of the contact."""
    touchdown_tolerance_share: float = 0.65
    """`ContactSettings.touchdown_tolerance_share` at top speed. The smoothed toe comes down on its footprint
    more slowly than the foot does, the more so the faster the foot comes: with the share of the start the
    touchdown came a frame late in more than half the contacts of the annotated top speed clips (120 fps).
    Chosen on six of them, checked on six others (contacts 4.8 ms short on average before, 0.4 ms now)."""


@dataclass(frozen=True, slots=True)
class BlockStartSettings:
    """Set position, movement onset and block exits. Distances are shares of the leg length.

    shortcut: fitted to the synthetic start of the tests; tune on annotated recordings.
    """

    stillness_window: float = 0.2
    """Seconds over which the hips must stay put to count as still."""
    maximum_still_deviation: float = 0.02
    minimum_set_duration: float = 0.3
    maximum_hip_below_shoulders: float = 0.1
    """In the set position the hips are at least about as high as the shoulders."""
    maximum_hand_height: float = 0.25
    """Height of the hands above the ground in the set position."""
    set_before_onset: float = 0.5
    """Seconds before the movement onset at which the set position is marked (not before the still phase
    begins). The athlete holds the position for long, so its exact moment does not matter."""
    onset_factor: float = 5.0
    """Standard deviations of the resting hips that count as movement."""
    onset_distance: float = 0.01
    """At least this far, however still the rest was."""
    block_clear_distance: float = 0.3
    """The front foot this far from its place in the set position has left the block for sure; the push-off
    (triple extension) is the front leg's fullest extension before."""
    exit_distance: float = 0.04
    """Horizontal way of a foot from its place in the set position that counts as leaving the block."""
    maximum_contact_duration: float = 0.3
    """Contacts of the first steps last longer than at top speed."""


@dataclass(frozen=True, slots=True)
class ModeSettings:
    """Telling a block start from a flying run."""

    starting_window: float = 0.3
    """Seconds at the start of the clip looked at when there is no set position."""
    minimum_starting_trunk_lean: float = 45.0
    """Degrees of forward lean that suggest the clip begins in the middle of a start."""
    minimum_confidence: float = 0.6
    """Below this the user is asked or the library marks the analysis."""


@dataclass(frozen=True, slots=True)
class MetricSettings:
    speed_window: float = 0.1
    """Seconds over which the momentary speed shown with every frame is taken: longer hides the rise and fall
    within each step, shorter shows the joints' noise."""
    keypoint_uncertainty_degrees: float = 5.0
    """Angle uncertainty added for keypoints of confidence 0, in proportion for better ones."""
    keypoint_uncertainty_pixels: float = 3.0
    """How precisely a joint is found, for the uncertainty of distances.

    shortcut: assumed; measure on annotated recordings.
    """
    lane_position_uncertainty: float = 0.15
    """Metres across the lane by which the plane distances are measured on may be off: what is nearer to the
    camera is larger in the picture, so with a camera 4 m away this alone makes 4 % of a length."""


@dataclass(frozen=True, slots=True)
class AnalysisConfiguration:
    """The settings of one analysis; `AnalysisConfiguration()` is what the app analyses with."""

    tracking: TrackingSettings = field(default_factory=TrackingSettings)
    post_processing: PostProcessingSettings = field(default_factory=PostProcessingSettings)
    detection: DetectionSettings = field(default_factory=DetectionSettings)
    events: EventSettings = field(default_factory=EventSettings)
    contacts: ContactSettings = field(default_factory=ContactSettings)
    keyframes: KeyframeSettings = field(default_factory=KeyframeSettings)
    block_start: BlockStartSettings = field(default_factory=BlockStartSettings)
    modes: ModeSettings = field(default_factory=ModeSettings)
    metrics: MetricSettings = field(default_factory=MetricSettings)

    def to_dict(self) -> JSONObject:
        return {
            "tracking": _settings_to_dict(self.tracking),
            "postProcessing": _settings_to_dict(self.post_processing),
            "detection": _settings_to_dict(self.detection),
            "events": _settings_to_dict(self.events),
            "contacts": _settings_to_dict(self.contacts),
            "keyframes": _settings_to_dict(self.keyframes),
            "blockStart": _settings_to_dict(self.block_start),
            "modes": _settings_to_dict(self.modes),
            "metrics": _settings_to_dict(self.metrics),
        }

    @staticmethod
    def from_dict(data: object) -> AnalysisConfiguration:
        obj = read_object(data, "AnalysisConfiguration")
        return AnalysisConfiguration(
            _settings_from_dict(TrackingSettings, obj.get("tracking"), "tracking"),
            _settings_from_dict(PostProcessingSettings, obj.get("postProcessing"), "postProcessing"),
            _settings_from_dict(DetectionSettings, obj.get("detection"), "detection"),
            _settings_from_dict(EventSettings, obj.get("events"), "events"),
            _settings_from_dict(ContactSettings, obj.get("contacts"), "contacts"),
            _settings_from_dict(KeyframeSettings, obj.get("keyframes"), "keyframes"),
            _settings_from_dict(BlockStartSettings, obj.get("blockStart"), "blockStart"),
            _settings_from_dict(ModeSettings, obj.get("modes"), "modes"),
            _settings_from_dict(MetricSettings, obj.get("metrics"), "metrics"),
        )
