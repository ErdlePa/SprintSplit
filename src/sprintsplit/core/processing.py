"""Clean-up of the athlete's raw poses: confidence filter, left/right correction, outliers, gap filling,
smoothing."""

from __future__ import annotations

from dataclasses import dataclass

from sprintsplit.core.configuration import PostProcessingSettings
from sprintsplit.core.gait import follow_strides
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.leftright import LeftRightCorrector, exchange_legs
from sprintsplit.core.model import Joint, Keypoint, PoseSequence
from sprintsplit.core.outliers import OutlierFilter, without_impossible
from sprintsplit.core.serialization import (
    JSONObject,
    read_field,
    read_int,
    read_list,
    read_object,
    to_enum,
)
from sprintsplit.core.smoothing import ConfidenceFilter, GapFiller, TrajectorySmoother

type _Joints = dict[Joint, Keypoint]


@dataclass(frozen=True, slots=True)
class PoseCorrection:
    """One joint the user placed in one video frame."""

    frame_index: int
    joint: Joint
    position: Vector2

    def to_dict(self) -> JSONObject:
        return {
            "frameIndex": self.frame_index,
            "joint": self.joint.value,
            "position": self.position.to_dict(),
        }

    @staticmethod
    def from_dict(data: object) -> PoseCorrection:
        obj = read_object(data, "PoseCorrection")
        return PoseCorrection(
            read_int(obj, "frameIndex"),
            to_enum(read_field(obj, "joint"), Joint, "joint"),
            Vector2.from_dict(read_field(obj, "position")),
        )


@dataclass(frozen=True, slots=True)
class PoseOverrides:
    """All joints the user corrected. They count as certain: post-processing keeps them exactly."""

    corrections: tuple[PoseCorrection, ...] = ()

    def of(self, frame_index: int) -> dict[Joint, Vector2]:
        return {c.joint: c.position for c in self.corrections if c.frame_index == frame_index}

    def setting(self, frame_index: int, joint: Joint, position: Vector2 | None) -> PoseOverrides:
        """With the joint placed at `position`; `None` gives it back to the detection."""
        if self.of(frame_index).get(joint) == position:
            return self
        others = tuple(c for c in self.corrections if (c.frame_index, c.joint) != (frame_index, joint))
        if position is None:
            return PoseOverrides(others)
        return PoseOverrides((*others, PoseCorrection(frame_index, joint, position)))

    def apply(self, sequence: PoseSequence) -> PoseSequence:
        if not self.corrections:
            return sequence
        poses = sequence.editable()
        for i, frame in enumerate(sequence.frames):
            if placed := self.of(frame.index):
                pose = poses[i] or {}
                pose.update({joint: Keypoint(position, 1.0) for joint, position in placed.items()})
                poses[i] = pose
        return sequence.with_joints(poses)

    def to_dict(self) -> JSONObject:
        return {"corrections": [c.to_dict() for c in self.corrections]}

    @staticmethod
    def from_dict(data: object) -> PoseOverrides:
        obj = read_object(data, "PoseOverrides")
        corrections = read_list(read_field(obj, "corrections"), "corrections")
        return PoseOverrides(tuple(PoseCorrection.from_dict(c) for c in corrections))


@dataclass(frozen=True, slots=True)
class PosePostProcessor:
    """The complete clean-up chain; `smoother` `None` disables smoothing."""

    confidence_filter: ConfidenceFilter
    left_right_corrector: LeftRightCorrector
    gap_filler: GapFiller
    smoother: TrajectorySmoother | None
    outlier_filter: OutlierFilter | None = None

    @staticmethod
    def configured(settings: PostProcessingSettings, frame_rate: float) -> PosePostProcessor:
        return PosePostProcessor(
            ConfidenceFilter(settings.minimum_confidence),
            LeftRightCorrector(settings.left_right_prior),
            GapFiller(settings.maximum_gap_duration),
            TrajectorySmoother(settings.cutoff(frame_rate)) if settings.smoothing_enabled else None,
            OutlierFilter(settings),
        )

    def process(
        self,
        raw: PoseSequence,
        overrides: PoseOverrides | None = None,
        exchanged: frozenset[int] = frozenset(),
        stride: float | None = None,
    ) -> PoseSequence:
        """`exchanged`: video frames whose legs' labels are exchanged besides, as
        `contacts.alternating_legs` tells. `stride`: seconds of a stride as the contacts tell, with which
        the limbs are checked and filled against themselves a stride before and after (`gait`)."""
        return self.finished(self.repaired(raw, exchanged), overrides, stride)

    def repaired(self, raw: PoseSequence, exchanged: frozenset[int] = frozenset()) -> PoseSequence:
        """The first half of `process`, and the slow one: labels put right and outliers dropped. It knows
        neither the user's corrections nor the stride."""
        s = self.confidence_filter.apply(raw)
        s = exchange_legs(self.left_right_corrector.apply(s), exchanged)
        return s if self.outlier_filter is None else self.outlier_filter.apply(s)

    def finished(
        self, repaired: PoseSequence, overrides: PoseOverrides | None = None, stride: float | None = None
    ) -> PoseSequence:
        """The second half of `process`: corrected, filled and smoothed."""
        overrides = overrides or PoseOverrides()
        # After the left/right repair (the user corrects the labels as shown), before filling and smoothing,
        # so that the neighbouring frames follow.
        s = overrides.apply(repaired)
        legs = (self.outlier_filter or OutlierFilter()).usual_legs(s)
        s, out = follow_strides(s, stride, legs, self.gap_filler.maximum_gap_duration)
        s = self.gap_filler.apply(s, out)
        if self.smoother is not None:
            s = self.smoother.apply(s)
        # Filling and smoothing join what was left; neither may bend a knee forward or pull a toe off its
        # foot: such keypoints are filled again from their neighbours, if that is possible. Then the user's
        # corrections: smoothing must not pull them away again.
        legs = (self.outlier_filter or OutlierFilter()).usual_legs(s)
        s = without_impossible(self.gap_filler.apply(without_impossible(s, legs), out), legs)
        return overrides.apply(s)
