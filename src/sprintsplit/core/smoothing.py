"""Weak keypoints left out, short gaps filled, trajectories smoothed."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.model import Joint, Keypoint, PoseSequence

type _Joints = dict[Joint, Keypoint]


@dataclass(frozen=True, slots=True)
class ButterworthFilter:
    """2nd-order Butterworth low-pass applied forward and backward (zero phase lag), the standard smoothing
    filter for kinematic marker data (Winter, 2009).

    `cutoff` is the -3 dB cutoff of the *combined* forward/backward filter in Hz. Running the filter twice
    lowers its cutoff, so the design cutoff is corrected by Winter's factor 0.802 and clamped below Nyquist.
    """

    cutoff: float
    sample_rate: float

    MINIMUM_LENGTH = 7
    """Shorter input is returned unchanged."""

    def __post_init__(self) -> None:
        if not (self.cutoff > 0 and self.sample_rate > 0):
            raise InvalidDataError(
                f"cutoff {self.cutoff} Hz and sample rate {self.sample_rate} must be positive"
            )

    def filtfilt(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Zero-phase filtering with odd-reflection padding at both ends."""
        if len(x) < self.MINIMUM_LENGTH:
            return x
        from scipy import signal  # here: slow to load, see `app.main`

        correction = (math.sqrt(2) - 1) ** 0.25
        design = min(self.cutoff / correction, 0.45 * self.sample_rate)
        b, a = signal.butter(2, design, fs=self.sample_rate)
        result: NDArray[np.float64] = signal.filtfilt(b, a, x, padtype="odd", padlen=min(len(x) - 1, 18))
        return result


@dataclass(frozen=True, slots=True)
class ConfidenceFilter:
    """Removes keypoints whose detector confidence is below a threshold."""

    minimum_confidence: float = 0.3

    def apply(self, sequence: PoseSequence) -> PoseSequence:
        poses = [
            {j: k for j, k in p.items() if k.confidence >= self.minimum_confidence} if p is not None else None
            for p in sequence.editable()
        ]
        return sequence.with_joints(poses)


@dataclass(frozen=True, slots=True)
class GapFiller:
    """Fills short gaps in each joint's trajectory by linear interpolation in time.

    Longer gaps stay empty: interpolating over e.g. a whole step would invent motion.
    """

    maximum_gap_duration: float = 0.1
    """Longest gap (seconds) that is filled."""

    def apply(self, sequence: PoseSequence, out: frozenset[tuple[int, Joint]] = frozenset()) -> PoseSequence:
        """`out`: video frames and keypoints known to be out of the picture, whose gaps stay empty."""
        frames = sequence.frames
        poses = sequence.editable()
        for joint in Joint:
            last: tuple[int, Keypoint] | None = None
            for i, frame in enumerate(frames):
                keypoint = frame.pose[joint] if frame.pose is not None else None
                if keypoint is None:
                    continue
                if (
                    last is not None
                    and i - last[0] > 1
                    and not any((frames[g].index, joint) in out for g in range(last[0] + 1, i))
                ):
                    t0, t1 = frames[last[0]].time, frame.time
                    if t0 < t1 <= t0 + self.maximum_gap_duration + 1e-9:
                        confidence = min(last[1].confidence, keypoint.confidence)
                        for g in range(last[0] + 1, i):
                            u = (frames[g].time - t0) / (t1 - t0)
                            position = Vector2.lerp(last[1].position, keypoint.position, u)
                            pose = poses[g]
                            if pose is None:  # the athlete was missing completely in this frame
                                pose = poses[g] = {}
                            pose[joint] = Keypoint(position, confidence, is_interpolated=True)
                last = (i, keypoint)
        return sequence.with_joints(poses)


@dataclass(frozen=True, slots=True)
class TrajectorySmoother:
    """Smooths every joint trajectory with a zero-lag Butterworth filter.

    Each contiguous run of samples is filtered separately; runs shorter than the filter's minimum length stay
    untouched. Keypoints keep their confidence.
    """

    cutoff: float = 10.0
    """Cutoff frequency in Hz. Sprint kinematics are usually filtered at 8 to 14 Hz."""

    def apply(self, sequence: PoseSequence) -> PoseSequence:
        if sequence.frame_rate <= 0:
            return sequence
        butterworth = ButterworthFilter(self.cutoff, sequence.frame_rate)
        poses = sequence.editable()
        for joint in Joint:
            track = sequence.track_array(joint)
            present = ~np.isnan(track[:, 0])
            # Start and end indices of the runs of present samples.
            edges = np.flatnonzero(np.diff(np.concatenate(([0], present.astype(np.int8), [0]))))
            for start, end in zip(edges[::2], edges[1::2], strict=True):
                if end - start < ButterworthFilter.MINIMUM_LENGTH:
                    continue
                xs = butterworth.filtfilt(track[start:end, 0])
                ys = butterworth.filtfilt(track[start:end, 1])
                for k, i in enumerate(range(start, end)):
                    pose = poses[i]
                    assert pose is not None
                    pose[joint] = dataclasses.replace(pose[joint], position=Vector2(xs[k], ys[k]))
        return sequence.with_joints(poses)
