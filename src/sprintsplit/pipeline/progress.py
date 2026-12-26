"""The stages of the analysis, their progress and cancellation. No Qt: progress is a plain callback."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from sprintsplit.pipeline.errors import AnalysisCancelledError


class PipelineStage(StrEnum):
    """The stages in execution order; each depends only on the outputs of the stages before it, namely of
    those in `inputs`."""

    EXTRACT_POSES = "extractPoses"
    """Video → all persons in every frame. The expensive stage."""
    SELECT_ATHLETE = "selectAthlete"
    """The athlete's track and the running direction."""
    POST_PROCESS = "postProcess"
    """Clean-up of the athlete's poses and the recording quality."""
    DETECT_EVENTS = "detectEvents"
    """Block start or top speed, and the keyframes."""
    CALIBRATE = "calibrate"
    """Cones, lane lines and the camera. It needs a picture of the video, which the caller provides
    (`Pipeline.calibrate`); recomputing from stored detections leaves it out."""

    @property
    def order(self) -> int:
        return list(PipelineStage).index(self)

    @property
    def inputs(self) -> tuple[PipelineStage, ...]:
        """The stages whose outputs this one reads."""
        return _INPUTS[self]

    def depends_on(self, other: PipelineStage) -> bool:
        """Whether this stage reads the output of `other`, directly or through others."""
        return any(s is other or s.depends_on(other) for s in self.inputs)


_INPUTS = {
    PipelineStage.EXTRACT_POSES: (),
    PipelineStage.SELECT_ATHLETE: (PipelineStage.EXTRACT_POSES,),
    PipelineStage.POST_PROCESS: (PipelineStage.EXTRACT_POSES, PipelineStage.SELECT_ATHLETE),
    PipelineStage.DETECT_EVENTS: (PipelineStage.EXTRACT_POSES, PipelineStage.POST_PROCESS),
    # The raw poses only: neither the clean-up nor the events change the calibration.
    PipelineStage.CALIBRATE: (PipelineStage.EXTRACT_POSES, PipelineStage.SELECT_ATHLETE),
}


_WEIGHTS = {
    PipelineStage.EXTRACT_POSES: 85,
    PipelineStage.SELECT_ATHLETE: 2,
    PipelineStage.POST_PROCESS: 2,
    PipelineStage.DETECT_EVENTS: 1,
    PipelineStage.CALIBRATE: 10,
}
"""Share of the total processing time in percent, only used to combine stage progress into one value."""


@dataclass(frozen=True, slots=True)
class PipelineProgress:
    """Progress of one stage."""

    stage: PipelineStage
    fraction: float
    """Progress within the stage, 0..1."""

    @property
    def overall(self) -> float:
        """Progress of the whole pipeline, 0..1; the stages before `stage` count as done."""
        done = sum(w for s, w in _WEIGHTS.items() if s.order < self.stage.order)
        return (done + _WEIGHTS[self.stage] * self.fraction) / 100


type ProgressCallback = Callable[[PipelineProgress], None]


class CancelToken:
    """Asks a running analysis to stop; may be cancelled from any thread."""

    def __init__(self) -> None:
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        self._cancelled.set()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def check(self) -> None:
        """Raises `AnalysisCancelledError` once cancelled."""
        if self._cancelled.is_set():
            raise AnalysisCancelledError("the analysis was cancelled")
