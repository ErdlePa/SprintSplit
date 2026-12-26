"""The pose backend as the app sees it: the app must not import `pose` itself.

Re-exports the pose errors (for the user messages) and builds the video source with the RTMPose backend.
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import onnxruntime

from sprintsplit.core.configuration import AnalysisConfiguration, DetectionSettings
from sprintsplit.core.geometry import Rect2
from sprintsplit.core.model import PoseCandidate
from sprintsplit.pipeline.progress import CancelToken
from sprintsplit.pipeline.source import VideoPoseSource, pose_person
from sprintsplit.pose.errors import (
    InferenceError,
    ModelDownloadError,
    ModelLoadError,
    ModelMissingError,
    PoseError,
)
from sprintsplit.pose.estimator import PROVIDERS
from sprintsplit.pose.models import MODELS, download
from sprintsplit.pose.rtmpose import RtmPoseEstimator

__all__ = [
    "InferenceError",
    "ModelDownloadError",
    "ModelLoadError",
    "ModelMissingError",
    "PoseError",
    "available_providers",
    "download_models",
    "missing_models",
    "person_poses",
    "video_source",
]


def missing_models() -> bool:
    """Whether the models have yet to be downloaded."""
    return not all(model.path().is_file() for model in MODELS)


def download_models(cancel: CancelToken) -> None:
    """Loads what is missing. Raises `ModelDownloadError` and `AnalysisCancelledError`."""
    for model in MODELS:
        download(model, check=cancel.check)


def available_providers() -> list[str]:
    """Names of the execution providers this installation offers."""
    installed = onnxruntime.get_available_providers()
    return [name for name, provider in PROVIDERS.items() if provider in installed]


def video_source(
    path: Path,
    slow_motion_factor: float | None,
    configuration: AnalysisConfiguration,
    provider: str = "cpu",
    threads: int | None = None,
    frame_range: tuple[int, int] | None = None,
    previous_athlete: Sequence[PoseCandidate | None] = (),
) -> VideoPoseSource:
    """Loads the models, so call it in a worker thread; raises `PoseError` or `PipelineError`."""
    estimator = RtmPoseEstimator(configuration.detection, provider, threads)
    return VideoPoseSource(
        path, estimator, slow_motion_factor, frame_range, configuration.tracking, previous_athlete
    )


def person_poses(
    path: Path,
    boxes: Mapping[int, Rect2],
    progress: Callable[[float], None],
    cancel: CancelToken,
    provider: str = "cpu",
    threads: int | None = None,
) -> dict[int, PoseCandidate]:
    """`source.pose_person` with the RTMPose backend. Raises `PoseError`, `VideoError` or
    `AnalysisCancelledError`."""
    return pose_person(
        path, RtmPoseEstimator(DetectionSettings(), provider, threads), boxes, progress, cancel
    )
