"""The interface of a pose backend, which RTMPose implements."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.geometry import Rect2
from sprintsplit.core.model import PoseCandidate

PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "directml": "DmlExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "rocm": "ROCMExecutionProvider",
}
"""ONNX Runtime execution providers by the name the user chooses. Here, so that listing them stays cheap."""


class PoseEstimator(Protocol):
    """Finds the persons in one image, and the joints of persons.

    Images are upright RGB, shape `(height, width, 3)`, first row at the top. Boxes and positions are pixels
    of that image, origin **bottom-left**, y up. Both methods raise `InferenceError` and may be called from
    several threads at once.
    """

    at_once: int
    """Pictures worth analysing at the same time."""

    def persons(self, image: NDArray[np.uint8]) -> list[Rect2]:
        """The boxes of all persons, one per person."""
        ...

    def poses(self, image: NDArray[np.uint8], boxes: Sequence[Rect2]) -> list[PoseCandidate]:
        """The joints of the persons in `boxes`, from `persons`, in their order."""
        ...
