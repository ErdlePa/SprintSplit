"""The focal length a phone films with, in pixels of its video."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

type Matrix = NDArray[np.float64]
TYPICAL_FIELD_OF_VIEW = 65.0
"""Degrees across the longer image side of a phone's main camera filming video."""
FOCAL_SPREAD = 0.35
"""How far (log) a camera's focal length may lie off the typical one."""
KNOWN_FOCAL_SPREAD = 0.15
"""How far (log) it may lie off the one the recording names: zoomed in or cropped further."""
VIDEO_CROP = 1.07
"""How much narrower a phone's video shows than its 35-mm equivalent focal length says (the picture is
cropped for stabilising; measured with an iPhone 13's wide and ultra-wide lens)."""


def focal_from_35mm(equivalent: float, width: int, height: int) -> float:
    """The focal length in pixels of a `width` × `height` picture from the 35-mm equivalent one (mm): that
    film is 36 mm wide."""
    return VIDEO_CROP * equivalent / 36 * max(width, height)


def focal_guess(width: int, height: int, focal: float | None) -> tuple[float, float]:
    """The focal length (pixels) to start from and how far (log) the camera's may lie off it: the one the
    recording names (`focal`), else a typical one."""
    if focal is not None:
        return focal, KNOWN_FOCAL_SPREAD
    return max(width, height) / 2 / math.tan(math.radians(TYPICAL_FIELD_OF_VIEW / 2)), FOCAL_SPREAD
