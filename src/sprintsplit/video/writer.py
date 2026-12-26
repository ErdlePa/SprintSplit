"""Writes upright RGB images with their presentation times into an MP4 that common players show."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from types import TracebackType

import av
import av.error
import av.video.stream
import numpy as np
from numpy.typing import NDArray

from sprintsplit.video.errors import EncodeError

logger = logging.getLogger("sprintsplit.video")

TIME_BASE = Fraction(1, 60000)
"""MPEG-4 Part 2 allows no finer denominator than 65535."""
_BT601 = 6
"""FFmpeg's number for SMPTE 170M, the matrix of its RGB to YUV conversion; players assume BT.709 for HD."""


def encoder() -> str:
    """H.264 where the FFmpeg of the PyAV wheel has it, else MPEG-4 Part 2."""
    return "libx264" if "libx264" in av.codecs_available else "mpeg4"


class VideoWriter:
    """Writes into a hidden file next to `target` that replaces it only on `finish`; leaving the `with` block
    without it removes the unfinished file. Width and height have to be even. Raises `EncodeError`."""

    def __init__(self, target: Path, width: int, height: int, rate: float) -> None:
        self._target = target
        self._pending = target.with_name(f".{target.stem}-{uuid.uuid4().hex[:8]}.mp4")
        self._last = -1
        self._finished = False
        codec = encoder()
        try:
            self._container = av.open(str(self._pending), "w", options={"movflags": "faststart"})
            options = {"crf": "20", "preset": "veryfast"} if codec == "libx264" else {}
            stream = self._container.add_stream(codec, rate=max(1, round(rate)), options=options)
            assert isinstance(stream, av.video.stream.VideoStream)
            stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
            stream.time_base = stream.codec_context.time_base = TIME_BASE
            stream.codec_context.colorspace = _BT601
            if codec == "mpeg4":
                stream.bit_rate = width * height * 8
            self._stream = stream
        except (av.error.FFmpegError, OSError, ValueError) as e:
            self._pending.unlink(missing_ok=True)
            logger.error("Cannot write %s: %s", target, e)
            raise EncodeError(f"cannot write {target}: {e}") from e

    def write(self, image: NDArray[np.uint8], time: float) -> None:
        """`time` in seconds from the start, later than that of the image before."""
        frame = av.VideoFrame.from_ndarray(image, format="rgb24")
        self._last = max(self._last + 1, round(time / TIME_BASE))
        frame.pts, frame.time_base = self._last, TIME_BASE
        self._mux(frame)

    def finish(self, check: Callable[[], None] = lambda: None) -> None:
        """`check` runs last, before the target is replaced; what it raises leaves the target as it was."""
        self._mux(None)  # what the encoder still holds
        try:
            self._container.close()
            check()
            self._pending.replace(self._target)
        except (av.error.FFmpegError, OSError) as e:
            logger.error("Cannot finish %s: %s", self._target, e)
            raise EncodeError(f"cannot finish {self._target}: {e}") from e
        self._finished = True

    def _mux(self, frame: av.VideoFrame | None) -> None:
        try:
            for packet in self._stream.encode(frame):
                self._container.mux(packet)
        except (av.error.FFmpegError, OSError, ValueError) as e:
            logger.error("Encoding %s failed: %s", self._target, e)
            raise EncodeError(f"encoding {self._target} failed: {e}") from e

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if self._finished:
            return
        try:
            self._container.close()
        except (av.error.FFmpegError, OSError) as e:  # the file is thrown away anyway
            logger.warning("Closing the unfinished %s failed: %s", self._pending, e)
        self._pending.unlink(missing_ok=True)
