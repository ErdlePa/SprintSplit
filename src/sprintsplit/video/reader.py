"""Frame-accurate decoding: every frame upright as an RGB array with its exact presentation time."""

from __future__ import annotations

import bisect
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import av
import av.container
import av.error
import av.video.frame
import numpy as np
from numpy.typing import NDArray

from sprintsplit.video.errors import DecodeError, FrameNotFoundError, VideoOpenError
from sprintsplit.video.metadata import scan

logger = logging.getLogger("sprintsplit.video")

SEEK_ATTEMPTS = 3
"""Keyframes tried before the target (open GOPs may need an earlier one), then decoding from the start."""


@dataclass(frozen=True, slots=True)
class Frame:
    """One decoded frame."""

    index: int
    time: float
    """Presentation time in file seconds, from the first frame (before slow-motion correction)."""
    image: NDArray[np.uint8]
    """Upright RGB image, shape `(height, width, 3)`, first row at the top."""


class VideoReader:
    """Reads the frames of one video, in order (`frames`) or by index (seek, then decode).

    Use as a context manager or call `close`.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        container = None
        try:
            container = _open(path)
            result = scan(container, path)
        except (av.error.FFmpegError, OSError, VideoOpenError) as e:
            if container is not None:
                container.close()
            logger.error("Cannot open %s: %s", path, e)
            if isinstance(e, VideoOpenError):
                raise
            raise VideoOpenError(f"cannot open {path}: {e}") from e
        self._container = container
        self.metadata = result.metadata
        self._pts, self._keyframes = result.pts, result.keyframe_pts
        self._index_of = {pts: i for i, pts in enumerate(self._pts)}

    def close(self) -> None:
        self._container.close()

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self._pts)

    def frames(self, start: int = 0) -> Iterator[Frame]:
        """The frames from index `start` on, in presentation order; seeks to the keyframe before it.

        Uses its own decoder, so `frame` may be called while iterating.
        """
        self._check_index(start)
        # As in `frame`: a seek may land behind the target; then an earlier keyframe, finally the beginning.
        seeks: list[int | None] = [*self._seek_points(start), None] if start > 0 else [None]
        for seek_pts in seeks:
            with self._reopen() as container:
                last = start - 1
                for decoded in self._decoded(container, seek_pts):
                    frame = self._frame(decoded, minimum=last + 1)  # skips repeated timestamps
                    if frame is None:
                        continue
                    if seek_pts is not None and last < start and frame.index != start:
                        break
                    last = frame.index
                    yield frame
            if last >= start:
                return

    def frame(self, index: int) -> Frame:
        """The frame with `index` (0-based, in presentation order)."""
        self._check_index(index)
        for seek_pts in self._seek_points(index):
            frame = self._first_from(self._decoded(self._container, seek_pts), index)
            if frame is not None and frame.index == index:
                return frame
        # Formats without an index (MPEG-TS) can seek past the target: decode from the start instead.
        with self._reopen() as container:
            frame = self._first_from(self._decoded(container), index)
        if frame is not None and frame.index == index:
            return frame
        logger.error("Frame %d of %s could not be decoded", index, self._path)
        raise DecodeError(f"frame {index} of {self._path} could not be decoded")

    def _reopen(self) -> av.container.InputContainer:
        try:
            return _open(self._path)
        except (av.error.FFmpegError, OSError) as e:  # e.g. moved or unplugged in the meantime
            logger.error("Cannot reopen %s: %s", self._path, e)
            raise VideoOpenError(f"cannot open {self._path}: {e}") from e

    def _check_index(self, index: int) -> None:
        if not 0 <= index < len(self._pts):
            logger.error("Frame %d requested from %s with %d frames", index, self._path, len(self._pts))
            raise FrameNotFoundError(f"frame {index} outside 0..{len(self._pts) - 1}")

    def _seek_points(self, index: int) -> list[int]:
        """The keyframes to try for the frame `index`, nearest first."""
        before = self._keyframes[: bisect.bisect_right(self._keyframes, self._pts[index])]
        # First the frame itself: asked for the key frame of an open GOP, FFmpeg goes to the one before it.
        return [self._pts[index], *reversed(before[-SEEK_ATTEMPTS:])]

    def _first_from(self, decoded: Iterator[av.video.frame.VideoFrame], index: int) -> Frame | None:
        """The first decoded frame at or after `index`; a later one means the target was skipped."""
        for d in decoded:
            if (frame := self._frame(d, minimum=index)) is not None:
                return frame
        return None

    def _decoded(
        self, container: av.container.InputContainer, seek_pts: int | None = None
    ) -> Iterator[av.video.frame.VideoFrame]:
        stream = container.streams.video[0]
        try:
            if seek_pts is not None:
                container.seek(seek_pts, stream=stream, backward=True)
            yield from container.decode(stream)
        except av.error.FFmpegError as e:
            logger.error("Decoding %s failed: %s", self._path, e)
            raise DecodeError(f"decoding {self._path} failed: {e}") from e

    def _frame(self, decoded: av.video.frame.VideoFrame, minimum: int = 0) -> Frame | None:
        """The frame as `Frame`; `None` if it has no known timestamp or lies before index `minimum`."""
        index = self._index_of.get(decoded.pts) if decoded.pts is not None else None
        if index is None or index < minimum or decoded.time_base is None:
            return None
        image = decoded.to_ndarray(format="rgb24")
        upright = np.ascontiguousarray(np.rot90(image, k=-self.metadata.rotation // 90))
        return Frame(index, float((self._pts[index] - self._pts[0]) * decoded.time_base), upright)


def _open(path: Path) -> av.container.InputContainer:
    container = av.open(str(path))
    if container.streams.video:
        # Frame and slice threading; the default (slices only) decodes iPhone clips on one core.
        container.streams.video[0].thread_type = "AUTO"
    return container
