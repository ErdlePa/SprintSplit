"""Decodes the frames around the current position in a thread, so that the player never blocks the UI."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from sprintsplit.video.reader import Frame, VideoReader

logger = logging.getLogger("sprintsplit.ui")

BUDGET = 200_000_000
"""Bytes of decoded frames kept around the position: 31 frames at 1080p, 8 at 4K."""
BEHIND, AHEAD = 12, 18
"""At most this many frames before and after the position, in this ratio."""
_SKIP = 60
"""Up to this far ahead it is cheaper to decode on than to seek."""


class FrameLoader(QObject):
    """Cache of decoded frames around the requested one. `request` and `frame` never block."""

    loaded = Signal()
    """A frame arrived."""
    failed = Signal(object)
    """Decoding failed with this error."""

    def __init__(self, path: Path, parent: QObject | None = None) -> None:
        """Raises `VideoOpenError`."""
        super().__init__(parent)
        self._reader = VideoReader(path)  # used by the thread only, from here on
        self.metadata = self._reader.metadata
        self._count = len(self._reader)
        frame_bytes = 3 * self.metadata.upright_width * self.metadata.upright_height
        share = min(1.0, (BUDGET / frame_bytes - 1) / (BEHIND + AHEAD))
        self._behind, self._ahead = max(2, int(BEHIND * share)), max(4, int(AHEAD * share))
        self._cache: dict[int, Frame] = {}
        self._missing: set[int] = set()
        self._target = 0
        self._closed = False
        self._wake = threading.Condition()
        self._thread = threading.Thread(target=self._run, name="player-decoder", daemon=True)
        self._thread.start()

    def request(self, index: int) -> None:
        with self._wake:
            self._target = min(max(index, 0), self._count - 1)
            self._wake.notify()

    def frame(self, index: int) -> Frame | None:
        """The frame if it is decoded, otherwise the nearest earlier one in the cache."""
        with self._wake:
            if index in self._cache:
                return self._cache[index]
            earlier = [i for i in self._cache if i < index]
            return self._cache[max(earlier)] if earlier else None

    def close(self) -> None:
        with self._wake:
            self._closed = True
            self._wake.notify()
        self._thread.join()
        self._reader.close()

    def _wanted(self) -> int | None:
        """The next frame to decode: the target first, then ahead of it. Called with the lock held."""
        for i in range(self._target, min(self._target + self._ahead + 1, self._count)):
            if i not in self._cache and i not in self._missing:
                return i
        return None

    def _run(self) -> None:
        frames: Iterator[Frame] | None = None
        position = 0  # index the iterator delivers next
        while True:
            with self._wake:
                while not self._closed and (wanted := self._wanted()) is None:
                    self._wake.wait()
                if self._closed:
                    return
                assert wanted is not None
            try:
                if frames is None or not position <= wanted <= position + _SKIP:
                    position = max(0, wanted - self._behind)  # decode some frames behind for stepping back
                    frames = self._reader.frames(position)
                frame = next(frames, None)
            except Exception as e:  # the thread must survive; the page tells the user
                logger.exception("Player cannot decode frame %d", wanted)
                frames = None
                with self._wake:
                    self._missing.add(wanted)
                self.failed.emit(e)
                continue
            with self._wake:
                end = self._count if frame is None else frame.index
                self._missing.update(range(position, end))  # frames the decoder does not deliver
                if frame is None:
                    frames = None
                    continue
                position = frame.index + 1
                low, high = self._target - self._behind, self._target + self._ahead
                self._cache[frame.index] = frame
                # The newest frame up to the position stays even if decoding lags behind playback.
                newest = max((i for i in self._cache if i <= self._target), default=None)
                for index in [i for i in self._cache if not low <= i <= high and i != newest]:
                    del self._cache[index]
                shown = frame.index == newest or low <= frame.index <= high
            if shown:
                self.loaded.emit()
