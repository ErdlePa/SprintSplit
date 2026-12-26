"""The analysed part of the video with the review's overlay burnt in, written in a worker thread."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter

from sprintsplit.app.review.image_space import ImageSpace
from sprintsplit.app.review.overlay import Marks, OverlayRenderer
from sprintsplit.app.support.errors import report
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.model import PoseCandidate
from sprintsplit.pipeline.errors import AnalysisCancelledError
from sprintsplit.pipeline.progress import CancelToken
from sprintsplit.video.errors import EncodeError, VideoError
from sprintsplit.video.reader import VideoReader
from sprintsplit.video.writer import VideoWriter

HOLD_SECONDS = 1.0
_HOLD_RATE = 30  # repeated images rather than one long frame, which not every player holds


@dataclass(frozen=True)
class Overlay:
    """What belongs onto one video frame."""

    pose: PoseCandidate | None = None
    center_of_mass: Vector2 | None = None
    marks: Marks = field(default_factory=Marks)
    caption: str = ""
    keyframe: bool = False


@dataclass(frozen=True)
class VideoOptions:
    slowdown: float = 1.0
    """Times slower than the file plays."""
    hold_keyframes: bool = False
    short_side: int | None = None
    """Pixels of the shorter side, never more than the video has; `None` keeps the size."""
    watermark: bool = True
    side_view: bool = False
    """The stick figure alone on the athlete's plane (`side_view.render_side_view`) instead of the video."""


type Render = Callable[[CancelToken, Callable[[int], None]], None]
"""Writes a video, checking the token and reporting the images done."""


def render_video(
    source: Path,
    target: Path,
    overlays: Sequence[Overlay],
    first: int,
    options: VideoOptions,
    cancel: CancelToken,
    progress: Callable[[int], None],
) -> None:
    """Frames `first` to `first + len(overlays)` with their overlays; `progress` gets the frames done.

    Timing follows the presentation times of the source; there is no sound. Raises `VideoError`,
    `AnalysisCancelledError`; the target is only touched on success.
    """
    if target.exists() and target.samefile(source):
        raise EncodeError(f"{target} is the source video")
    with VideoReader(source) as reader:
        metadata = reader.metadata
        width, height = metadata.upright_width, metadata.upright_height
        scale = min(1.0, (options.short_side or min(width, height)) / min(width, height))
        size = (max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2))
        space = ImageSpace(width, height, *size)
        rate = metadata.mean_frame_rate / options.slowdown
        renderer = OverlayRenderer()

        def images() -> Iterable[tuple[float, NDArray[np.uint8], bool]]:
            for frame in reader.frames(first):
                position = frame.index - first
                if position >= len(overlays):
                    return
                overlay = overlays[position]
                image = _draw(frame.image, space, overlay, renderer, options.watermark)
                yield frame.time, image, overlay.keyframe

        with VideoWriter(target, *size, rate) as writer:
            if write_images(writer, images(), options, cancel, progress) == 0:
                raise EncodeError(f"{source}: no frame from index {first} on")
            writer.finish(cancel.check)


def write_images(
    writer: VideoWriter,
    images: Iterable[tuple[float, NDArray[np.uint8], bool]],
    options: VideoOptions,
    cancel: CancelToken,
    progress: Callable[[int], None],
) -> int:
    """Images with their times in the source and whether they are keyframes, slowed down and held as the
    options say; the number written."""
    start, held, done = None, 0.0, 0
    for source_time, image, keyframe in images:
        cancel.check()
        start = source_time if start is None else start
        time = (source_time - start) * options.slowdown + held
        writer.write(image, time)
        if options.hold_keyframes and keyframe:
            for i in range(1, round(HOLD_SECONDS * _HOLD_RATE) + 1):
                writer.write(image, time + i / _HOLD_RATE)
            held += HOLD_SECONDS
        done += 1
        progress(done)
    return done


def _draw(
    source: NDArray[np.uint8], space: ImageSpace, overlay: Overlay, renderer: OverlayRenderer, mark: bool
) -> NDArray[np.uint8]:
    height, width, _ = source.shape
    view_width, view_height = round(space.view_width), round(space.view_height)
    full = QImage(source.data, width, height, 3 * width, QImage.Format.Format_RGB888)
    image = full.scaled(
        view_width,
        view_height,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    ).convertToFormat(QImage.Format.Format_RGB888)
    painter = QPainter(image)
    annotate(painter, space, overlay, renderer, mark)
    painter.end()
    return pixels(image)


def annotate(
    painter: QPainter, space: ImageSpace, overlay: Overlay, renderer: OverlayRenderer, mark: bool
) -> None:
    """The overlay, its caption and the watermark."""
    view_width, view_height = round(space.view_width), round(space.view_height)
    renderer.paint(painter, space, overlay.pose, overlay.center_of_mass, overlay.marks)
    size = max(12, round(min(view_width, view_height) / 36))
    if overlay.caption:
        _text(painter, overlay.caption, size, QRectF(0, 0, view_width, view_height), top=True)
    if mark:
        _text(painter, "SprintSplit", size, QRectF(0, 0, view_width, view_height), top=False)


def pixels(image: QImage) -> NDArray[np.uint8]:
    """The rows of an RGB888 image without their padding."""
    width, height = image.width(), image.height()
    rows = np.frombuffer(image.constBits(), np.uint8).reshape(height, image.bytesPerLine())
    return rows[:, : 3 * width].reshape(height, width, 3).copy()


def _text(painter: QPainter, text: str, size: int, area: QRectF, *, top: bool) -> None:
    """On a dark box: wrapped in the top left corner, or in the bottom right one."""
    font = QFont(painter.font())
    font.setPixelSize(size)
    painter.setFont(font)
    inner = area.adjusted(size, size, -size, -size)
    side = Qt.AlignmentFlag.AlignLeft if top else Qt.AlignmentFlag.AlignRight
    vertical = Qt.AlignmentFlag.AlignTop if top else Qt.AlignmentFlag.AlignBottom
    flags = int(side | vertical) | int(Qt.TextFlag.TextWordWrap)
    box = QFontMetricsF(font).boundingRect(inner, flags, text)
    painter.fillRect(box.adjusted(-4, -2, 4, 2), QColor(0, 0, 0, 170))
    painter.setPen(QColor(245, 245, 245))
    painter.drawText(inner, flags, text)


class VideoExport(QObject):
    """One export running in its own thread. Only `ended` is emitted once cancelled."""

    progressed = Signal(int)
    finished = Signal(str)
    """The message for the user if it failed, else empty."""
    ended = Signal()
    """The thread is done, also after cancelling."""

    def __init__(
        self, render: Render, target: Path, parent: QObject | None = None, more: Sequence[Path] = ()
    ) -> None:
        """`render` writes `target` and, for several videos, `more`."""
        super().__init__(parent)
        self.targets = (target, *more)
        """They appear under their names only once each is finished."""
        self._cancel = CancelToken()
        # Not a daemon: quitting waits until the cancelled export has removed its unfinished file.
        self._thread = threading.Thread(target=self._run, args=(render, target), name="video-export")

    @staticmethod
    def of_video(
        source: Path,
        target: Path,
        overlays: Sequence[Overlay],
        first: int,
        options: VideoOptions,
        parent: QObject | None = None,
    ) -> VideoExport:
        """The frames from `first` on with `overlays` drawn in (`render_video`)."""

        def render(cancel: CancelToken, progress: Callable[[int], None]) -> None:
            render_video(source, target, overlays, first, options, cancel, progress)

        return VideoExport(render, target, parent)

    def start(self) -> None:
        self._thread.start()

    def cancel(self) -> None:
        self._cancel.cancel()

    def wait(self) -> None:
        """Until the thread is done: it draws with Qt, which must not be torn down under it."""
        if self._thread.is_alive():
            self._thread.join()

    @property
    def running(self) -> bool:
        return self._thread.is_alive() and not self._cancel.cancelled

    def _progressed(self, done: int) -> None:
        self._cancel.check()
        self.progressed.emit(done)

    def _run(self, render: Render, target: Path) -> None:
        try:
            render(self._cancel, self._progressed)
        except AnalysisCancelledError:
            logging.getLogger("sprintsplit.ui").info("Video export to %s cancelled", target)
        except (VideoError, OSError) as e:
            self.finished.emit(report(e, f"Exporting the video {target}").message)
        except Exception as e:  # noqa: BLE001, the thread must report it: no file was written
            self.finished.emit(report(e, f"Exporting the video {target}").message)
        else:
            self.finished.emit("")
        with contextlib.suppress(RuntimeError):  # quitting: the object may be gone already
            self.ended.emit()
