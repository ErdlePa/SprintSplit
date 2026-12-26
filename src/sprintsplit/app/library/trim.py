"""Trimming a video before its analysis: only the part chosen is kept (as a shorter copy) and analysed.

The bar under the preview shows the whole video with the part kept; drag its ends to move them (the preview
follows), click or drag elsewhere to look. Keys: ←/→ one frame (with Shift ten), Home/End to the ends of the
part, I/O put them at the frame shown, Space plays the part.

The copy starts at a key frame and ends before one, so it may hold a few frames more; they are not analysed.
"""

from __future__ import annotations

import bisect
import time
from enum import Enum, auto
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QKeySequence, QMouseEvent, QPainter, QPaintEvent, QPen, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from sprintsplit.app.review.canvas import VideoCanvas
from sprintsplit.app.review.frames import FrameLoader
from sprintsplit.app.support import style
from sprintsplit.app.support.dialogs import dialog_buttons
from sprintsplit.app.support.errors import report
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.app.support.icons import set_icon
from sprintsplit.core.language import tr

MINIMUM_FRAMES = 2
_MARGIN = 10
_GRAB = 9
_TICK = 0.015
"""Seconds between the steps of the playback."""


class _Drag(Enum):
    POSITION = auto()
    FIRST = auto()
    LAST = auto()


class RangeBar(QWidget):
    """The whole video as a bar: the part kept between two handles, the frame shown as a line."""

    moved = Signal(int)
    """The frame to show."""
    changed = Signal()
    """`first` or `end` changed."""

    def __init__(self, count: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.count = count
        self.first, self.end, self.position = 0, count, 0
        self._drag: _Drag | None = None
        self.setMinimumHeight(44)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName(
            tr(
                "Zeitleiste: behaltener Teil und gezeigtes Bild",
                "Timeline: the part kept and the frame shown",
            )
        )

    def set_range(self, first: int, end: int) -> None:
        """Keeps at least `MINIMUM_FRAMES` frames within the video; the end is exclusive."""
        end = min(max(end, MINIMUM_FRAMES), self.count)
        first = max(min(first, end - MINIMUM_FRAMES), 0)  # a video too short keeps all
        if (first, end) != (self.first, self.end):
            self.first, self.end = first, end
            self.update()
            self.changed.emit()

    def set_position(self, index: int) -> None:
        index = min(max(index, 0), self.count - 1)
        if index != self.position:
            self.position = index
            self.update()
            self.moved.emit(index)

    def _x(self, index: float) -> float:
        """Left edge of a frame; frame `count` is the right end."""
        return _MARGIN + (self.width() - 2 * _MARGIN) * index / max(self.count, 1)

    def _index(self, x: float) -> int:
        share = (x - _MARGIN) / max(self.width() - 2 * _MARGIN, 1)
        return min(max(int(share * self.count), 0), self.count - 1)

    def _boundary(self, x: float) -> int:
        """The border between frames nearest to `x`: 0 before the first, `count` after the last."""
        share = (x - _MARGIN) / max(self.width() - 2 * _MARGIN, 1)
        return min(max(round(share * self.count), 0), self.count)

    def _grabbed(self, x: float) -> _Drag:
        first, last = abs(x - self._x(self.first)), abs(x - self._x(self.end))
        if min(first, last) > _GRAB:
            return _Drag.POSITION
        return _Drag.FIRST if first < last or (first == last and x < self._x(self.first)) else _Drag.LAST

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._drag = self._grabbed(event.position().x())
        self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        x = event.position().x()
        if self._drag is None:
            grabbed = self._grabbed(x) is not _Drag.POSITION
            self.setCursor(Qt.CursorShape.SizeHorCursor if grabbed else Qt.CursorShape.PointingHandCursor)
            return
        index = self._index(x)
        if self._drag is _Drag.FIRST:
            self.set_range(self._boundary(x), self.end)
            self.set_position(self.first)
        elif self._drag is _Drag.LAST:
            self.set_range(self.first, self._boundary(x))
            self.set_position(self.end - 1)
        else:
            self.set_position(index)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag = None

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        height = self.height()
        track = QRectF(self._x(0), height / 2 - 7, self._x(self.count) - self._x(0), 14)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(style.BORDER_STRONG))  # cut away
        painter.drawRoundedRect(track, 4, 4)
        kept = QRectF(
            self._x(self.first), track.top(), self._x(self.end) - self._x(self.first), track.height()
        )
        painter.setBrush(QColor(style.ACCENT_ROW))
        painter.drawRect(kept)
        painter.setBrush(QColor(style.ACCENT))
        for x in (kept.left(), kept.right()):
            painter.drawRoundedRect(QRectF(x - 3, height / 2 - 14, 6, 28), 2, 2)
        x = self._x(self.position + 0.5)
        painter.setPen(QPen(QColor(style.NAVY), 2))
        painter.drawLine(int(x), 4, int(x), height - 4)
        if self.hasFocus():
            painter.setPen(QPen(QColor(style.BORDER_STRONG), 1, Qt.PenStyle.DotLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))


class TrimDialog(QDialog):
    """Preview with the bar; the frames outside the part are not kept."""

    def __init__(
        self,
        path: Path,
        frame_range: tuple[int, int] | None,
        slow_motion: float,
        parent: QWidget | None = None,
    ) -> None:
        """Raises `VideoOpenError`."""
        super().__init__(parent)
        self._loader = FrameLoader(path)
        self._loader.setParent(self)
        metadata = self._loader.metadata
        self._times = tuple(metadata.frame_times)
        self._slow_motion = slow_motion
        self._failed = False
        self.setWindowTitle(tr(f"Zuschneiden – {path.name}", f"Trim – {path.name}"))
        self.resize(960, 680)

        self.canvas = VideoCanvas(metadata.upright_width, metadata.upright_height)
        self.bar = RangeBar(len(self._times))
        self.bar.set_range(*(frame_range or (0, len(self._times))))
        self.current = QLabel()
        self.current.setMinimumWidth(170)
        self.range_label = QLabel()
        self.range_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.play_button = QPushButton()
        self.play_button.setObjectName("play")
        self.play_button.setAccessibleName(tr("Wiedergabe starten oder anhalten", "Start or pause playback"))
        set_icon(self.play_button, "play", style.ON_ACCENT)
        self.play_button.setToolTip(
            tr("Den behaltenen Teil abspielen (Leertaste)", "Play the part kept (space bar)")
        )
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self._play)

        controls = QHBoxLayout()
        controls.addWidget(self.play_button)
        controls.addWidget(self.current)
        controls.addStretch()
        for text, tip, action in (
            (
                tr("[ Anfang hier", "[ Start here"),
                tr(
                    "Der behaltene Teil beginnt mit dem gezeigten Bild (I)",
                    "The part kept begins with the frame shown (I)",
                ),
                self.start_here,
            ),
            (
                tr("Ende hier ]", "End here ]"),
                tr(
                    "Der behaltene Teil endet mit dem gezeigten Bild (O)",
                    "The part kept ends with the frame shown (O)",
                ),
                self.end_here,
            ),
            (
                tr("Alles behalten", "Keep everything"),
                tr("Das ganze Video behalten", "Keep the whole video"),
                self.whole,
            ),
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.setAutoDefault(False)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the keys stay with the bar
            button.clicked.connect(action)
            controls.addWidget(button)
        self.play_button.setAutoDefault(False)
        self.play_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        hint = QLabel(
            tr(
                "Enden ziehen oder I/O: Anfang und Ende setzen · ←/→: ein Bild, mit Umschalt zehn · "
                "Leertaste: abspielen",
                "Drag the ends or I/O: set start and end · ←/→: one frame, with Shift ten · space bar: play",
            )
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {style.TEXT_SUBTLE};")
        footer = QHBoxLayout()
        footer.addWidget(self.range_label, 1)
        footer.addWidget(dialog_buttons(self, tr("Übernehmen", "Apply")))

        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.bar)
        layout.addLayout(controls)
        layout.addWidget(hint)
        layout.addLayout(footer)

        for key, action in (("I", self.start_here), ("O", self.end_here), ("Space", self.play_button.toggle)):
            QShortcut(QKeySequence(key), self, action)
        self._timer = QTimer(self)
        self._timer.setInterval(round(_TICK * 1000))
        self._timer.timeout.connect(self._advance)
        self._clock = (0.0, 0.0)  # wall time and file time when playing started

        self.bar.moved.connect(self._show_position)
        self.bar.changed.connect(self._show_range)
        self._loader.loaded.connect(self._show_frame)
        self._loader.failed.connect(self._decoding_failed)
        self.seek(self.bar.first)
        self._show_position()
        self._show_range()
        self.bar.setFocus()

    def frame_range(self) -> tuple[int, int] | None:
        """`None` for the whole video."""
        chosen = (self.bar.first, self.bar.end)
        return None if chosen == (0, len(self._times)) else chosen

    def seek(self, index: int) -> None:
        self.bar.set_position(index)

    def start_here(self) -> None:
        """The part starts at the frame shown; an end before it moves to the end of the video."""
        first = min(self.bar.position, len(self._times) - MINIMUM_FRAMES)
        end = self.bar.end if self.bar.end >= first + MINIMUM_FRAMES else len(self._times)
        self.bar.set_range(first, end)

    def end_here(self) -> None:
        """The part ends with the frame shown; a start after it moves to the start of the video."""
        end = max(self.bar.position + 1, MINIMUM_FRAMES)
        self.bar.set_range(self.bar.first if self.bar.first <= end - MINIMUM_FRAMES else 0, end)

    def whole(self) -> None:
        self.bar.set_range(0, len(self._times))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        step = 10 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        target = {
            Qt.Key.Key_Left: self.bar.position - step,
            Qt.Key.Key_Right: self.bar.position + step,
            Qt.Key.Key_Home: self.bar.first,
            Qt.Key.Key_End: self.bar.end - 1,
        }.get(Qt.Key(event.key()))
        if target is None:
            super().keyPressEvent(event)
            return
        self.play_button.setChecked(False)
        self.seek(target)

    def done(self, result: int) -> None:
        self._timer.stop()
        self._loader.close()
        super().done(result)

    def _time(self, index: int) -> str:
        return MeasurementFormatting.time(self._times[index] / self._slow_motion)

    def _show_position(self) -> None:
        index = self.bar.position
        self.current.setText(
            tr(
                f"Bild {index + 1}/{len(self._times)} · {self._time(index)}",
                f"Frame {index + 1}/{len(self._times)} · {self._time(index)}",
            )
        )
        self._loader.request(index)
        self._show_frame()

    def _show_range(self) -> None:
        first, end = self.bar.first, self.bar.end
        if (first, end) == (0, len(self._times)):
            text = tr(f"Ganzes Video: {len(self._times)} Bilder", f"Whole video: {len(self._times)} frames")
        else:
            length = MeasurementFormatting.time((self._stop() - self._times[first]) / self._slow_motion)
            text = tr(
                f"Behalten: {self._time(first)} bis {self._time(end - 1)} · {length} · {end - first} von "
                f"{len(self._times)} Bildern",
                f"Kept: {self._time(first)} to {self._time(end - 1)} · {length} · {end - first} of "
                f"{len(self._times)} frames",
            )
        self.range_label.setText(text)

    def _stop(self) -> float:
        """File time at which the part is over: when the frame after it begins (or would)."""
        end = self.bar.end
        if end < len(self._times):
            return self._times[end]
        return 2 * self._times[-1] - self._times[-2] if end > 1 else self._times[-1]

    def _play(self, playing: bool) -> None:
        set_icon(self.play_button, "pause" if playing else "play", style.ON_ACCENT)
        if not playing:
            self._timer.stop()
            return
        if not self.bar.first <= self.bar.position < self.bar.end - 1:
            self.seek(self.bar.first)
        self._clock = (time.monotonic(), self._times[self.bar.position])
        self._timer.start()

    def _advance(self) -> None:
        """Plays as the file does, from the start of the part again at its end."""
        started, at = self._clock
        file_time = at + time.monotonic() - started
        index = bisect.bisect_right(self._times, file_time + 5e-7) - 1
        if file_time + 5e-7 >= self._stop():
            index = self.bar.first
            self._clock = (time.monotonic(), self._times[index])
        self.seek(index)

    def _decoding_failed(self, error: Exception) -> None:
        if not self._failed:  # once, not for every frame
            self._failed = True
            self.play_button.setChecked(False)
            QMessageBox.warning(
                self, tr("Zuschneiden", "Trim"), report(error, "Previewing the video").message
            )

    def _show_frame(self) -> None:
        if (frame := self._loader.frame(self.bar.position)) is not None:
            self.canvas.show_image(frame.image)
