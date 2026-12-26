"""The window comparing two analyses: both videos with their overlays, running together from a chosen
keyframe, and the differences of the key figures."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sprintsplit.app.history.compare_model import Keyframe, differences, keyframes, matching_frame
from sprintsplit.app.results.model import length_doubt
from sprintsplit.app.review.canvas import VideoCanvas
from sprintsplit.app.review.frames import FrameLoader
from sprintsplit.app.review.model import ReviewModel
from sprintsplit.app.review.transport import Transport
from sprintsplit.app.support.errors import report
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.core.events import EventKind
from sprintsplit.core.language import tr
from sprintsplit.core.modes import RunMode

_PREFERRED = (EventKind.FRONT_BLOCK_EXIT, EventKind.TOUCHDOWN)


class _Video(QWidget):
    """One of the two: its title, picture and position."""

    def __init__(self, title: str, model: ReviewModel, loader: FrameLoader) -> None:
        super().__init__()
        self.model, self.loader = model, loader
        loader.setParent(self)
        self.canvas = VideoCanvas(loader.metadata.upright_width, loader.metadata.upright_height)
        self.canvas.setAccessibleName(title)
        self.position = QLabel()
        layout = QVBoxLayout(self)
        name = QLabel(title)
        name.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(name)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.position)
        self.shown: int | None = None
        loader.loaded.connect(self.show_frame)
        self.failed = False

    def refresh(self) -> None:
        self.loader.request(self.model.index)
        model = self.model
        number = f"{model.index - model.first + 1}/{model.end - model.first}"
        unreadable = (
            tr(" · Das Video lässt sich nicht lesen.", " · The video cannot be read.") if self.failed else ""
        )
        self.position.setText(
            tr(
                f"Bild {number} · {MeasurementFormatting.time(model.time)}{unreadable}",
                f"Frame {number} · {MeasurementFormatting.time(model.time)}{unreadable}",
            )
        )
        self.show_frame()

    def show_frame(self) -> None:
        frame = self.loader.frame(self.model.index)
        if frame is not None and frame.index >= self.model.first and frame.index != self.shown:
            self.shown = frame.index
            self.canvas.show_image(frame.image)
        if self.shown is None:
            return
        self.canvas.pose = self.model.pose(self.shown)
        self.canvas.center_of_mass = self.model.center_of_mass(self.shown)
        self.canvas.marks = self.model.marks(self.shown)
        self.canvas.update()


class CompareWindow(QWidget):
    """Video A leads; B follows it in real time from the chosen keyframe."""

    def __init__(
        self,
        first: tuple[str, ReviewModel, FrameLoader],
        second: tuple[str, ReviewModel, FrameLoader],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(tr("Vergleich", "Comparison"))
        self.resize(1200, 800)
        self.first, self.second = _Video(f"A: {first[0]}", *first[1:]), _Video(f"B: {second[0]}", *second[1:])
        a, b = self.first.model, self.second.model
        by_side = all(m.result.manifest.mode is RunMode.TOP_SPEED for m in (a, b))
        self._keys = keyframes(a.corrections.events, by_side), keyframes(b.corrections.events, by_side)

        self.keyframe = QComboBox()
        self.keyframe.setAccessibleName(tr("Synchron am Keyframe", "In sync at the keyframe"))
        common = [key for key in self._keys[0] if key in self._keys[1]]
        for key in common:
            self.keyframe.addItem(key.label, key)
        preferred = next((i for kind in _PREFERRED for i, k in enumerate(common) if k.kind is kind), 0)
        self.keyframe.setCurrentIndex(preferred if common else -1)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(a.first, a.end - 1)
        self.slider.setAccessibleName(tr("Position im Video A", "Position in video A"))
        self.slider.valueChanged.connect(self._seek)
        self._transport = player = Transport(a, self)
        stacked = QCheckBox(tr("&Untereinander", "&One above the other"))
        self.separate = QCheckBox(tr("B in eigenem &Fenster", "B in its own &window"))

        self.videos = QSplitter()
        self.videos.addWidget(self.first)
        self.videos.addWidget(self.second)
        self.videos.setChildrenCollapsible(False)
        stacked.toggled.connect(
            lambda on: self.videos.setOrientation(
                Qt.Orientation.Vertical if on else Qt.Orientation.Horizontal
            )
        )
        self.separate.toggled.connect(self._separate)

        controls = QHBoxLayout()
        for control in (player.previous, player.play, player.following, player.speed):
            controls.addWidget(control)
        controls.addWidget(QLabel(tr("Synchron bei", "In sync at")))
        controls.addWidget(self.keyframe)
        jump = QPushButton(tr("&Zum Keyframe", "&Go to keyframe"))
        jump.clicked.connect(self._to_keyframe)
        controls.addWidget(jump)
        controls.addWidget(stacked)
        controls.addWidget(self.separate)
        controls.addStretch()

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.table = self._table()

        layout = QVBoxLayout(self)
        layout.addWidget(self.videos, 3)
        layout.addWidget(self.slider)
        layout.addLayout(controls)
        layout.addWidget(self.note)
        layout.addWidget(self.table, 2)

        self._separate_keys: list[QShortcut] = []
        for shortcut, action in (
            (Qt.Key.Key_Left, lambda: a.step(-1)),
            (Qt.Key.Key_Right, lambda: a.step(1)),
            (Qt.Key.Key_Space, a.toggle_play),
        ):
            QShortcut(QKeySequence(shortcut), self).activated.connect(action)
            # The same keys while B is a window of its own; within this one they would be ambiguous.
            again = QShortcut(QKeySequence(shortcut), self.second)
            again.activated.connect(action)
            again.setEnabled(False)
            self._separate_keys.append(again)
        for widget in self.findChildren(QWidget):
            widget.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # keys go to the window, not to a clicked button
        self.table.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # to copy from

        a.changed.connect(self.refresh)
        for video in (self.first, self.second):
            video.loader.failed.connect(lambda error, v=video: self._decoding_failed(v, error))
        self.keyframe.currentIndexChanged.connect(lambda _: self._to_keyframe())
        self._to_keyframe()

    def _table(self) -> QTableWidget:
        a, b = self.first.model, self.second.model
        doubt = any(length_doubt(m.result.athlete.quality, m.calibration) for m in (a, b))
        rows = differences(
            a.corrections.values, a.corrections.events, b.corrections.values, b.corrections.events, doubt
        )
        table = QTableWidget(len(rows), 4)
        table.setHorizontalHeaderLabels([tr("Kennzahl", "Metric"), "A", "B", "B – A"])
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.verticalHeader().hide()
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                table.setItem(r, c, QTableWidgetItem(text))
        table.resizeColumnsToContents()
        notes = []
        if not self._keys[0].keys() & self._keys[1].keys():
            notes.append(
                tr(
                    "Kein gemeinsamer Keyframe: B läuft nicht mit.",
                    "No keyframe in common: B does not play along.",
                )
            )
        if doubt:
            notes.append(
                tr(
                    "Längen und Geschwindigkeiten sind nicht bei beiden verlässlich und fehlen.",
                    "Lengths and speeds are not reliable in both and are left out.",
                )
            )
        if not rows:
            notes.append(
                tr(
                    "Keine Kennzahl wurde in beiden Analysen gemessen.",
                    "No metric was measured in both analyses.",
                )
            )
        self.note.setText(" ".join(notes))
        self.note.setVisible(bool(notes))
        return table

    def _decoding_failed(self, video: _Video, error: Exception) -> None:
        if not video.failed:  # once per video, not for every frame
            video.failed = True
            self.first.model.playing = False
            self.refresh()
            QMessageBox.warning(
                self, tr("Wiedergabe", "Playback"), report(error, "Playing a compared video").message
            )

    # --- Position ---------------------------------------------------------------------------------------

    def _anchors(self) -> tuple[int, int] | None:
        key: Keyframe | None = self.keyframe.currentData()
        return None if key is None else (self._keys[0][key], self._keys[1][key])

    def _seek(self, index: int) -> None:
        a = self.first.model
        if index != a.index:
            a.go_to(index)

    def _to_keyframe(self) -> None:
        a = self.first.model
        anchors = self._anchors()
        a.go_to(a.index if anchors is None else anchors[0])

    def refresh(self) -> None:
        a, b = self.first.model, self.second.model
        self._transport.refresh()
        self.slider.blockSignals(True)
        self.slider.setValue(a.index)
        self.slider.blockSignals(False)
        if anchors := self._anchors():
            b.seek(matching_frame(a.clock, anchors[0], a.index, b.clock, anchors[1]))
        self.first.refresh()
        self.second.refresh()

    # --- Windows ----------------------------------------------------------------------------------------

    def _separate(self, on: bool) -> None:
        """B in a window of its own, e.g. for a second screen; closing it brings it back."""
        for shortcut in self._separate_keys:
            shortcut.setEnabled(on)
        if on:
            self.second.setParent(self, Qt.WindowType.Window)
            self.second.setWindowTitle(tr("Vergleich – B", "Comparison – B"))
            self.second.resize(self.first.size())
            self.second.installEventFilter(self)
            self.second.show()
        else:
            self.second.removeEventFilter(self)
            self.videos.addWidget(self.second)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802, Qt
        if watched is self.second and event.type() == QEvent.Type.Close:
            event.ignore()
            QTimer.singleShot(0, self, lambda: self.separate.setChecked(False))
            return True
        return super().eventFilter(watched, event)

    def shut_down(self) -> None:
        """Stops playback and both decoder threads; safe to call twice."""
        self._transport.stop()
        self.first.loader.close()
        self.second.loader.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.shut_down()
        super().closeEvent(event)
