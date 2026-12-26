"""Calibrating on the review screen: what the automatic calibration found (cones, lane lines), how it
decided, and removing points it found wrongly."""

import functools
import logging
import threading

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sprintsplit.app.review.canvas import VideoCanvas
from sprintsplit.app.review.model import ReviewModel
from sprintsplit.app.support.dialogs import lane_width_box
from sprintsplit.app.support.errors import UserFacingError
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.core.autocalibration import AutoCalibration, CalibrationMethod
from sprintsplit.core.cones import CONE_SPACING
from sprintsplit.core.features import CalibrationFeatures
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.language import Text, tr
from sprintsplit.core.lines import ImageLine

logger = logging.getLogger("sprintsplit.ui")

_HINT = Text(
    "Grün und blau: Hütchenreihen · gelb: Bahnlinien · pink: Querlinien. Klick setzt, Ziehen oder "
    "Pfeiltasten verschieben, Rücktaste löscht.",
    "Green and blue: rows of cones · yellow: lane lines · pink: cross lines. Click to set, drag or arrow "
    "keys to move, Backspace to delete.",
)


_GONE = Vector2(-1e9, -1e9)
"""Where a point behind the camera is put: out of sight, without changing the markers' order."""


def _percent(share: float) -> str:
    return MeasurementFormatting.number(100 * share, 1, "%")


def describe(found: AutoCalibration | None, accuracy: str = "") -> str:
    """How the calibration was found, whether cones and lane lines agree and `ReviewModel.accuracy_note`."""
    if found is None:
        return tr(
            "Noch nicht kalibriert. „Neu erkennen“ sucht Hütchen und Bahnlinien.",
            "Not calibrated yet. “Detect again” looks for cones and lane lines.",
        )
    features = found.features
    cones = len(features.cones.bases) if features.cones else 0
    row = features.cones
    length = 0.0 if row is None else (row.steps[-1] - row.steps[0]) * CONE_SPACING
    metres = "" if row is None else f" ({MeasurementFormatting.compact(length, 1)} m)"
    lines = len(features.lines)
    parts = {
        CalibrationMethod.CONES_AND_LANES: tr(
            f"Kalibriert aus {cones} Hütchen{metres} und den Bahnlinien.",
            f"Calibrated from {cones} cones{metres} and the lane lines.",
        ),
        CalibrationMethod.CONES: tr(
            f"Kalibriert aus {cones} Hütchen{metres} und den Bahnlinien daneben.",
            f"Calibrated from {cones} cones{metres} and the lane lines beside them.",
        ),
        CalibrationMethod.LANES: tr(
            f"Kalibriert aus den Bahnlinien ({lines} Linien gefunden).",
            f"Calibrated from the lane lines ({lines} lines found).",
        ),
        CalibrationMethod.CONE_SCALE: tr(
            f"Nur ein Maßstab aus {cones} Hütchen{metres}, ohne Perspektive: "
            "keine Bahnlinie daneben erkannt.",
            f"Only a scale from {cones} cones{metres}, without perspective: no lane line detected "
            "beside them.",
        ),
        CalibrationMethod.BODY_HEIGHT: tr(
            "Keine brauchbaren Hütchen oder Bahnlinien: Maßstab aus der Körpergröße geschätzt.",
            "No usable cones or lane lines: scale estimated from the body height.",
        ),
        CalibrationMethod.NONE: tr(
            "Nicht kalibriert: keine brauchbaren Hütchen oder Bahnlinien, keine Körpergröße im Profil.",
            "Not calibrated: no usable cones or lane lines, no body height in the profile.",
        ),
    }
    text = [parts[found.method]]
    if found.cone_scale is not None:
        off = _percent(abs(found.cone_scale - 1))
        if found.agree:
            text.append(
                tr(
                    f"Hütchen und Bahnlinien stimmen überein (Abweichung {off}).",
                    f"Cones and lane lines agree (deviation {off}).",
                )
            )
        else:
            used = (
                tr("die Bahnlinien", "the lane lines")
                if found.method is CalibrationMethod.LANES
                else tr("die Hütchen", "the cones")
            )
            text.append(
                tr(
                    f"Hütchen und Bahnlinien widersprechen sich ({off}). Verwendet: {used}.",
                    f"Cones and lane lines contradict each other ({off}). Used: {used}.",
                )
            )
    if found.doubtful_lanes:
        text.append(
            tr(
                "Die Bahnlinien passen nicht zur Größe des Athleten und zählen nicht.",
                "The lane lines do not fit the athlete's height and do not count.",
            )
        )
    if accuracy:
        text.append(accuracy)
    return "\n\n".join(text)


class CalibrationPanel(QWidget):
    """Hidden unless calibrating. Shows the cones and lines found on the canvas. Moving, setting and removing
    them, a new search and the lane width are a draft until "Neu kalibrieren" fits with it."""

    found = Signal(object)
    """`CalibrationFeatures` from looking for cones and lane lines anew, in a thread."""
    lane_width_changed = Signal(float)
    """Metres, entered here: the setting for later analyses too."""

    def __init__(self, model: ReviewModel, canvas: VideoCanvas, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.canvas = canvas
        self.image: tuple[NDArray[np.uint8], int] | None = None
        """The picture on screen and its frame index, to look for cones and lane lines in."""
        self._search: threading.Thread | None = None
        self._closed = False
        self._draft: CalibrationFeatures | None = None
        """Changed cones and lines, not calibrated with yet."""
        self.found.connect(self._found)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.hint = QLabel(str(_HINT))
        self.hint.setObjectName("muted")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.cone_tool = QPushButton(tr("Hütchen Reihe 1", "Cones row 1"))
        self.second_tool = QPushButton(tr("Hütchen Reihe 2", "Cones row 2"))
        self.line_tool = QPushButton(tr("Bahnlinie", "Lane line"))
        self.cross_tool = QPushButton(tr("Querlinie", "Cross line"))
        tools = QButtonGroup(self)
        for button, tip in (
            (
                self.cone_tool,
                tr(
                    "Klick setzt ein Hütchen der ersten Reihe (Abstand 1 m)",
                    "Click to set a cone of the first row (1 m apart)",
                ),
            ),
            (
                self.second_tool,
                tr(
                    "Klick setzt ein Hütchen auf der anderen Linie der Bahn",
                    "Click to set a cone on the other line of the lane",
                ),
            ),
            (
                self.line_tool,
                tr(
                    "Zwei Klicks auf dieselbe Bahnlinie",
                    "Two clicks on the same lane line",
                ),
            ),
            (
                self.cross_tool,
                tr(
                    "Zwei Klicks auf eine Linie quer zur Bahn, etwa die Startlinie",
                    "Two clicks on a line across the lane, such as the start line",
                ),
            ),
        ):
            button.setCheckable(True)
            button.setToolTip(tip)
            tools.addButton(button)
        self.cone_tool.setChecked(True)
        self._line_frame = 0
        """The frame in whose picture the first end of a line half set lies."""
        tools.buttonToggled.connect(lambda *_: self._drop_line_start())
        layout.addWidget(QLabel(tr("Klick setzt:", "A click sets:")))
        for pair in ((self.cone_tool, self.second_tool), (self.line_tool, self.cross_tool)):
            row = QHBoxLayout()
            for button in pair:
                row.addWidget(button, 1)
            layout.addLayout(row)
        self.lane_width = lane_width_box(model.lane_width)
        self.lane_width.setKeyboardTracking(False)
        self.lane_width.setToolTip(
            tr(
                "Von Linienmitte zu Linienmitte; gilt auch für neue Analysen",
                "From line centre to line centre; applies to new analyses too",
            )
        )
        self.lane_width.valueChanged.connect(lambda _: self._show(keep_selection=True))
        width_row = QHBoxLayout()
        width_row.addWidget(QLabel(tr("Bahnbreite:", "Lane width:")))
        width_row.addWidget(self.lane_width, 1)
        layout.addLayout(width_row)
        self.pending = QLabel()
        self.pending.setObjectName("notice")
        self.pending.setWordWrap(True)
        layout.addWidget(self.pending)
        self.apply = QPushButton(tr("Neu &kalibrieren", "Reca&librate"))
        self.apply.setObjectName("primary")
        self.apply.setToolTip(
            tr(
                "Alle Änderungen übernehmen",
                "Apply all changes",
            )
        )
        self.apply.clicked.connect(self._apply)
        self.discard = QPushButton(tr("Änderungen &verwerfen", "Discard chan&ges"))
        self.discard.setObjectName("ghost")
        self.discard.clicked.connect(self._discard)
        layout.addWidget(self.apply)
        layout.addWidget(self.discard)
        self.accuracy = QLabel()
        self.accuracy.setWordWrap(True)
        layout.addWidget(self.accuracy)
        self.detect = QPushButton(tr("&Neu erkennen", "Detect agai&n"))
        self.detect.setToolTip(
            tr(
                "Hütchen und Bahnlinien im gezeigten Bild neu suchen",
                "Look for cones and lane lines again in the frame shown",
            )
        )
        self.detect.clicked.connect(self._detect)
        layout.addWidget(self.detect)
        self.setVisible(False)

    def activate(self, active: bool) -> None:
        self.setVisible(active)
        self.canvas.calibrating = active
        self._show() if active else self._clear()

    def _clear(self) -> None:
        self.canvas.deselect()
        self.canvas.markers, self.canvas.grid = (), ()
        self.canvas.cone_count = self.canvas.second_count = 0
        self.canvas.update()

    @property
    def changed(self) -> bool:
        """Whether there are changes not calibrated with yet."""
        return self._draft is not None or abs(self.lane_width.value() - self.model.lane_width) > 1e-9

    def _show(self, keep_selection: bool = False) -> None:
        """The cones and lines (the draft's, if any) and the plane of the calibration."""
        if not keep_selection:
            self.canvas.deselect()
        features = self._features()
        cones = () if features.cones is None else features.cones.bases
        second = () if features.second_cones is None else features.second_cones.bases
        lines = features.lines
        # Found in one picture; while the camera moves they go along with the ground. What has passed behind
        # the camera stays in the list of markers, far out of sight.
        shown, found_in, model = self._shown_frame, features.frame_index, self.model
        ends = [model.carry_line(line.start, line.end, found_in, shown) or (_GONE, _GONE) for line in lines]
        self.canvas.markers = (
            *(model.carry(p, found_in, shown) or _GONE for p in (*cones, *second)),
            *(p for end in ends for p in end),
        )
        self.canvas.cone_count, self.canvas.second_count = len(cones), len(second)
        self.canvas.cross_lines = frozenset(i for i, line in enumerate(lines) if line in features.cross_lines)
        calibration = self.model.calibration
        # The grid belongs to the calibration in force; with changes pending it would mislead.
        grid = () if calibration is None or self.changed else calibration.grid()
        at = 0 if calibration is None else calibration.frame_index
        self.canvas.grid = tuple(
            line for a, b in grid if (line := model.carry_line(a, b, at, shown)) is not None
        )
        self.accuracy.setText(describe(self.model.auto_calibration, self.model.accuracy_note()))
        changed = self.changed
        few = features.cones is not None and len(features.cones.bases) < 3
        self.pending.setText(
            tr(
                "Änderungen noch nicht übernommen",
                "Changes not applied yet",
            )
            + (
                tr(" Für die Hütchen braucht es mindestens 3.", " At least 3 cones are needed.")
                if few
                else ""
            )
        )
        self.pending.setVisible(changed)
        self.apply.setEnabled(changed)
        self.discard.setEnabled(changed)
        self.canvas.update()

    @property
    def _shown_frame(self) -> int:
        return self.image[1] if self.image is not None else self.model.index

    def _from_shown(self, point: Vector2, features: CalibrationFeatures) -> Vector2 | None:
        """From the picture on screen to the one the points were found in; `None` behind that camera."""
        return self.model.carry(point, self._shown_frame, features.frame_index)

    def follow(self) -> None:
        """Another picture is shown: the points go along with it, also the first end of a line half set."""
        canvas, shown = self.canvas, self._shown_frame
        if canvas.line_start is not None:
            canvas.line_start = self.model.carry(canvas.line_start, self._line_frame, shown)
            self._line_frame = shown
        self._show(keep_selection=True)
        if canvas.marker is not None and canvas.marker < len(canvas.markers):
            point = canvas.markers[canvas.marker]
            width, height = canvas.space.image_width, canvas.space.image_height
            if not (0 <= point.x <= width and 0 <= point.y <= height):
                canvas.marker = None

    def _features(self) -> CalibrationFeatures:
        if self._draft is not None:
            return self._draft
        found = self.model.auto_calibration
        if found is not None:
            return found.features
        index = self.image[1] if self.image is not None else self.model.index
        return CalibrationFeatures(index, None, (), ())

    def _edit(self, features: CalibrationFeatures, keep: Vector2 | None = None) -> None:
        """Takes `features` as the draft and shows it; the marker at `keep` stays selected for the arrows."""
        self._draft = features
        self._show()
        shown = None if keep is None else self.model.carry(keep, features.frame_index, self._shown_frame)
        if shown is not None and shown in self.canvas.markers:
            self.canvas.marker = self.canvas.markers.index(shown)
            self.canvas.update()

    def _apply(self) -> None:
        """Calibrates with the draft and the lane width entered."""
        width, found = self.lane_width.value(), self.model.auto_calibration
        used = self.model.lane_width if found is None else found.lane_width
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.model.edit_calibration(self._features(), width)
        except UserFacingError as e:
            self.accuracy.setText(e.message)
            return
        finally:
            QGuiApplication.restoreOverrideCursor()
        self._draft = None
        if width != used:  # else it is this analysis's own, which may differ from the setting for later ones
            self.lane_width_changed.emit(width)
        self._show()

    def _discard(self) -> None:
        self._draft = None
        self.lane_width.blockSignals(True)
        self.lane_width.setValue(self.model.lane_width)
        self.lane_width.blockSignals(False)
        self._show()

    def use_lane_width(self, width: float) -> None:
        """Set elsewhere (settings): calibrates with it at once, the draft stays a draft."""
        self.model.set_lane_width(width)
        self.lane_width.blockSignals(True)
        self.lane_width.setValue(width)
        self.lane_width.blockSignals(False)
        if self.isVisible():
            self._show()

    def click(self, point: Vector2) -> None:
        """Beside the markers (on screen): a new cone there, or one end of a new lane line."""
        features = self._features()
        if not (self.line_tool.isChecked() or self.cross_tool.isChecked()):
            if (at := self._from_shown(point, features)) is not None:
                self._edit(features.with_cone(None, at, self.second_tool.isChecked()), at)
        elif self.canvas.line_start is None:
            self.canvas.line_start, self._line_frame = point, self._shown_frame
            self.canvas.update()
        else:
            start, self.canvas.line_start = self.canvas.line_start, None
            if (point - start).length > 1:
                self._add_line(start, point)

    def _add_line(self, start: Vector2, end: Vector2) -> None:
        """A lane line between two points on screen."""
        features = self._features()
        a, b = self._from_shown(start, features), self._from_shown(end, features)
        if a is not None and b is not None:
            self._edit(features.with_line(None, ImageLine(a, b), self.cross_tool.isChecked()))

    def _drop_line_start(self) -> None:
        self.canvas.line_start = None
        self.canvas.update()

    def move_marker(self, index: int, point: Vector2) -> None:
        features, count, second = self._features(), self.canvas.cone_count, self.canvas.second_count
        carried = self._from_shown(point, features)
        if carried is None:
            self._show()
            return
        point = carried
        if index < count:
            self._edit(features.with_cone(index, point), point)
            return
        if index < count + second:
            self._edit(features.with_cone(index - count, point, second=True), point)
            return
        count += second
        line = (index - count) // 2
        old = features.lines[line]
        moved = ImageLine(point, old.end) if (index - count) % 2 == 0 else ImageLine(old.start, point)
        self._edit(features.with_line(line, moved), point)

    def empty_menu(self, point: Vector2, where: QPoint) -> None:
        menu = QMenu(self)
        at = self._from_shown(point, self._features())
        if at is not None:
            for number, second in ((1, False), (2, True)):
                menu.addAction(
                    tr(f"Hütchen (Reihe {number}) hier setzen", f"Set a cone (row {number}) here"),
                    functools.partial(self._add_cone, at, second),
                )
        if self.canvas.line_start is None:
            for name, tool in (
                (tr("Bahnlinie", "Lane line"), self.line_tool),
                (tr("Querlinie", "Cross line"), self.cross_tool),
            ):
                menu.addAction(
                    tr(f"{name} hier beginnen", f"Start a {name.lower()} here"),
                    functools.partial(self._begin_line, point, tool),
                )
        else:
            start = self.canvas.line_start
            menu.addAction(
                tr("Linie hier beenden", "End the line here"), lambda: self._add_line(start, point)
            )
        menu.exec(where)
        menu.deleteLater()

    def _add_cone(self, at: Vector2, second: bool) -> None:
        self._edit(self._features().with_cone(None, at, second), at)

    def _begin_line(self, point: Vector2, tool: QPushButton) -> None:
        tool.setChecked(True)
        self.canvas.line_start, self._line_frame = point, self._shown_frame
        self.canvas.update()

    def delete_selected(self) -> bool:
        """Removes the selected cone or line (a line goes with either end); `False` if none is selected."""
        marker = self.canvas.marker
        if marker is None:
            return False
        count, second = self.canvas.cone_count, self.canvas.second_count
        features = self._features()
        if marker < count:
            features = features.without_points([marker], [])
        elif marker < count + second:
            features = features.without_points([], [], [marker - count])
        else:
            features = features.without_points([], [(marker - count - second) // 2])
        self._edit(features)
        return True

    def marker_menu(self, index: int, where: QPoint) -> None:
        self.canvas.marker = index
        self.canvas.update()
        menu = QMenu(self)
        what = (
            tr("Hütchen", "cone")
            if index < self.canvas.cone_count + self.canvas.second_count
            else tr("Linie", "line")
        )
        menu.addAction(tr(f"Punkt löschen ({what})", f"Delete point ({what})"), self.delete_selected)
        menu.exec(where)
        menu.deleteLater()

    def _detect(self) -> None:
        if self.image is None or self._search is not None:
            return
        image, index = self.image
        picture = image.copy()
        self.detect.setEnabled(False)
        self.accuracy.setText(tr("Suche Hütchen und Bahnlinien …", "Looking for cones and lane lines…"))

        def run() -> None:
            features: CalibrationFeatures | None = None
            try:
                features = self.model.find_calibration_features(picture, index)
            except Exception:  # reported as nothing found, so that the button comes back
                logger.exception("Looking for cones and lane lines failed")
            if self._closed:
                return
            try:
                self.found.emit(features)
            except RuntimeError:  # the page went away just now
                logger.debug("Cones and lane lines found after the review was closed", exc_info=True)

        self._search = threading.Thread(target=run, name="calibration-features", daemon=True)
        self._search.start()

    def _found(self, features: CalibrationFeatures | None) -> None:
        self._search = None
        self.detect.setEnabled(True)
        if features is None:
            self.accuracy.setText(
                tr(
                    "Die Suche nach Hütchen und Bahnlinien ist fehlgeschlagen.",
                    "Looking for cones and lane lines failed.",
                )
            )
            return
        self._draft = features
        if self.isVisible():
            self._show()

    def shut_down(self) -> None:
        """A search still running is not waited for: it ends with the app, what it finds is dropped."""
        self._closed = True


def calibration_note(found: AutoCalibration | None) -> str:
    """One sentence for beside the figures when the calibration is doubtful."""
    if found is None or found.calibration is None:
        return ""
    if found.cone_scale is not None and not found.agree:
        off = _percent(abs(found.cone_scale - 1))
        return tr(
            f"Hütchen und Bahnlinien widersprechen sich ({off}): bitte unter „Kalibrieren“ prüfen.",
            f"Cones and lane lines contradict each other ({off}): please check under “Calibrate”.",
        )
    if found.method is CalibrationMethod.CONE_SCALE:
        return tr(
            "Nur Maßstab aus den Hütchen, ohne Perspektive.",
            "Only a scale from the cones, without perspective.",
        )
    return ""
