"""The review screen: widgets around `ReviewModel` and `FrameLoader`."""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from sprintsplit.app.help.texts import explain
from sprintsplit.app.results.report import print_report_with_dialog, save_report_with_dialog
from sprintsplit.app.results.view import Dashboard
from sprintsplit.app.review.calibration_panel import CalibrationPanel, calibration_note
from sprintsplit.app.review.canvas import VideoCanvas
from sprintsplit.app.review.corrections import Corrections
from sprintsplit.app.review.frames import FrameLoader
from sprintsplit.app.review.model import ReviewModel
from sprintsplit.app.review.timeline import TimelineModel, neighbouring_event
from sprintsplit.app.review.timeline_widget import TimelineWidget, describe
from sprintsplit.app.review.transport import Transport
from sprintsplit.app.review.video_dialog import export_video_with_dialogs
from sprintsplit.app.support import style
from sprintsplit.app.support.errors import UserFacingError, report
from sprintsplit.app.support.formatting import MeasurementFormatting, day_text
from sprintsplit.app.support.icons import set_icon
from sprintsplit.app.support.settings import developer_mode
from sprintsplit.app.support.style import Tile, badge, card
from sprintsplit.app.support.texts import ISSUE_TEXTS, JOINT_NAMES, NO_ATHLETE, contact_time_help
from sprintsplit.core.calibration import CalibrationSource
from sprintsplit.core.events import EventKind, EventSet, EventSource, KeyframeEvent
from sprintsplit.core.geometry import Rect2, Vector2
from sprintsplit.core.language import Text, tr
from sprintsplit.core.metrics import EVENT_NAMES
from sprintsplit.core.model import Joint, PoseCandidate, Side
from sprintsplit.core.modes import RUN_NAMES, event_kinds
from sprintsplit.core.quality import QualityIssue
from sprintsplit.pipeline.errors import AnalysisCancelledError
from sprintsplit.pipeline.progress import CancelToken

_FIGURES: tuple[tuple[str, Text, Callable[[float], str]], ...] = (
    ("run.topSpeed", Text("Top Speed", "Top speed"), MeasurementFormatting.speed),
    ("step.velocity", Text("Geschwindigkeit ⌀", "Speed ⌀"), MeasurementFormatting.speed),
    ("step.stepLength", Text("Schrittlänge ⌀", "Step length ⌀"), MeasurementFormatting.distance),
    (
        "step.stepFrequency",
        Text("Schrittfrequenz ⌀", "Step frequency ⌀"),
        lambda v: MeasurementFormatting.number(v, 2, "Hz"),
    ),
    (
        "step.touchdownDistance",
        Text("Aufsetzen vor KSP ⌀", "Touchdown ahead of CoM ⌀"),
        MeasurementFormatting.distance,
    ),
    ("step.contactTime", Text("Kontaktzeit ⌀", "Contact time ⌀"), MeasurementFormatting.time),
)
_TOP_SPEED_HELP = Text(
    "Höchstes Tempo über zwei Schritte",
    "Highest speed over two steps",
)


class ReviewPage(QWidget):
    closed = Signal()

    def __init__(self, model: ReviewModel, loader: FrameLoader, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.loader = loader
        loader.setParent(self)
        self.canvas = VideoCanvas(loader.metadata.upright_width, loader.metadata.upright_height)
        self.canvas.clicked.connect(self._select)
        self.canvas.joint_moved.connect(self._place_joint)
        self.canvas.menu_requested.connect(self._joint_menu)

        topbar, tiles = self._build_topbar(), self._build_tiles()
        panel = self._build_panel(self._build_display(), self._build_tools(), self._build_events())
        player = self._build_player()
        self.dashboard = Dashboard(model)
        self.dashboard.hide()
        self.dashboard.seek_requested.connect(self._seek_result)
        self.results_button.toggled.connect(self._show_results)
        splitter = QSplitter()  # video and results side by side, the user sets the widths
        splitter.setHandleWidth(12)
        splitter.addWidget(player)
        splitter.addWidget(self.dashboard)
        splitter.setChildrenCollapsible(False)
        work = QHBoxLayout()
        work.setSpacing(12)
        work.addWidget(splitter, 1)
        work.addWidget(panel)
        body = QVBoxLayout()
        body.setContentsMargins(16, 14, 16, 16)
        body.setSpacing(12)
        body.addLayout(tiles)
        body.addWidget(self.distance_note)
        body.addLayout(work, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(topbar)
        layout.addLayout(body, 1)
        self._add_shortcuts()
        self._set_focus_policies()

        self._failed = False
        self.shown_index: int | None = None
        """Frame of the image on screen."""
        model.changed.connect(self.refresh)
        loader.loaded.connect(self._show_frame)
        loader.failed.connect(self._decoding_failed)
        self.corrections.changed.connect(self._show_events)
        self.corrections.changed.connect(self.refresh)
        self.corrections.failed.connect(
            lambda text: QMessageBox.warning(self, tr("Korrektur", "Correction"), text)
        )
        self._show_events()
        self.refresh()

    def _build_topbar(self) -> QFrame:
        """Back, whose run it is, results and export."""
        model = self.model
        back = self._button(tr("&Zurück", "&Back"), self.closed.emit)
        back.setObjectName("ghost")
        set_icon(back, "back", style.ACCENT_TEXT, 18)
        back.setToolTip(tr("Zurück zur Übersicht", "Back to the overview"))
        self.results_button = self._button(tr("Er&gebnisse", "Re&sults"), None)
        self.results_button.setCheckable(True)
        self.results_button.setToolTip(
            tr("Tabellen und Winkelverläufe neben dem Video", "Tables and angles over time beside the video")
        )
        export_button = QPushButton("&Export")
        export_menu = QMenu(export_button)
        for text, action in (
            (tr("PDF-Bericht …", "PDF report…"), lambda: self._report(save_report_with_dialog)),
            (tr("Drucken …", "Print…"), lambda: self._report(print_report_with_dialog)),
            (tr("Video …", "Video…"), self._export_video),
            (tr("Rohdaten …", "Raw data…"), self._export),
        ):
            export_menu.addAction(text, action)
        export_button.setMenu(export_menu)
        try:
            athlete, imported = model.subject()
        except UserFacingError:  # logged; the title does without
            athlete, imported = None, None
        name = QLabel(athlete or str(NO_ATHLETE))
        name.setObjectName("title")
        when = (
            ""
            if imported is None
            else tr(
                f" · importiert am {day_text(imported.astimezone())}",
                f" · imported on {day_text(imported.astimezone())}",
            )
        )
        video_name = QLabel(model.video_path.name + when)
        video_name.setObjectName("muted")
        mode = model.result.manifest.mode
        kind = badge(str(RUN_NAMES[mode]) if mode is not None else tr("Keine Art", "No type"))
        topbar = QFrame()
        topbar.setObjectName("topbar")
        bar = QHBoxLayout(topbar)
        bar.setContentsMargins(12, 10, 16, 10)
        bar.setSpacing(12)
        bar.addWidget(back)
        bar.addSpacing(8)
        bar.addWidget(name)
        bar.addWidget(kind, 0, Qt.AlignmentFlag.AlignVCenter)
        bar.addWidget(video_name)
        bar.addStretch()
        bar.addWidget(self.results_button)
        bar.addWidget(export_button)
        return topbar

    def _build_tiles(self) -> QHBoxLayout:
        """The main figures and the note on how far to trust them."""
        self._tiles = [
            Tile(
                str(caption),
                accent=metric.endswith(("topSpeed", "velocity")),
                explanation=str(_TOP_SPEED_HELP) if metric == "run.topSpeed" else "",
            )
            for metric, caption, _ in _FIGURES
        ]
        tiles = QHBoxLayout()
        tiles.setSpacing(12)
        for tile in self._tiles:
            tiles.addWidget(tile)
        self.distance_note = QLabel()
        self.distance_note.setObjectName("notice")
        self.distance_note.setWordWrap(True)
        return tiles

    def _build_display(self) -> QFrame:
        """What is drawn over the video."""
        model = self.model
        display, side = card(8, tr("Anzeige", "Display"))
        for text, attribute in (
            (tr("&Winkel anzeigen", "Show &angles"), "angles"),
            (tr("Körper&schwerpunkt", "Centre of &mass"), "center_of_mass"),
        ):
            box = QCheckBox(text)
            box.setChecked(getattr(model.options, attribute))
            box.toggled.connect(lambda value, a=attribute: self._set_option(a, value))
            side.addWidget(box)
        speed_row = QHBoxLayout()
        self.speed_box = QCheckBox(tr("&Tempo", "S&peed"))
        self.speed_box.setChecked(model.options.speed)
        self.speed_box.toggled.connect(lambda value: self._set_option("speed", value))
        self.speed_unit = QComboBox()
        self.speed_unit.addItems(["m/s", "km/h"])
        self.speed_unit.setCurrentIndex(int(model.options.kilometers_per_hour))
        self.speed_unit.currentIndexChanged.connect(
            lambda index: self._set_option("kilometers_per_hour", bool(index))
        )
        speed_row.addWidget(self.speed_box)
        speed_row.addStretch(1)
        speed_row.addWidget(self.speed_unit)
        side.addLayout(speed_row)
        return display

    def _build_tools(self) -> QFrame:
        """Choosing the athlete and calibrating."""
        model = self.model
        tools, side = card(8, tr("Werkzeuge", "Tools"))
        self.select_button = self._button(
            tr("&Athlet im Bild wählen", "Choose athlete in the p&icture"), None
        )
        self.select_button.setCheckable(True)
        self.select_button.toggled.connect(self._selecting)
        side.addWidget(self.select_button)
        self.calibrate_button = self._button(tr("&Kalibrieren", "&Calibrate"), None)
        self.calibrate_button.setCheckable(True)
        self.calibrate_button.toggled.connect(self._calibrating)
        side.addWidget(self.calibrate_button)
        self.calibration_panel = CalibrationPanel(model, self.canvas)
        self.canvas.marker_menu_requested.connect(self.calibration_panel.marker_menu)
        self.canvas.marker_moved.connect(self.calibration_panel.move_marker)
        side.addWidget(self.calibration_panel)
        return tools

    def _build_events(self) -> QFrame:
        """The selected keyframe, adding one, and for developers the mark as checked."""
        event_card, side = card(8, "Event")
        self.event_label = QLabel()
        self.event_label.setObjectName("muted")
        self.event_label.setWordWrap(True)
        side.addWidget(self.event_label)
        self.add_button = QPushButton(tr("Event &hinzufügen", "A&dd event"))
        self.add_menu = QMenu(self.add_button)
        self.add_menu.aboutToShow.connect(lambda: self._fill_add_menu(self.add_menu, self.model.index))
        self.add_button.setMenu(self.add_menu)
        events = QHBoxLayout()
        events.addWidget(self.add_button, 1)
        revert = self._button(tr("Zurücksetzen", "Reset"), self._revert_all)
        revert.setToolTip(tr("Alle Events zurücksetzen", "Reset all events"))
        events.addWidget(revert)
        side.addLayout(events)
        self.checked_box = QCheckBox(tr("Keyframes &vollständig geprüft", "Keyframes &fully checked"))
        self.checked_box.setToolTip(
            tr(
                "Alle Keyframes stimmen und dienen als Vergleich im Genauigkeitsbericht. Eine spätere "
                "Korrektur entfernt den Haken.",
                "All keyframes are right and serve as a comparison in the accuracy report. A later "
                "correction removes the tick.",
            )
        )
        self.checked_box.clicked.connect(
            lambda checked: self._edit(lambda: self.corrections.set_checked(checked))
        )
        self.checked_label = QLabel()
        self.checked_label.setObjectName("muted")
        self.checked_label.setWordWrap(True)
        self.checking = QWidget(event_card)
        self.checking.setVisible(developer_mode())
        marked = QVBoxLayout(self.checking)
        marked.setContentsMargins(0, 0, 0, 0)
        marked.addWidget(self.checked_box)
        marked.addWidget(self.checked_label)
        side.addWidget(self.checking)
        return event_card

    def _build_panel(self, *cards: QWidget) -> QScrollArea:
        """The cards at the side and the warnings about the recording."""
        self._notes = QLabel()
        self._notes.setObjectName("subheading")
        self._notes.setWordWrap(True)
        content = QWidget()
        column = QVBoxLayout(content)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(12)
        for part in (*cards, self._notes):
            column.addWidget(part)
        column.addStretch()
        panel = QScrollArea()  # calibration and all figures together are taller than a small window
        panel.setWidget(content)
        panel.setWidgetResizable(True)
        panel.setFrameShape(QFrame.Shape.NoFrame)
        panel.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel.setFixedWidth(326)
        return panel

    def _build_player(self) -> QFrame:
        """The video with the angles, the timeline and the buttons below it."""
        model = self.model
        self._transport = buttons = Transport(model, self)
        self.position = QLabel()
        self.position.setObjectName("value")
        controls = QHBoxLayout()
        controls.setSpacing(6)
        for control in (buttons.previous, buttons.play, buttons.following):
            controls.addWidget(control)
        controls.addSpacing(12)
        controls.addWidget(self.position)
        controls.addStretch()
        controls.addWidget(buttons.speed)

        uncertain = model.result.manifest.configuration.events.uncertain_confidence
        self.timeline = TimelineWidget(self._timeline_model(), uncertain)
        self.timeline.seek_requested.connect(self._seek)
        self.timeline.selected.connect(self._event_selected)
        self.timeline.move_requested.connect(self._move)
        self.timeline.menu_requested.connect(self._event_menu)

        player, video = card(8)
        video.setContentsMargins(10, 10, 10, 10)
        self.accuracy = QLabel()
        self.accuracy.setObjectName("muted")
        self.accuracy.setWordWrap(True)
        video.addWidget(self.accuracy)
        video.addWidget(self.canvas, 1)
        self.measurements = QLabel()  # angles of the current frame
        self.measurements.setObjectName("muted")
        self.measurements.setWordWrap(True)
        self.measurements.setAccessibleDescription(
            tr("Winkel im aktuellen Bild", "Angles in the current frame")
        )  # the name is the text
        video.addWidget(self.measurements)
        video.addWidget(self.timeline)
        video.addLayout(controls)
        return player

    def _add_shortcuts(self) -> None:
        model = self.model
        for key, action in (
            # With a joint selected the arrows move it by one image pixel, else Left and Right step frames.
            (Qt.Key.Key_Left, lambda: self._arrow(-1)),
            (Qt.Key.Key_Right, lambda: self._arrow(1)),
            (Qt.Key.Key_Up, lambda: self._vertical_arrow(1)),
            (Qt.Key.Key_Down, lambda: self._vertical_arrow(-1)),
            (Qt.Key.Key_Escape, self._deselect_joint),
            (Qt.Key.Key_Space, model.toggle_play),
            ("Ctrl+Left", lambda: self._jump(-1)),
            ("Ctrl+Right", lambda: self._jump(1)),
            (",", lambda: self._nudge(-1)),
            (".", lambda: self._nudge(1)),
            (Qt.Key.Key_Delete, lambda: self._discard(self.corrections.delete)),
            (Qt.Key.Key_Backspace, lambda: self._discard(self.corrections.delete)),  # Mac keyboards
            ("R", lambda: self._discard(self.corrections.revert)),
            ("Ctrl+Z", lambda: self._history(self.corrections.undo)),
            ("Ctrl+Shift+Z", lambda: self._history(self.corrections.redo)),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)

    def _set_focus_policies(self) -> None:
        """Keys go to the player, not to a clicked button."""
        for widget in self.findChildren(QWidget):
            widget.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # keys go to the player, not to a clicked button
        self.canvas.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.timeline.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        for table in self.dashboard.tables():
            table.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # to copy from
        lane_width = self.calibration_panel.lane_width  # typed into
        for typed in (lane_width, lane_width.lineEdit()):
            typed.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def _show_results(self, shown: bool) -> None:
        self.dashboard.setVisible(shown)
        self.dashboard.refresh()

    def _button(self, text: str, action: object) -> QPushButton:
        button = QPushButton(text)
        if action is not None:
            button.clicked.connect(action)
        return button

    def shut_down(self) -> None:
        """Stops playback and the decoder thread; call before discarding the page."""
        self.canvas.commit()
        self._transport.stop()
        self.calibration_panel.shut_down()
        self.loader.close()

    # --- Updates ----------------------------------------------------------------------------------------

    def refresh(self) -> None:
        model = self.model
        self._transport.refresh()
        self.timeline.set_position(model.index)
        self.dashboard.set_position(model.index)
        self._update_editable()
        time = MeasurementFormatting.time(model.time)
        number = f"{model.index - model.first + 1}/{model.end - model.first}"
        self.position.setText(tr(f"Bild {number} · {time}", f"Frame {number} · {time}"))
        self.measurements.setVisible(model.options.angles)
        calibrated = model.calibration is not None
        hint = (
            tr(
                "Tempo des Körperschwerpunkts im gezeigten Bild; schwankt in jedem Schritt",
                "Speed of the centre of mass in the frame shown; varies within every step",
            )
            if calibrated
            else tr(
                "Geschwindigkeit und Schrittlänge erst nach der Kalibrierung.",
                "Speed and step length only after calibration.",
            )
        )
        self.speed_box.setToolTip(hint)
        self.speed_unit.setEnabled(calibrated)
        self.speed_unit.setToolTip(hint)
        quality = model.result.athlete.quality
        notes = [str(ISSUE_TEXTS[i]) for i in quality.issues]
        self._notes.setText("\n\n".join(notes))
        self._notes.setToolTip(explain(notes))
        self.loader.request(model.index)
        self._show_frame()

    def _show_frame(self) -> None:
        """Shows the newest decoded image; skeleton and angles always belong to that image, even while the
        current frame is still being decoded."""
        frame = self.loader.frame(self.model.index)
        # While decoding, the loader offers an earlier frame, which may lie before the analysed part.
        if frame is not None and frame.index >= self.model.first and frame.index != self.shown_index:
            self.shown_index = frame.index
            self.canvas.show_image(frame.image)
            self.calibration_panel.image = (frame.image, frame.index)
            if self.calibration_panel.isVisible():
                self.calibration_panel.follow()
        if self.shown_index is None:
            return
        self.canvas.go_to(self.shown_index)
        self.canvas.pose = self.model.pose(self.shown_index)
        self.canvas.center_of_mass = self.model.center_of_mass(self.shown_index)
        self.canvas.marks = self.model.marks(self.shown_index)
        values = self.model.angles(self.shown_index)
        text = " · ".join(f"{name} {MeasurementFormatting.angle(value)}" for name, value in values)
        self.measurements.setText(text)
        self.canvas.update()

    def _decoding_failed(self, error: Exception) -> None:
        if not self._failed:  # once per video, not for every frame
            self._failed = True
            self.model.playing = False
            self.refresh()
            QMessageBox.warning(
                self, tr("Wiedergabe", "Playback"), report(error, "Playing the video").message
            )

    def _show_events(self) -> None:
        """Only after a change, not on every frame."""
        self.timeline.set_events(self.corrections.events)
        self.add_button.setEnabled(self.corrections.editable)
        self._show_checked()
        mode = self.model.result.manifest.mode
        for (metric, _, show), tile in zip(_FIGURES, self._tiles, strict=True):
            figure = self.corrections.figures.get(f"{mode}.{metric}")
            tile.set_text(show(figure.mean) if figure else "–")
            tile.setVisible(figure is not None)
        calibration = self.model.calibration
        note = ""
        if mode is not None and calibration is None:
            note = tr(
                "Distanzen und Geschwindigkeiten: Kalibrierung erforderlich.",
                "Distances and speeds: calibration required.",
            )
        elif calibration is not None and calibration.source is CalibrationSource.BODY_HEIGHT:
            note = tr(
                "Distanzen und Geschwindigkeiten sind aus der Körpergröße geschätzt.",
                "Distances and speeds are estimated from the body height.",
            )
        if (
            calibration is not None
            and calibration.camera() is None
            and QualityIssue.CAMERA_MOVES in self.model.result.athlete.quality.issues
        ):
            note = tr(
                f"Unzuverlässig, die Kamera bewegt sich. {note}", f"Unreliable, the camera moves. {note}"
            ).strip()
        if calibration is not None and calibration.path:
            note = tr(
                "Die Kamera schwenkt: Distanzen und Geschwindigkeiten nur neben den Hütchen.",
                "The camera pans: distances and speeds only beside the cones.",
            )
        elif calibration is not None and calibration.fails_panning(self.model.result.detections.camera):
            note = tr(
                "Die Kamera schwenkt: Distanzen und Geschwindigkeiten nur mit zwei Hütchenreihen.",
                "The camera pans: distances and speeds only with two rows of cones.",
            )
        note = " ".join(n for n in (calibration_note(self.model.auto_calibration), note) if n)
        self.distance_note.setText(note)
        self.distance_note.setVisible(bool(note))
        accuracy = self.model.accuracy_note()
        self.accuracy.setText(accuracy)
        self.accuracy.setToolTip(
            contact_time_help(self.model.result.athlete.raw.frame_rate)
            + "\n"
            + tr(
                "Aus Bildrate und Abweichung von der Körpergröße im Profil",
                "From the frame rate and the deviation from the body height in the profile",
            )
        )
        self.accuracy.setVisible(bool(accuracy))
        self._show_event()

    def _show_checked(self) -> None:
        annotation = self.corrections.annotation
        self.checked_box.setEnabled(self.corrections.editable)
        self.checked_box.setChecked(annotation is not None)
        self.checked_label.setVisible(annotation is not None)
        if annotation is None:
            return
        text = tr(f"Geprüft am {day_text(annotation.day)}.", f"Checked on {day_text(annotation.day)}.")

        def frames(events: EventSet) -> list[tuple[str, str, int]]:
            return sorted((e.kind, e.side or "", e.frame_index) for e in events.events)

        if frames(annotation.events) != frames(self.corrections.events):
            text += tr(
                " Die angezeigten Keyframes weichen inzwischen vom geprüften Stand ab.",
                " The keyframes shown now differ from those checked.",
            )
        self.checked_label.setText(text)

    def _show_event(self) -> None:
        if not self.corrections.editable:
            self.event_label.setText(
                tr(
                    "Keyframes gibt es erst nach „Neu berechnen“ in der Bibliothek.",
                    "There are keyframes only after “Recalculate” in the library.",
                )
            )
            return
        event = self.timeline.selection
        self.event_label.setText(
            describe(event) if event else tr("Kein Event ausgewählt.", "No event selected.")
        )

    # --- Events -----------------------------------------------------------------------------------------

    def _event_selected(self, event: KeyframeEvent | None) -> None:
        """Delete, R and the arrows act on what was picked last: an event takes over from a joint."""
        if event is not None and (self.canvas.selected is not None or self.canvas.marker is not None):
            self.canvas.commit()  # may compute the events anew
            self.canvas.deselect()
            if self.timeline.selection is None and event in self.corrections.events.events:
                self.timeline.select(event)
        self._show_event()

    @property
    def corrections(self) -> Corrections:
        return self.model.corrections

    def _seek(self, position: int) -> None:
        self.model.go_to(position)

    def _seek_result(self, position: int) -> None:
        self.timeline.select(None)  # keys must not change an event that is no longer shown
        self._seek(position)

    def _jump(self, direction: int) -> None:
        times = self.timeline.model.times
        time = times[min(self.timeline.position, len(times) - 1)]
        event = neighbouring_event(self.corrections.events, time, direction, self.timeline.selection)
        if event is not None:
            self.timeline.select(event)
            self._seek(event.frame_index)

    def _edit(self, action: Callable[[], object]) -> None:
        try:
            action()
        except UserFacingError as e:
            QMessageBox.warning(self, tr("Korrektur", "Correction"), e.message)

    def _revert_all(self) -> None:
        self._edit(self.corrections.revert_all)

    def _on_selection(self, action: Callable[[KeyframeEvent], object]) -> None:
        if (event := self.timeline.selection) is not None:
            self._edit(lambda: action(event))

    def _move(self, event: KeyframeEvent, position: int) -> None:
        def move() -> None:
            if (moved := self.corrections.move(event, position)) is not None:
                self.timeline.select(moved)
                self._seek(moved.frame_index)

        self._edit(move)

    def _nudge(self, frames: int) -> None:
        if (event := self.timeline.selection) is not None:
            self._move(event, event.frame_index + frames)

    def _add(self, kind: EventKind, side: Side | None, position: int) -> None:
        def add() -> None:
            if (added := self.corrections.add(kind, side, position)) is not None:
                self._seek(added.frame_index)
                self.timeline.select(added)

        self._edit(add)

    def _fill_add_menu(self, menu: QMenu, position: int) -> None:
        menu.clear()
        mode = self.model.result.manifest.mode
        if mode is None:
            return
        for kind in event_kinds(mode):
            if kind in (EventKind.SET_POSITION, EventKind.MOVEMENT_ONSET):  # of the whole body
                choices: tuple[tuple[str, Side | None], ...] = (("", None),)
            else:
                choices = ((tr(" links", " left"), Side.LEFT), (tr(" rechts", " right"), Side.RIGHT))
            for suffix, side in choices:
                action = menu.addAction(str(EVENT_NAMES[kind]) + suffix)
                action.triggered.connect(lambda _, k=kind, s=side: self._add(k, s, position))

    def _event_menu(self, event: KeyframeEvent | None, position: int, where: QPoint) -> None:
        if not self.corrections.editable:
            return
        menu = QMenu(self)
        self._fill_add_menu(menu.addMenu(tr("Event hinzufügen", "Add event")), position)
        if event is not None:
            delete = menu.addAction(tr("Löschen\tEntf", "Delete\tDel"))
            delete.triggered.connect(lambda: self._edit(lambda: self.corrections.delete(event)))
            revert = menu.addAction(tr("Auf Automatik zurücksetzen\tR", "Reset to automatic\tR"))
            revert.setEnabled(event.source is EventSource.MANUAL)
            revert.triggered.connect(lambda: self._edit(lambda: self.corrections.revert(event)))
        menu.addAction(tr("Alle zurücksetzen", "Reset all")).triggered.connect(
            lambda: self._edit(self.corrections.revert_all)
        )
        menu.exec(where)
        menu.deleteLater()

    # --- Joints -----------------------------------------------------------------------------------------

    def _update_editable(self) -> None:
        self.canvas.editable = (
            self.corrections.editable
            and not self.model.playing
            and not self.select_button.isChecked()
            and not self.calibrate_button.isChecked()
        )
        if not self.canvas.editable and self.canvas.selected is not None:
            self.canvas.commit()
            self.canvas.deselect()

    def _place_joint(self, position: int, joint: Joint, point: Vector2 | None) -> None:
        if position < len(self.model.result.athlete.raw):
            self._edit(lambda: self.corrections.set_joint(position, joint, point))
        self.canvas.update()

    def _arrow(self, direction: int) -> None:
        if not self.canvas.nudge(direction, 0):
            self.model.step(direction)

    def _vertical_arrow(self, direction: int) -> None:
        self.canvas.nudge(0, direction)

    def _deselect_joint(self) -> None:
        self.canvas.commit()
        self.canvas.deselect()

    def _discard(self, event_action: Callable[[KeyframeEvent], object]) -> None:
        """Delete and R: for the selected joint its correction, else the selected event."""
        if self.canvas.marker is not None:  # a cone or a lane line found: removed, the event behind it stays
            if event_action == self.corrections.delete:
                self.calibration_panel.delete_selected()
            return
        if (joint := self.canvas.selected) is not None:
            self.canvas.commit()
            self._place_joint(self.canvas.frame, joint, None)
        else:
            self._on_selection(event_action)

    def _history(self, action: Callable[[], None]) -> None:
        self.canvas.commit()
        self._edit(action)

    def _joint_menu(self, point: Vector2, where: QPoint) -> None:
        if self.calibrate_button.isChecked():
            self.calibration_panel.empty_menu(point, where)
            return
        position, selected = self.canvas.frame, self.canvas.selected
        if position >= len(self.model.result.athlete.raw):
            return
        menu = QMenu(self)
        place = menu.addMenu(tr("Gelenk hier setzen", "Place joint here"))
        for joint, name in JOINT_NAMES.items():
            action = place.addAction(str(name))
            action.triggered.connect(lambda _, j=joint: self._place_joint(position, j, point))
        index = self.model.result.athlete.raw.frames[position].index
        placed = self.corrections.pose_overrides.of(index)
        if selected is not None and selected in placed:
            action = menu.addAction(
                tr(
                    f"{JOINT_NAMES[selected]}: Korrektur zurücksetzen",
                    f"{JOINT_NAMES[selected]}: reset correction",
                )
            )
            action.triggered.connect(lambda: self._place_joint(position, selected, None))
        if placed:
            action = menu.addAction(
                tr("Alle Gelenke dieses Bilds zurücksetzen", "Reset all joints of this frame")
            )
            action.triggered.connect(lambda: self._edit(lambda: self.corrections.revert_joints(position)))
        menu.exec(where)
        menu.deleteLater()

    # --- Actions ----------------------------------------------------------------------------------------

    def _set_option(self, attribute: str, value: bool) -> None:
        setattr(self.model.options, attribute, value)
        self.refresh()

    def _selecting(self, active: bool) -> None:
        if active:
            self.calibrate_button.setChecked(False)
        self._update_editable()
        self.canvas.setCursor(Qt.CursorShape.CrossCursor if active else Qt.CursorShape.ArrowCursor)

    # --- Calibration ------------------------------------------------------------------------------------

    def _calibrating(self, active: bool) -> None:
        self.canvas.commit()
        self.canvas.deselect()
        if active:
            self.select_button.setChecked(False)
            if self.model.playing:
                self.model.toggle_play()
        self._update_editable()
        self.canvas.setCursor(Qt.CursorShape.ArrowCursor)
        found = self.model.auto_calibration
        if active and found is not None:  # the points belong to the picture they were found in
            self.model.seek(found.features.frame_index)
        self.calibration_panel.activate(active)

    def _timeline_model(self) -> TimelineModel:
        times = [frame.time for frame in self.model.result.athlete.processed.frames]
        return TimelineModel(times, (self.model.first, self.model.end))

    def _select(self, point: Vector2) -> None:
        if self.calibrate_button.isChecked():
            self.calibration_panel.click(point)
            return
        if not self.select_button.isChecked():
            return
        index = self.shown_index  # the frame that was clicked; playback may move on
        if self.model.playing:
            self.model.toggle_play()
        posed = self.model.other_person_at(point, index) is not None
        unposed = {} if posed else self.model.unposed_person_at(point, index)
        if not posed and not unposed:
            return
        if self.corrections.overrides.corrections or self.corrections.pose_overrides.corrections:
            question = tr(
                "Mit einer anderen Person gehen die Korrekturen verloren. Fortfahren?",
                "Choosing another person discards the corrections. Continue?",
            )
            if (
                QMessageBox.question(self, tr("Athletenwahl", "Choosing the athlete"), question)
                != QMessageBox.StandardButton.Yes
            ):
                return
        try:
            self.model.check_selectable()  # before the poses, which take a while
            poses = self._pose(unposed) if unposed else None
            if unposed and poses is None:
                return  # cancelled
            if self.model.select_athlete(point, index, poses):
                self.select_button.setChecked(False)
                self.timeline.model = self._timeline_model()  # the steps may tell another slow motion
                self.refresh()
        except UserFacingError as e:
            QMessageBox.warning(self, tr("Athletenwahl", "Choosing the athlete"), e.message)

    def _pose(self, boxes: dict[int, Rect2]) -> dict[int, tuple[Rect2, PoseCandidate]] | None:
        """The poses of a person the analysis left without (only possible athletes get them); `None` if the
        user cancelled. Raises `UserFacingError`."""
        progress = QProgressDialog(
            tr("Gelenke dieser Person werden erkannt …", "Detecting this person's joints…"),
            tr("Abbrechen", "Cancel"),
            0,
            100,
            self,
        )
        progress.setWindowTitle(tr("Athletenwahl", "Choosing the athlete"))
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        cancel = CancelToken()
        progress.canceled.connect(cancel.cancel)

        def advance(share: float) -> None:
            progress.setValue(round(100 * share))
            QApplication.processEvents()  # shows the progress and takes the cancelling

        try:
            poses = self.model.pose_person(boxes, advance, cancel)
        except AnalysisCancelledError:
            return None
        finally:
            progress.canceled.disconnect()
            progress.close()
            progress.deleteLater()
        return {f: (boxes[f], pose) for f, pose in poses.items()}

    def _export_video(self) -> None:
        self.model.playing = False
        self.refresh()
        export_video_with_dialogs(self.window(), self.model)

    def _report(self, action: Callable[[QWidget, ReviewModel], None]) -> None:
        self.model.playing = False
        self.canvas.commit()
        self.refresh()
        action(self.window(), self.model)

    def _export(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, tr("Zielordner für die Rohdaten", "Target folder for the raw data")
        )
        if not folder:
            return
        # Into its own subfolder, so that nothing in the chosen folder is overwritten.
        target = Path(folder) / tr(
            f"rohdaten-{self.model.analysis_id[:8]}", f"raw-data-{self.model.analysis_id[:8]}"
        )
        try:
            self.model.export_raw(target)
        except UserFacingError as e:
            QMessageBox.warning(self, "Export", e.message)
            return
        QMessageBox.information(self, "Export", tr(f"Gespeichert in {target}", f"Saved in {target}"))
