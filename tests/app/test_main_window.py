import re
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QFileDialog,
    QMessageBox,
    QProgressDialog,
    QWidget,
)
from pytestqt.qtbot import QtBot

from sprintsplit.app.help.texts import ISSUE_HELP, metrics_html
from sprintsplit.app.library.dialogs import ImportDialog
from sprintsplit.app.library.model import LibraryModel
from sprintsplit.app.library.trim import TrimDialog
from sprintsplit.app.library.view import ExportKind
from sprintsplit.app.main_window import MainWindow
from sprintsplit.app.results.report import write_pdf
from sprintsplit.app.review.model import ReviewModel
from sprintsplit.app.review.video_export import VideoOptions
from sprintsplit.app.support.models import offer_model_download
from sprintsplit.app.support.settings import AppSettings, stored_settings
from sprintsplit.core.cones import ConeRow
from sprintsplit.core.events import EventKind
from sprintsplit.core.features import CalibrationFeatures
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.kinematics import Sex
from sprintsplit.core.language import Language, language
from sprintsplit.core.lines import ImageLine
from sprintsplit.core.metrics import METRICS
from sprintsplit.core.model import Joint, Side
from sprintsplit.core.quality import QualityIssue
from sprintsplit.storage.library import AnalysisMode, AnalysisStatus
from tests.app.test_airdrop import choose_run_type
from tests.app.test_library import video

type MakeModel = Callable[..., LibraryModel]


def open_window(qtbot: QtBot, tmp_path: Path, model: LibraryModel) -> MainWindow:
    settings = AppSettings(QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat))
    window = MainWindow(model, settings)
    qtbot.addWidget(window)
    window.show()
    return window


def analyse(
    qtbot: QtBot, model: LibraryModel, path: Path, frames: dict[Path, tuple[int, int]] | None = None
) -> str:
    [analysis_id] = model.import_videos([path], None, AnalysisMode.AUTOMATIC, 1, frames)
    model.queue.enqueue(analysis_id)
    qtbot.waitUntil(lambda: not model.queue.busy)
    assert model.library.analysis(analysis_id).status is AnalysisStatus.READY
    return analysis_id


def drag(widget: QWidget, start: QPoint, end: QPoint) -> None:
    QTest.mousePress(widget, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(widget, end)
    QTest.mouseRelease(widget, Qt.MouseButton.LeftButton, pos=end)


def test_library_imports_analyses_exports_and_changes_the_language(
    qtbot: QtBot, tmp_path: Path, make_model: MakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The settings from before the app was renamed are taken over once.
    def ini(name: str, _: str) -> QSettings:
        return QSettings(str(tmp_path / f"{name}.ini"), QSettings.Format.IniFormat)

    with monkeypatch.context() as patched:
        patched.setattr("sprintsplit.app.support.settings.QSettings", ini)
        AppSettings(ini("TrackAnalysis", "")).language = Language.ENGLISH
        assert AppSettings(stored_settings()).language is Language.ENGLISH
        AppSettings(stored_settings()).language = Language.GERMAN
        assert AppSettings(stored_settings()).language is Language.GERMAN

    model = make_model()
    window = open_window(qtbot, tmp_path, model)
    sessions = window.sessions_view
    assert sessions.welcome.isVisible()
    # Help: every warning and every figure is explained.
    assert set(ISSUE_HELP) == set(QualityIssue)
    assert all(str(d.description) in metrics_html() for d in METRICS.values())

    # Missing models: asked, loaded in the background, and nothing happens when they are there.
    asked: list[str] = []
    loaded: list[object] = []

    def agree(*arguments: object) -> QMessageBox.StandardButton:
        asked.append(str(arguments[1]))
        return QMessageBox.StandardButton.Yes

    with monkeypatch.context() as patched:
        patched.setattr(QMessageBox, "question", agree)
        patched.setattr("sprintsplit.app.support.models.missing_models", lambda: not loaded)
        patched.setattr("sprintsplit.app.support.models.download_models", loaded.append)
        offer_model_download(window)
        offer_model_download(window)
    assert (len(asked), len(loaded)) == (1, 1)

    # Session → athlete → "Aufnahme hinzufügen" → "Blockstart": imports for that athlete into that session.
    athlete_id = model.save_athlete(None, "Mia", Sex.FEMALE, "170", "", None)
    session_id = model.save_session(None, "Training", date(2026, 12, 6))
    model.add_session_athletes(session_id, [athlete_id])
    place = sessions.cards.visualItemRect(sessions.cards.item(0)).center()
    QTest.mouseClick(sessions.cards.viewport(), Qt.MouseButton.LeftButton, pos=place)
    assert sessions.is_open()
    assert window.back_button.isVisible()
    clip = video(tmp_path, "start.mp4")
    with monkeypatch.context() as patched:
        patched.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: ([str(clip)], ""))
        patched.setattr(ImportDialog, "exec", lambda self: ImportDialog.DialogCode.Accepted)
        choose_run_type(patched, AnalysisMode.BLOCK_START)
        sessions.import_button.click()  # "Alle" is chosen: assigned later, from the menu
        sessions.library_view.table.selectRow(0)
        sessions.library_view.assign_menu.aboutToShow.emit()
        sessions.library_view.assign_menu.actions()[0].trigger()
        sessions.athletes.setCurrentRow(1)
        sessions.import_button.click()
    records = model.analyses()
    assert {(r.session_id, r.athlete_id, r.mode, r.status) for r in records} == {
        (session_id, athlete_id, AnalysisMode.BLOCK_START, AnalysisStatus.PENDING)
    }
    model.delete([records[1].id])
    sessions.library_view.start_all_button.click()
    assert window.activity.accessibleName().startswith("start.mp4")
    ready = records[0].id
    qtbot.waitUntil(lambda: model.library.analysis(ready).status is AnalysisStatus.READY)
    qtbot.waitUntil(window.activity.isHidden)

    # Reports and videos of several analyses go into one folder, without replacing a file there. Whatever
    # goes wrong with one run, the others are written and the user is told.
    folder, told = tmp_path / "several", list[str]()
    folder.mkdir()
    waiting = model.import_videos([video(tmp_path, "new.mp4")], None, AnalysisMode.AUTOMATIC, 1)[0]
    problems = iter((None, IndexError("broken"), None))

    def write(model: ReviewModel, target: Path) -> None:
        if error := next(problems):
            raise error
        write_pdf(model, target)

    with monkeypatch.context() as patched:
        patched.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(folder))
        for kind in ("information", "warning"):
            patched.setattr(QMessageBox, kind, lambda *a: told.append(str(a[2])))
        patched.setattr("sprintsplit.app.review.batch.ask_options", lambda _: VideoOptions())
        patched.setattr("sprintsplit.app.review.batch.write_pdf", write)
        window.export_runs(ExportKind.REPORT, [ready, ready, ready])
        window.export_runs(ExportKind.VIDEO, [ready, ready, waiting])
        qtbot.waitUntil(lambda: len(told) == 2)
    assert "start.mp4: Ein unerwarteter Fehler" in told[0]
    assert "new.mp4: Noch nicht fertig" in told[1]
    names = {"start-bericht.pdf", "start-bericht (2).pdf", "start-analyse.mp4", "start-analyse (2).mp4"}
    assert {f.name for f in folder.iterdir()} == names
    qtbot.waitUntil(lambda: not window.findChildren(QProgressDialog))

    # In English at once, on the page it was, with no German text left; an export keeps its language.
    window.nav.buttons()[1].click()
    window.athletes_view.open_athlete(athlete_id)
    window.settings.language = Language.ENGLISH
    model.exporting = True
    window._use_language()
    assert language() is Language.GERMAN
    with monkeypatch.context() as patched:
        patched.setattr(QMessageBox, "warning", lambda *a: told.append(str(a[2])))
        model.exported.emit([], ["x.mov: broken"])
    assert told[2:] == ["Nichts exportiert.\n\nNicht exportiert:\nx.mov: broken"]
    assert language() is Language.ENGLISH
    assert window.pages.currentWidget() is window.athletes_view
    assert window.athletes_view.opened() == athlete_id
    window._help(0)
    central = window.centralWidget()
    assert central is not None
    assert window.help is not None
    widgets = (*central.findChildren(QWidget), *window.help.findChildren(QWidget))
    texts = [str(w.property(p) or "") for w in widgets for p in ("text", "plainText", "toolTip")]
    assert any("Best VMax" in text for text in texts)
    assert not [text for text in texts if re.search("[äöüÄÖÜß„]", text)]
    window.help.close()


def test_review_window_corrects_calibrates_and_compares(
    qtbot: QtBot, tmp_path: Path, make_model: MakeModel
) -> None:
    model = make_model()
    window = open_window(qtbot, tmp_path, model)
    first_id = analyse(qtbot, model, video(tmp_path))
    window.open_review(first_id)
    review = window.review
    assert review is not None
    canvas, timeline, corrections = review.canvas, review.timeline, review.corrections
    left = Qt.MouseButton.LeftButton
    qtbot.waitUntil(lambda: canvas._image is not None)
    # A click on a marker jumps to its frame; dragging it moves the event, Delete removes it.
    added = corrections.add(EventKind.TOUCHDOWN, Side.LEFT, 10)
    assert added is not None
    marker = timeline.marker_point(added).toPoint()
    QTest.mouseClick(timeline, left, pos=marker)
    assert (review.model.index, timeline.selection) == (10, added)
    drag(timeline, marker, QPoint(round(timeline.x_of(20 / 60)), marker.y()))
    assert [e.frame_index for e in corrections.events.events] == [20]
    QTest.keyClick(timeline, Qt.Key.Key_Delete)
    assert corrections.events.events == ()

    # Dragging a joint and moving it with the arrow keys places it; Delete gives it back.
    qtbot.waitUntil(lambda: canvas.pose is not None and review.shown_index == review.model.index)
    assert canvas.pose is not None
    neck = canvas.pose.position(Joint.NECK)
    assert neck is not None
    grab = QPoint(*(round(v) for v in canvas.current_space().to_view(neck)))
    drag(canvas, grab, grab + QPoint(30, 0))
    [placed] = corrections.pose_overrides.corrections
    assert placed.joint is Joint.NECK
    assert placed.position.x <= canvas.space.image_width  # none beyond the picture, where it was dropped
    QTest.keyClick(timeline, Qt.Key.Key_Down)
    canvas.commit()  # without waiting for the idle timer
    assert corrections.pose_overrides.corrections[0].position.y == placed.position.y - 1
    QTest.keyClick(timeline, Qt.Key.Key_Delete)
    assert not corrections.pose_overrides.corrections

    # Calibrating shows the cones and lines found. Changes are a draft until "Neu kalibrieren".
    row = ConeRow(tuple(Vector2(10 + 20 * i, 20) for i in range(4)), (0, 1, 2, 3))
    lane = ImageLine(Vector2(0, 5), Vector2(80, 5))
    features = CalibrationFeatures(review.model.index, row, (lane,), ())
    review.model.recalibrate(features, review.model.lane_width)
    kept = corrections.add(EventKind.TOUCHDOWN, Side.LEFT, review.model.index)
    review.calibrate_button.click()
    panel, before = review.calibration_panel, review.model.calibration
    assert before is not None
    assert before.distance(row.bases[0], row.bases[-1]) == pytest.approx(3)  # a scale from the cones
    assert canvas.markers == (*row.bases, lane.start, lane.end)
    assert "4 Hütchen" in panel.accuracy.text()

    def click(point: Vector2) -> None:
        QTest.mouseClick(canvas, left, pos=QPoint(*map(round, canvas.current_space().to_view(point))))

    click(row.bases[-1])
    QTest.keyClick(timeline, Qt.Key.Key_Delete)  # the cone, not the event behind it
    assert corrections.events.of() == [kept]
    click(row.bases[0])
    QTest.keyClick(timeline, Qt.Key.Key_Right)
    canvas.commit()
    moved = Vector2(row.bases[0].x + 1, row.bases[0].y)
    assert canvas.markers[:3] == (moved, *row.bases[1:3])
    panel.second_tool.click()
    click(Vector2(40, 40))
    assert (canvas.cone_count, canvas.second_count) == (3, 1)
    click(canvas.markers[3])
    QTest.keyClick(timeline, Qt.Key.Key_Delete)
    panel.line_tool.click()
    for line_end in (Vector2(5, 30), Vector2(75, 30)):
        click(line_end)
    panel.lane_width.setValue(1.3)
    assert review.model.calibration == before
    panel.apply.click()
    assert not panel.apply.isEnabled()
    after, automatic = review.model.calibration, review.model.auto_calibration
    assert after is not None
    assert automatic is not None
    assert automatic.features.cones is not None
    assert automatic.features.cones.bases == (moved, *row.bases[1:3])
    assert after.distance(moved, row.bases[2]) == pytest.approx(2, abs=0.05)
    assert automatic.features.edited  # a new analysis keeps the changes
    drawn = automatic.features.lines[-1]
    assert drawn.end.distance_to(drawn.start) == pytest.approx(70, abs=1)
    assert automatic.lane_width == window.settings.lane_width == pytest.approx(1.3)  # also for later ones
    window.close_review()

    # Trimming before the import: only the part, a copy of its own, is analysed and shown; the file stays.
    other = video(tmp_path, "other.mp4")
    content, dialog = other.read_bytes(), TrimDialog(other, None, 1)
    dialog.seek(5)
    dialog.start_here()
    dialog.seek(24)
    dialog.end_here()
    chosen = dialog.frame_range()
    assert chosen == (5, 25)
    dialog.accept()
    second_id = analyse(qtbot, model, other, {other: chosen})
    record = model.library.analysis(second_id)
    assert record.video_path.parent == model.repository.directory(second_id)
    assert other.read_bytes() == content
    window.open_review(second_id)
    trimmed = window.review
    assert trimmed is not None
    assert trimmed.position.text().startswith("Bild 1/20")
    assert trimmed.corrections.add(EventKind.TOUCHDOWN, Side.LEFT, 14) is not None
    window.close_review()

    # Comparing two analyses: B follows A from a keyframe both have.
    comparison = window.open_comparison(first_id, second_id)
    assert comparison is not None
    a, b = comparison.first.model, comparison.second.model
    assert (a.index, b.index) == (20, 14)
    comparison.slider.setValue(23)
    assert (a.index, b.index) == (23, 17)
    comparison.close()
