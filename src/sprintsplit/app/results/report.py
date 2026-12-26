"""The results on one page A4 across, to save as PDF or to print."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from PySide6.QtCore import QIODevice, QMarginsF, QRectF, QSaveFile, Qt
from PySide6.QtGui import (
    QPagedPaintDevice,
    QPageLayout,
    QPageSize,
    QPainter,
    QPdfWriter,
)
from PySide6.QtPrintSupport import QPrintDialog, QPrinter
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox, QWidget

from sprintsplit.app.results.page import HEIGHT, WIDTH
from sprintsplit.app.results.sheet import paint_sheet
from sprintsplit.app.review.model import OverlayOptions, ReviewModel
from sprintsplit.app.support.dialogs import ask_target
from sprintsplit.app.support.errors import UserFacingError, report
from sprintsplit.core.language import tr
from sprintsplit.video.errors import VideoError

logger = logging.getLogger("sprintsplit.ui")


def _set_up(device: QPagedPaintDevice) -> None:
    device.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    device.setPageMargins(QMarginsF(0, 0, 0, 0))
    device.setPageOrientation(QPageLayout.Orientation.Landscape)


def _sheet_on(width: float, height: float) -> QRectF:
    """The sheet as large as it fits on a page, in the middle: the print dialog may have chosen another paper.
    Up to 1 % out of proportion, so that the rounded size of A4 leaves no white edge."""
    scale = min(width / WIDTH, height / HEIGHT)
    size = min(width, WIDTH * scale * 1.01), min(height, HEIGHT * scale * 1.01)
    return QRectF((width - size[0]) / 2, (height - size[1]) / 2, *size)


def _render(model: ReviewModel, device: QPagedPaintDevice) -> None:
    """One page A4 across. Raises `UserFacingError`."""
    painter = QPainter()
    if not painter.begin(device):
        raise UserFacingError(
            tr("Der Bericht konnte nicht angelegt werden.", "The report could not be created.")
        )
    # Always with the angles, whatever is switched off in the review.
    options, model.options = model.options, OverlayOptions()
    try:
        paint_sheet(model, painter, _sheet_on(device.width(), device.height()))
    except VideoError as e:
        raise report(e, f"Reading the keyframes of {model.video_path}") from e
    finally:
        model.options = options
        painter.end()


def report_name(model: ReviewModel) -> str:
    return tr(f"{model.video_path.stem}-bericht.pdf", f"{model.video_path.stem}-report.pdf")


def write_pdf(model: ReviewModel, target: Path) -> None:
    """Raises `UserFacingError`; the target is only replaced on success."""
    file = QSaveFile(str(target))
    failed = UserFacingError(
        tr(
            f"Der Bericht konnte nicht gespeichert werden: {target}",
            f"The report could not be saved: {target}",
        )
    )
    if not file.open(QIODevice.OpenModeFlag.WriteOnly):
        raise report(failed, f"Writing {target}: {file.errorString()}")
    writer = QPdfWriter(file)
    writer.setTitle(tr("SprintSplit – Ergebnisbericht", "SprintSplit – Report"))
    _set_up(writer)
    _render(model, writer)
    if not file.commit():
        raise report(failed, f"Writing {target}: {file.errorString()}")


def print_report(model: ReviewModel, printer: QPrinter) -> None:
    """Raises `UserFacingError`."""
    _render(model, printer)
    if printer.printerState() == QPrinter.PrinterState.Error:
        failed = UserFacingError(
            tr("Der Bericht konnte nicht gedruckt werden.", "The report could not be printed.")
        )
        raise report(failed, f"Printing on {printer.printerName() or printer.outputFileName()}")


def save_report_with_dialog(window: QWidget, model: ReviewModel) -> None:
    try:
        folder = model.report_folder()
    except UserFacingError as e:
        QMessageBox.warning(window, tr("Bericht", "Report"), e.message)
        return
    try:
        folder.mkdir(parents=True, exist_ok=True)  # the file dialog only opens in a folder that exists
    except OSError:
        logger.exception("Could not create %s", folder)
    try:
        _save_report(window, model, folder)
    finally:
        for empty in (folder, folder.parent):  # saved elsewhere or not at all
            with suppress(OSError):  # not empty
                empty.rmdir()


def _save_report(window: QWidget, model: ReviewModel, folder: Path) -> None:
    target = ask_target(
        window,
        tr("Bericht speichern", "Save report"),
        tr("Bericht", "Report"),
        folder / report_name(model),
        "PDF",
    )
    if target is not None and _busy(window, lambda: write_pdf(model, target)):
        QMessageBox.information(
            window, tr("Bericht", "Report"), tr(f"Gespeichert in {target}", f"Saved in {target}")
        )


def print_report_with_dialog(window: QWidget, model: ReviewModel) -> None:
    printer = QPrinter(QPrinter.PrinterMode.HighResolution)
    _set_up(printer)
    dialog = QPrintDialog(printer, window)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        _busy(window, lambda: print_report(model, printer))
    dialog.deleteLater()


def _busy(window: QWidget, action: Callable[[], None]) -> bool:
    """shortcut: the few keyframes are decoded in the UI thread behind a wait cursor; move it to a thread
    like the video export if it ever takes noticeably long."""
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        action()
    except UserFacingError as e:
        message = e.message
    else:
        return True
    finally:
        QApplication.restoreOverrideCursor()
    QMessageBox.warning(window, tr("Bericht", "Report"), message)
    return False
