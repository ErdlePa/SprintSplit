"""PDF reports and videos of several analyses at once, into one folder."""

from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QProgressDialog, QWidget

from sprintsplit.app.results.report import report_name, write_pdf
from sprintsplit.app.review.model import ReviewModel
from sprintsplit.app.review.video_dialog import VideoJob, ask_options, start_export, video_job, video_name
from sprintsplit.app.review.video_export import VideoExport
from sprintsplit.app.support.dialogs import free_path, tell_exported
from sprintsplit.app.support.errors import report
from sprintsplit.core.language import tr

type Run = tuple[str, Callable[[], ReviewModel]]
"""Name of the video, and what opens its analysis or raises `UserFacingError`. Opened one at a time: all
poses of many analyses would not fit into the memory."""


def _ask_folder(window: QWidget) -> Path | None:
    folder = QFileDialog.getExistingDirectory(
        window, tr("Zielordner für den Export", "Target folder for the export")
    )
    return Path(folder) if folder else None


def _with_each(
    window: QWidget, title: str, runs: Sequence[Run], action: Callable[[ReviewModel], None]
) -> list[str] | None:
    """Why it failed for some of them, each with its name; `None` if the user cancelled."""
    progress = QProgressDialog(title, tr("Abbrechen", "Cancel"), 0, len(runs), window)
    progress.setWindowTitle("Export")
    progress.setWindowModality(Qt.WindowModality.WindowModal)
    progress.setMinimumDuration(0)
    failed = []
    try:
        for number, (name, open_model) in enumerate(runs):
            progress.setValue(number)
            progress.setLabelText(f"{title}\n{name}")
            QApplication.processEvents()  # shows the progress and takes the cancelling
            if progress.wasCanceled():
                return None
            try:
                action(open_model())
            except Exception as e:  # noqa: BLE001, reported: the other runs are still exported
                failed.append(f"{name}: {report(e, f'Exporting {name}').message}")
    finally:
        progress.close()
        progress.deleteLater()
    return failed


def save_reports(window: QWidget, runs: Sequence[Run]) -> None:
    folder = _ask_folder(window)
    if folder is None:
        return
    written: list[Path] = []

    def save(model: ReviewModel) -> None:
        target = free_path(folder, report_name(model))
        write_pdf(model, target)
        written.append(target)

    failed = _with_each(window, tr("Berichte werden erstellt …", "Creating reports…"), runs, save)
    if failed is not None or written:
        tell_exported(window, written, failed or [])


def export_videos(window: QWidget, runs: Sequence[Run]) -> None:
    """All with the same options, one after the other in the background."""
    options = ask_options(window)
    folder = None if options is None else _ask_folder(window)
    if options is None or folder is None:
        return
    jobs: list[VideoJob] = []
    running = [t for e in window.findChildren(VideoExport) if e.running for t in e.targets]

    def prepare(model: ReviewModel) -> None:
        target = free_path(folder, video_name(model, options), [*running, *(j.target for j in jobs)])
        jobs.append(video_job(model, target, options))

    failed = _with_each(window, tr("Videos werden vorbereitet …", "Preparing videos…"), runs, prepare)
    if failed is None:
        return
    if jobs:
        start_export(window, jobs, failed)
    else:
        tell_exported(window, [], failed)
