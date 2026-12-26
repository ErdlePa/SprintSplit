"""Starts the desktop application."""

import importlib
import logging
import sys
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import QLockFile
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from sprintsplit.app.library.model import LibraryModel
from sprintsplit.app.main_window import MainWindow
from sprintsplit.app.processing.queue import ProcessingQueue, SourceFactory
from sprintsplit.app.support.errors import UserFacingError, report
from sprintsplit.app.support.language import LanguageDialog, use_language
from sprintsplit.app.support.logs import install_logging, log_dir
from sprintsplit.app.support.models import offer_model_download
from sprintsplit.app.support.settings import AppSettings, stored_settings
from sprintsplit.app.support.style import apply_style
from sprintsplit.core.configuration import AnalysisConfiguration
from sprintsplit.core.lanes import STANDARD_LANE_WIDTH
from sprintsplit.core.language import tr
from sprintsplit.core.model import PoseCandidate
from sprintsplit.pipeline.backend import video_source
from sprintsplit.pipeline.source import PoseSource
from sprintsplit.storage.errors import FileAccessError, StorageError
from sprintsplit.storage.library import Library
from sprintsplit.storage.repository import AnalysisRepository

logger = logging.getLogger("sprintsplit.ui")


def create_application(argv: Sequence[str]) -> QApplication:
    app = QApplication(list(argv))
    app.setApplicationName("SprintSplit")
    app.setApplicationDisplayName("SprintSplit")
    app.setDesktopFileName("sprintsplit")  # so that Wayland shows the icon of the menu entry
    app.setOrganizationName("SprintSplit")
    app.setWindowIcon(QIcon(str(Path(__file__).parent / "support" / "logo.svg")))
    apply_style(app)
    return app


def choose_language(app: QApplication, settings: AppSettings) -> bool:
    """Applies the language of the settings; the first start asks for it. `False` if there was no answer."""
    chosen = settings.language
    if chosen is None:
        dialog = LanguageDialog()
        dialog.exec()
        if dialog.chosen is None:
            return False
        settings.language = chosen = dialog.chosen
    use_language(app, chosen)
    return True


def lock_data_dir(data: Path) -> QLockFile:
    """Only one instance may work on a data folder: a second one would take over its running analyses.

    Keep the returned lock until the program ends. Raises `UserFacingError` or `StorageError`.
    """
    try:
        data.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise FileAccessError(f"cannot create {data}: {e}") from e
    lock = QLockFile(str(data / "app.lock"))
    lock.setStaleLockTime(0)  # a lock is stale only if its process is gone, however old it is
    if not lock.tryLock(100):
        if lock.error() is QLockFile.LockError.LockFailedError:
            raise UserFacingError(
                tr(
                    "SprintSplit läuft bereits mit diesem Ablageort.",
                    "SprintSplit is already running with this storage folder.",
                )
            )
        raise FileAccessError(f"cannot lock {data}")
    return lock


def open_model(
    data: Path, make_source: SourceFactory, lane_width: Callable[[], float] = lambda: STANDARD_LANE_WIDTH
) -> LibraryModel:
    """Opens the library below `data`, removes leftovers and resumes unfinished analyses.

    Raises `StorageError`.
    """
    database = data / "library.sqlite"
    library = Library(database)
    repository = AnalysisRepository(data / "analyses")
    repository.finish_deletions({r.id for r in library.analyses()})
    queue = ProcessingQueue(library, repository, make_source, lane_width)
    model = LibraryModel(library, repository, queue)
    if library.opened_version < 8:
        model.fill_summaries()
    queue.resume()
    return model


def _choose_other_folder(settings: AppSettings, message: str) -> bool:
    """The data folder cannot be used: lets the user change it. `False` ends the program."""
    box = QMessageBox(QMessageBox.Icon.Critical, "SprintSplit", f"{message}\n\n{settings.data_dir()}")
    other = box.addButton(
        tr("Anderen Ordner wählen …", "Choose another folder…"), QMessageBox.ButtonRole.ActionRole
    )
    default = None
    if settings.custom_data_dir:
        default = box.addButton(
            tr("Standardordner verwenden", "Use the default folder"), QMessageBox.ButtonRole.ActionRole
        )
    box.addButton(tr("Beenden", "Quit"), QMessageBox.ButtonRole.RejectRole)
    box.exec()
    if default is not None and box.clickedButton() is default:
        settings.custom_data_dir = ""
        return True
    if box.clickedButton() is other:
        folder = QFileDialog.getExistingDirectory(None, tr("Ablageort wählen", "Choose the storage folder"))
        if folder:
            settings.custom_data_dir = folder
            return True
    return False


def _open(settings: AppSettings, make_source: SourceFactory) -> tuple[LibraryModel, QLockFile] | None:
    while True:
        data = settings.data_dir()
        try:
            # A missing chosen folder (drive not mounted) must not silently become a new, empty library.
            if settings.custom_data_dir and data == Path(settings.custom_data_dir) and not data.is_dir():
                raise UserFacingError(
                    tr(
                        "Der gewählte Ablageort ist nicht erreichbar.",
                        "The chosen storage folder cannot be reached.",
                    )
                )
            lock = lock_data_dir(data)
            # Only the one instance asks, and before opening the library resumes analyses that need them.
            offer_model_download()
            return open_model(data, make_source, lambda: settings.lane_width), lock
        except (UserFacingError, StorageError) as e:
            if not _choose_other_folder(settings, report(e, "Opening the library").message):
                return None


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the app. `argv` includes the program name and is passed to Qt (e.g. `-style fusion`)."""
    app = create_application(sys.argv if argv is None else argv)
    install_logging(log_dir())
    settings = AppSettings(stored_settings())
    if not choose_language(app, settings):
        return 1

    def make_source(
        path: Path,
        slow_motion_factor: float | None,
        frame_range: tuple[int, int] | None,
        previous: Sequence[PoseCandidate | None],
    ) -> PoseSource:
        return video_source(
            path,
            slow_motion_factor,
            AnalysisConfiguration(),
            settings.provider,
            settings.threads or None,
            frame_range=frame_range,
            previous_athlete=previous,
        )

    opened = _open(settings, make_source)
    if opened is None:
        return 1
    model, lock = opened
    window = MainWindow(model, settings)
    window.show()
    # Only corrections and analyses need it: loaded once the window is there, not a second before it.
    threading.Thread(target=importlib.import_module, args=("scipy.signal",), daemon=True).start()
    try:
        return app.exec()
    finally:
        model.queue.shutdown()
        model.library.close()
        lock.unlock()
