"""Asks at the start to load missing pose models, and loads them with a progress dialog."""

from __future__ import annotations

import threading

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QMessageBox, QProgressDialog, QWidget

from sprintsplit.app.support.errors import report
from sprintsplit.core.language import tr
from sprintsplit.pipeline.backend import PoseError, download_models, missing_models
from sprintsplit.pipeline.errors import AnalysisCancelledError
from sprintsplit.pipeline.progress import CancelToken


def offer_model_download(parent: QWidget | None = None) -> None:
    """Does nothing if they are there. Declined or failed, the next start asks again."""
    if not missing_models():
        return
    question = tr(
        "Für die Analyse fehlen die Posemodelle. Jetzt einmalig aus dem Internet laden?\nVideos werden "
        "nicht übertragen.",
        "The analysis needs the pose models. Download them once from the internet now?\nNo videos are sent.",
    )
    if (
        QMessageBox.question(parent, tr("Posemodelle", "Pose models"), question)
        != QMessageBox.StandardButton.Yes
    ):
        return
    cancel = CancelToken()
    failures: list[Exception] = []

    def run() -> None:
        try:
            download_models(cancel)
        except AnalysisCancelledError:
            pass
        except (PoseError, OSError) as e:
            failures.append(e)

    progress = QProgressDialog(
        tr("Posemodelle werden geladen …", "Downloading the pose models…"),
        tr("Abbrechen", "Cancel"),
        0,
        0,
        parent,
    )
    progress.setWindowTitle(tr("Posemodelle", "Pose models"))
    progress.setWindowModality(Qt.WindowModality.ApplicationModal)
    progress.canceled.connect(cancel.cancel)
    # A daemon: a download hanging in the connection must not keep a cancelled program alive.
    thread = threading.Thread(target=run, name="model-download", daemon=True)
    timer = QTimer(progress)
    timer.timeout.connect(lambda: None if thread.is_alive() else progress.accept())
    thread.start()
    timer.start(100)
    progress.exec()
    timer.stop()
    if thread.is_alive():
        cancel.cancel()  # closed or cancelled
        thread.join(2)  # time to remove the unfinished file, unless the connection hangs
    progress.deleteLater()
    if failures:
        message = report(failures[0], "Downloading the models").message
        QMessageBox.warning(parent, tr("Posemodelle", "Pose models"), message)
