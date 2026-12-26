"""Asks for the options and the file of a video export and shows its progress."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QMessageBox,
    QProgressDialog,
    QWidget,
)

from sprintsplit.app.review.export_overlays import side_overlays, video_overlays
from sprintsplit.app.review.model import ReviewModel
from sprintsplit.app.review.side_view import render_side_view
from sprintsplit.app.review.video_export import Render, VideoExport, VideoOptions, render_video
from sprintsplit.app.support.dialogs import ask_target, tell_exported
from sprintsplit.app.support.errors import UserFacingError, report
from sprintsplit.core.language import tr
from sprintsplit.pipeline.errors import AnalysisCancelledError
from sprintsplit.pipeline.progress import CancelToken


def ask_options(parent: QWidget) -> VideoOptions | None:
    dialog = QDialog(parent)
    dialog.setWindowTitle(tr("Video exportieren", "Export video"))
    content = QComboBox()
    content.addItem(tr("Video mit Overlay", "Video with overlay"), False)
    content.addItem(tr("Seitenansicht: nur die Strichfigur", "Side view: only the stick figure"), True)
    content.setToolTip(
        tr(
            "Seitenansicht: Strichfigur auf schlichtem Hintergrund, nur mit Kalibrierung aus Hütchen "
            "oder Bahnlinien.",
            "Side view: stick figure on a plain background, only with a calibration from cones or lane "
            "lines.",
        )
    )
    tempo = QComboBox()
    for text, slowdown in (
        (tr("wie die Datei", "same as the file"), 1.0),
        (tr("2 × langsamer", "2 × slower"), 2.0),
        (tr("4 × langsamer", "4 × slower"), 4.0),
    ):
        tempo.addItem(text, slowdown)
    size = QComboBox()
    for text, short_side in ((tr("wie das Video", "same as the video"), 0), ("1080p", 1080), ("720p", 720)):
        size.addItem(text, short_side)
    hold = QCheckBox(tr("An Keyframes 1 s a&nhalten", "&Hold keyframes for 1 s"))
    watermark = QCheckBox(tr("&Wasserzeichen", "&Watermark"))
    watermark.setChecked(True)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form = QFormLayout(dialog)
    form.addRow(tr("&Inhalt", "&Content"), content)
    form.addRow(tr("&Tempo", "&Speed"), tempo)
    form.addRow(tr("&Auflösung", "&Resolution"), size)
    form.addRow(hold)
    form.addRow(watermark)
    form.addRow(buttons)
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    options = VideoOptions(
        tempo.currentData(),
        hold.isChecked(),
        size.currentData() or None,
        watermark.isChecked(),
        content.currentData(),
    )
    dialog.deleteLater()
    return options if accepted else None


@dataclass(frozen=True)
class VideoJob:
    """One video to write. Needs no model any more: the overlays are as they were when it was made."""

    target: Path
    images: int
    render: Render


def video_name(model: ReviewModel, options: VideoOptions) -> str:
    suffix = tr("seitenansicht", "side-view") if options.side_view else tr("analyse", "analysis")
    return f"{model.video_path.stem}-{suffix}.mp4"


def video_job(model: ReviewModel, target: Path, options: VideoOptions) -> VideoJob:
    """Raises `UserFacingError` if the side view cannot be shown."""
    source, first = model.video_path, model.first
    if options.side_view:
        stage, side, times = side_overlays(model, options.short_side)

        def render_side(cancel: CancelToken, progress: Callable[[int], None]) -> None:
            render_side_view(source, target, stage, side, times, options, cancel, progress)

        return VideoJob(target, len(side), render_side)
    shown = video_overlays(model)

    def render(cancel: CancelToken, progress: Callable[[int], None]) -> None:
        render_video(source, target, shown, first, options, cancel, progress)

    return VideoJob(target, len(shown), render)


def export_video_with_dialogs(window: QWidget, model: ReviewModel) -> None:
    """The export keeps running when the review is left; it takes the overlay as it is now."""
    options = ask_options(window)
    if options is None:
        return
    proposed = model.video_path.with_name(video_name(model, options))
    target = ask_target(
        window, tr("Video speichern", "Save video"), "Export", proposed, tr("MP4-Video", "MP4 video")
    )
    if target is None:
        return
    try:
        job = video_job(model, target, options)
    except UserFacingError as e:
        QMessageBox.warning(window, "Export", e.message)
        return
    start_export(window, [job])


def start_export(window: QWidget, jobs: Sequence[VideoJob], failed: Sequence[str] = ()) -> VideoExport:
    """Writes the videos one after the other and says at the end which, together with what had `failed`
    before."""
    written: list[Path] = []
    problems = list(failed)

    def render_all(cancel: CancelToken, progress: Callable[[int], None]) -> None:
        before = 0
        for job in jobs:

            def advance(done: int, start: int = before) -> None:
                progress(start + done)

            try:
                job.render(cancel, advance)
            except AnalysisCancelledError:
                raise
            except Exception as e:  # noqa: BLE001, reported: the other videos are still written
                problems.append(
                    f"{job.target.name}: {report(e, f'Exporting the video {job.target}').message}"
                )
            else:
                written.append(job.target)
            before += job.images

    export = VideoExport(render_all, jobs[0].target, window, [j.target for j in jobs[1:]])
    title = (
        tr(f"{jobs[0].target.name} wird erstellt …", f"Creating {jobs[0].target.name}…")
        if len(jobs) == 1
        else tr(f"{len(jobs)} Videos werden erstellt …", f"Creating {len(jobs)} videos…")
    )
    progress = QProgressDialog(title, tr("Abbrechen", "Cancel"), 0, sum(j.images for j in jobs), window)
    progress.setWindowTitle(tr("Video exportieren", "Export video"))
    progress.setMinimumDuration(0)
    progress.setAutoReset(False)
    progress.setAutoClose(False)

    def finished(message: str) -> None:
        progress.canceled.disconnect()  # closing the dialog must not count as cancelling
        progress.close()
        tell_exported(window, written, [*problems, message] if message else problems)

    export.progressed.connect(progress.setValue)
    export.finished.connect(finished)
    progress.canceled.connect(export.cancel)
    export.ended.connect(progress.deleteLater)
    export.ended.connect(export.deleteLater)
    application = QApplication.instance()
    assert application is not None
    application.aboutToQuit.connect(export.cancel)
    progress.setValue(0)
    export.start()
    return export
