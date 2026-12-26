import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from PySide6.QtCore import QRectF, QSize
from PySide6.QtGui import QImage
from pytestqt.qtbot import QtBot

from sprintsplit.app.library.model import Filter, LibraryModel, inspect_video
from sprintsplit.app.library.photo import PHOTO_SIZE, PhotoCropDialog
from sprintsplit.app.support.errors import UserFacingError
from sprintsplit.pipeline.progress import CancelToken
from sprintsplit.pipeline.source import PoseExtraction
from sprintsplit.pipeline.tables import INTERNATIONAL
from sprintsplit.storage.library import AnalysisMode, AnalysisStatus, AnalysisSummary
from sprintsplit.video.errors import VideoOpenError
from sprintsplit.video.metadata import VideoMetadata
from tests.video.test_video import make_video


def video(tmp_path: Path, name: str = "v.mp4") -> Path:
    return make_video(tmp_path / name, [i / 60 for i in range(30)])


class BlockingSource:
    """Works until it is cancelled."""

    started = threading.Event()

    def extract_poses(self, progress: Callable[[float], None], cancel: CancelToken) -> PoseExtraction:
        self.started.set()
        while True:
            cancel.check()
            threading.Event().wait(0.01)


class BrokenSource:
    def extract_poses(self, progress: Callable[[float], None], cancel: CancelToken) -> PoseExtraction:
        raise VideoOpenError("gone")


def test_imported_videos_are_analysed_in_the_background(
    qtbot: QtBot, tmp_path: Path, make_model: Callable[..., LibraryModel]
) -> None:
    candidate = inspect_video(video(tmp_path))
    assert candidate.usable
    assert "120" in candidate.hints()[0]  # 60 fps: usable, more recommended
    assert not candidate.hints(slow_motion_factor=4)
    (tmp_path / "text.mp4").write_text("no video")
    assert not inspect_video(tmp_path / "text.mp4").usable

    model = make_model()
    seen: list[AnalysisStatus] = []
    model.changed.connect(lambda: seen.extend(r.status for r in model.analyses()[:1]))
    athlete = model.save_athlete(None, " Kim ", None, "181,5", "", b"jpeg")
    # The round crop of a photo stays on the picture, however far it is zoomed and dragged.
    crop = PhotoCropDialog(QImage(400, 200, QImage.Format.Format_RGB32))
    crop.cropper.set_zoom(2)
    crop.cropper.move_by(-5000, 5000)
    assert QRectF(0, 0, 400, 200).contains(crop.cropper.crop())
    assert crop.cropper.crop().height() == pytest.approx(100)
    assert QImage.fromData(crop.photo()).size() == QSize(PHOTO_SIZE, PHOTO_SIZE)
    imported = model.import_videos(
        [candidate.path, video(tmp_path, "w.mp4")], athlete, AnalysisMode.TOP_SPEED, 1
    )
    assert not model.queue.busy  # only "Analyse starten" starts them, several at once
    assert {r.status for r in model.analyses()} == {AnalysisStatus.PENDING}
    # Until then a video can still be trimmed, more than once; its file stays as it is.
    before = candidate.path.read_bytes()
    for part, length in (((5, 25), 20), ((10, 20), 10)):
        model.trim(imported[0], part)
        copy = model.library.analysis(imported[0])
        kept = copy.frame_range or (0, len(VideoMetadata.read(copy.video_path).frame_times))
        assert kept[1] - kept[0] == length
    assert copy.video_path.parent == model.repository.directory(copy.id)
    assert candidate.path.read_bytes() == before
    for analysis_id in imported:
        model.queue.enqueue(analysis_id)

    qtbot.waitUntil(lambda: all(r.status is AnalysisStatus.READY for r in model.analyses()))
    assert not any(model.can_trim(r) for r in model.analyses())
    record = model.analyses()[0]
    assert (record.athlete_id, record.selected_track_id) == (athlete, 0)
    assert model.athletes()[0].height_meters == 1.815

    # A session knows its athletes; one with analyses there cannot leave it, the analyses outlive the session.
    session = model.save_session(None, " Start ", date(2026, 12, 6))
    model.add_session_athletes(session, [athlete])
    assert [a.name for a in model.session_athletes(session)] == ["Kim"]
    extra = model.library.create_analysis(candidate.path, AnalysisMode.BLOCK_START, 1, athlete, None, session)
    with pytest.raises(UserFacingError):
        model.remove_session_athlete(session, athlete)
    assert len(model.analyses(Filter(session_id=session))) == 1
    # Added for nobody and assigned later: the athlete joins the session.
    [unknown] = model.import_videos([candidate.path], None, AnalysisMode.TOP_SPEED, 1, session_id=session)
    other = model.save_athlete(None, "Mia", None, "170", "", None)
    model.set_athlete([extra.id, unknown], other)
    assert {r.athlete_id for r in model.analyses(Filter(session_id=session))} == {other}
    assert [a.name for a in model.session_athletes(session)] == ["Kim", "Mia"]
    model.delete([unknown])
    model.delete_session(session)
    first, second = (model.new_session(date(2026, 12, 6)) for _ in range(2))  # named after the day
    assert [model.session(s).name for s in (first, second)] == ["06.12.2026", "06.12.2026 (2)"]
    for s in (first, second):
        model.delete_session(s)
    assert len(model.analyses(Filter(without_session=True))) == 3
    model.delete([extra.id])
    assert AnalysisStatus.PROCESSING in seen

    # The chosen type wins over the recognised one.
    assert model.mode_text(record) == "VMax"
    model.set_mode(record.id, AnalysisMode.AUTOMATIC)
    automatic = model.library.analysis(record.id)
    assert automatic.summary.detected_mode is AnalysisMode.TOP_SPEED

    # The accuracy follows the height in the profile; without one there is none.
    seen_as = replace(automatic.summary, frame_rate=240, measured_height=1.78, height_spread=0)
    known = replace(automatic, summary=seen_as)
    assert [model.accuracy(known, height) for height in (1.78, 1.815, None)] == [100, 98, None]
    assert model.accuracy(automatic, 1.815) is None  # not calibrated

    # An outdated analysis gets no keyframes of the new type, so it must not keep the old key figures.
    model.library.start_processing(record.id)
    model.library.finish_processing(record.id, 0, 1.0, 1, automatic.summary)
    model.set_mode(record.id, AnalysisMode.BLOCK_START)
    assert model.library.analysis(record.id).summary == AnalysisSummary()

    # Export: finished analyses into folders of their own, the others are named.
    with qtbot.waitSignal(model.exported) as done:
        model.export([record.id], tmp_path / "tables", INTERNATIONAL)
    assert done.args is not None
    [folder], failed = done.args
    assert not failed
    assert {f.name for f in folder.iterdir()} == {"analyse.json", "kennzahlen.csv", "zeitreihen.csv"}
    model.queue.enqueue(record.id)
    with qtbot.waitSignal(model.exported) as done:
        model.export([record.id], tmp_path / "tables", INTERNATIONAL)
    assert done.args is not None
    assert done.args[0] == []
    assert "Noch nicht fertig" in done.args[1][0]
    qtbot.waitUntil(lambda: not model.queue.busy)
    model.delete([record.id])
    assert len(model.analyses()) == 1
    assert not model.repository.directory(record.id).exists()
    assert record.video_path.is_file()


def test_cancelled_and_failed_analyses_can_be_restarted(
    qtbot: QtBot, tmp_path: Path, make_model: Callable[..., LibraryModel]
) -> None:
    sources = iter([BlockingSource(), BrokenSource(), BlockingSource()])
    model = make_model(lambda *_: next(sources))
    [analysis_id] = model.import_videos([video(tmp_path)], None, AnalysisMode.AUTOMATIC, 1)
    model.queue.enqueue(analysis_id)
    assert BlockingSource.started.wait(5)

    model.queue.cancel(analysis_id)
    qtbot.waitUntil(lambda: not model.queue.busy)
    assert model.library.analysis(analysis_id).status is AnalysisStatus.PENDING

    model.queue.enqueue(analysis_id)
    qtbot.waitUntil(lambda: not model.queue.busy)
    failed = model.library.analysis(analysis_id)
    assert failed.status is AnalysisStatus.FAILED
    assert failed.error_message is not None
    assert "Video" in failed.error_message

    # Closing the program keeps running and waiting analyses; the next start resumes them.
    model.queue.enqueue(analysis_id)
    model.queue.enqueue(model.import_videos([video(tmp_path, "w.mp4")], None, AnalysisMode.AUTOMATIC, 1)[0])
    model.queue.shutdown()
    assert [r.status for r in model.analyses()] == [AnalysisStatus.PROCESSING] * 2
    model.library.close()
    resumed = make_model()
    qtbot.waitUntil(lambda: all(r.status is AnalysisStatus.READY for r in resumed.analyses()))

    # Deleted while it runs, then the program closed: what the worker still wrote goes too.
    resumed.queue.shutdown()
    resumed.library.close()
    resumed = make_model(lambda *_: BlockingSource())
    [doomed] = resumed.import_videos([video(tmp_path, "x.mp4")], None, AnalysisMode.AUTOMATIC, 1)
    resumed.queue.enqueue(doomed)
    resumed.delete([doomed])
    resumed.repository.directory(doomed).mkdir(parents=True)
    resumed.queue.shutdown()
    assert not resumed.repository.directory(doomed).exists()

    # Recomputing reuses detections that pose detection would find again: the video is not analysed anew.
    resumed.library.close()
    again = make_model(lambda *_: BrokenSource())
    again.queue.enqueue(analysis_id)
    qtbot.waitUntil(lambda: not again.queue.busy)
    assert again.library.analysis(analysis_id).status is AnalysisStatus.READY
