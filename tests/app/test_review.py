import dataclasses
import re
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox
from pytestqt.qtbot import QtBot

from sprintsplit.app.history.compare_model import differences, keyframes, matching_frame
from sprintsplit.app.history.model import athlete_history
from sprintsplit.app.history.view import HistoryDialog
from sprintsplit.app.library.model import LibraryModel
from sprintsplit.app.results.model import current_step, figure_table
from sprintsplit.app.results.report import save_report_with_dialog, write_pdf
from sprintsplit.app.results.view import Dashboard
from sprintsplit.app.review.export_overlays import side_overlays, video_overlays
from sprintsplit.app.review.image_space import ImageSpace
from sprintsplit.app.review.model import ReviewModel
from sprintsplit.app.review.playback import PlaybackClock
from sprintsplit.app.review.side_view import follow, render_side_view
from sprintsplit.app.review.timeline import TimelineModel, neighbouring_event
from sprintsplit.app.review.video_export import Overlay, VideoExport, VideoOptions
from sprintsplit.app.support.errors import UserFacingError
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.core.cones import ConeRow
from sprintsplit.core.events import EventKind, EventSet, KeyframeEvent
from sprintsplit.core.features import CalibrationFeatures
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.kinogram import Phase, kinogram_steps
from sprintsplit.core.metrics import MetricValue
from sprintsplit.core.model import Joint, Side
from sprintsplit.core.modes import RunMode
from sprintsplit.pipeline.progress import CancelToken
from sprintsplit.storage.library import AnalysisMode, AnalysisStatus
from sprintsplit.storage.repository import ANNOTATION
from sprintsplit.video.errors import EncodeError
from sprintsplit.video.metadata import VideoMetadata
from sprintsplit.video.reader import VideoReader
from tests.app.test_library import video
from tests.core.synthetic import SyntheticRunner
from tests.pipeline.test_pipeline import person
from tests.video.test_video import grey, make_video


def test_coordinates_times_and_figures_are_shown_right() -> None:
    space = ImageSpace(1920, 1080, 960, 960)  # letterboxed: 210 view pixels above and below
    assert space.to_view(Vector2(0, 0)) == pytest.approx((0, 750))
    zoomed = space.zoomed(2, 300, 400)
    for s in (space, zoomed):
        point = s.to_image(*s.to_view(Vector2(123, 456)))
        assert (point.x, point.y) == pytest.approx((123, 456))
    assert zoomed.to_view(space.to_image(300, 400)) == pytest.approx((300, 400))
    assert zoomed.zoomed(0.1, 0, 0) == space

    # Comparing: as much real time after the keyframe in both, whatever the frame rates.
    slow = PlaybackClock([i / 60 for i in range(600)], slow_motion_factor=4)  # 240 fps played at 60
    normal = PlaybackClock([i / 60 for i in range(120)])
    assert matching_frame(slow, 240, 240, normal, 30) == 30
    assert matching_frame(slow, 240, 480, normal, 30) == 90  # one real second later
    assert matching_frame(normal, 30, 31, slow, 240) == 244
    assert matching_frame(normal, 30, 119, slow, 590) == 599  # clamped to the video

    timeline = TimelineModel([i / 100 for i in range(101)])
    assert (timeline.x_of(0.25, 400), timeline.position_at(101, 400)) == (100, 25)
    timeline.zoom(4, anchor=0.25)  # the anchor stays where it was
    assert (timeline.x_of(0.25, 400), timeline.end - timeline.start) == pytest.approx((100, 0.25))
    timeline.follow(0.9)
    assert timeline.start <= 0.9 <= timeline.end

    clock = PlaybackClock([i / 30 for i in range(30)], slow_motion_factor=8)
    assert clock.real_time(0.8) == pytest.approx(0.1)
    # Half speed: 0.1 s on the wall are 0.05 real seconds, 0.4 seconds of this file.
    assert clock.file_seconds(0.1, 0.5) == pytest.approx(0.4)
    assert [clock.index_at(t) for t in (-1, 0, 0.03, 0.034, 9)] == [0, 0, 0, 1, 29]

    f, thin = MeasurementFormatting, "\u202f"
    assert [f.angle(a) for a in (137.5, -12.4, -0.3, None)] == ["138°", "-12°", "0°", "–"]
    assert f.time(3.3345) == f"3,335{thin}s"  # half away from zero
    assert f.distance(-1.005) == f"-1,01{thin}m"
    assert f.speed(9.5) == f"9,50{thin}m/s"
    assert f.live_speed(10.605) == f"10,61{thin}m/s"
    assert f.percent(0.455) == f"46{thin}%"
    assert f.frame_rate(None) == "–"
    assert (f.percent(0.145), f.compact(2.5, 2), f.compact(180, 1)) == (f"15{thin}%", "2,5", "180")

    # A start is shown step by step, the set position per leg (the rear one left the blocks first).
    starts = [
        MetricValue("blockStart.step.contactTime", 0.176, Side.LEFT, 0),
        MetricValue("blockStart.step.contactTime", 0.210, Side.RIGHT, 1),
        MetricValue("blockStart.setPosition.knee", 100.0, Side.LEFT),
        MetricValue("blockStart.setPosition.knee", 120.0, Side.RIGHT),
        MetricValue("blockStart.step.takeoffChange", 2.0, Side.LEFT, 0),
        MetricValue("blockStart.step.takeoffChange", 8.0, Side.RIGHT, 1),
        MetricValue("blockStart.step.takeoffChange", 0.5, Side.LEFT, 2),
    ]

    def at(kind: EventKind, side: Side, time: float) -> KeyframeEvent:
        return KeyframeEvent(kind, side, time, round(time * 100))

    td, to = EventKind.TOUCHDOWN, EventKind.TOE_OFF
    exits = EventSet(
        (
            at(EventKind.REAR_BLOCK_EXIT, Side.RIGHT, 1.0),
            at(EventKind.FRONT_BLOCK_EXIT, Side.LEFT, 1.1),
            *(at(kind, Side.RIGHT, time) for kind, time in ((td, 1.15), (to, 1.33))),
            *(at(kind, Side.LEFT, time) for kind, time in ((td, 1.38), (to, 1.52))),
            *(at(kind, Side.RIGHT, time) for kind, time in ((td, 1.58), (to, 1.72))),
        )
    )
    # A touchdown without toe-off hides which step follows; a long gap does the same.
    assert exits.start_contacts() == 3
    assert EventSet((*exits.events, at(td, Side.LEFT, 1.35))).start_contacts() == 1
    assert EventSet(tuple(e for e in exits.events if not 1.37 < e.time < 1.53)).start_contacts() == 1
    # Comparing starts: by order, whatever the feet, and step by step instead of a mean over the clip.
    assert [k.label for k in keyframes(exits, by_side=False)][2:5] == [
        "Touchdown",
        "Toe-off",
        "Touchdown (2.)",
    ]
    longer = [dataclasses.replace(v, value=v.value + 0.01) for v in starts[:2]]
    compared = differences(starts[:2], exits, longer, exits, doubt=False)
    assert [(row[0], row[3]) for row in compared] == [
        ("Kontaktzeit – Schritt 1", "+0,010\u202fs"),
        ("Kontaktzeit – Schritt 2", "+0,010\u202fs"),
    ]
    main = figure_table(starts, exits, RunMode.BLOCK_START)
    assert ["Kontaktzeit (s)", "", "0,176", "0,210", ""] in main.rows
    shown = figure_table(starts, exits, RunMode.BLOCK_START, details=True)
    assert shown.header == ["Kennzahl", "Block", "Schritt 1", "Schritt 2", "Schritt 3"]
    assert shown.rows == [
        ["Kniewinkel Set vorn (°)", "100", "", "", ""],
        ["Kniewinkel Set hinten (°)", "120", "", "", ""],
        ["Abdruckwinkel-Zunahme (°)", "", "2", "8", "1"],
    ]
    # The highest speed is the top speed, not that of the fastest step.
    speeds = [MetricValue("topSpeed.step.velocity", v, Side.LEFT, i) for i, v in enumerate((9.8, 10.4))]
    speeds.append(MetricValue("topSpeed.run.topSpeed", 10.2))
    fastest = figure_table(speeds, exits, RunMode.TOP_SPEED)
    assert fastest.rows == [["Geschwindigkeit (m/s)", "10,10", "10,20"]]
    # At the keyframes: the step under way, from its touchdown to the next, at its toe-off the contact time.
    step = [
        MetricValue(f"blockStart.step.{m}", v, Side.LEFT, 1)
        for m, v in (("stepLength", 1.2), ("stepFrequency", 4), ("contactTime", 0.14))
    ]
    assert [current_step(step, exits, frame) for frame in (100, 140, 152, 160)] == [
        "",
        "1,20\u202fm · 4,00\u202fHz",
        "1,20\u202fm · 4,00\u202fHz · Kontakt 0,140\u202fs",
        "",
    ]


type MakeModel = Callable[..., LibraryModel]


def opened(model: LibraryModel, analysis_id: str) -> ReviewModel:
    metadata = VideoMetadata.read(model.library.analysis(analysis_id).video_path)
    return ReviewModel(model.library, model.repository, analysis_id, metadata, model.queue.is_active)


def analysed(qtbot: QtBot, model: LibraryModel, path: Path, session: str | None = None) -> ReviewModel:
    [analysis_id] = model.import_videos([path], None, AnalysisMode.AUTOMATIC, 1, session_id=session)
    model.queue.enqueue(analysis_id)
    qtbot.waitUntil(lambda: not model.queue.busy)
    return opened(model, analysis_id)


CONTACT = "topSpeed.step.contactTime"


def test_corrections_are_kept_undone_and_survive_a_new_analysis(
    qtbot: QtBot, tmp_path: Path, make_model: MakeModel
) -> None:
    model, path = make_model(), video(tmp_path)
    review = analysed(qtbot, model, path)
    corrections, analysis_id = review.corrections, model.analyses()[0].id

    def reopen() -> ReviewModel:
        return opened(model, analysis_id)

    def again() -> None:
        model.queue.enqueue(analysis_id)
        qtbot.waitUntil(lambda: not model.queue.busy)

    review.step(100)
    assert (review.index, review.frame_count) == (29, 30)
    review.toggle_play()  # at the end: starts over
    review.speed = 1
    review.advance(0.1)
    assert review.index == 6
    review.step(0)
    assert not review.playing

    # Keyframes: saved, undoable, with the key figures computed anew.
    corrections.add(EventKind.TOUCHDOWN, Side.LEFT, 2)
    toe_off = corrections.add(EventKind.TOE_OFF, Side.LEFT, 8)
    assert toe_off is not None
    assert corrections.figures[CONTACT].mean == pytest.approx(0.1)  # 6 frames at 60 fps
    later = corrections.move(toe_off, 9)
    assert later is not None
    assert model.library.analysis(analysis_id).summary.contact_time == pytest.approx(7 / 60)
    assert neighbouring_event(corrections.events, later.time, -1) == corrections.events.events[0]
    corrections.undo()
    assert corrections.events.of(EventKind.TOE_OFF) == [toe_off]
    corrections.redo()
    # Marked as completely checked: the keyframes as they are now, until one of them is changed.
    corrections.set_checked(True)
    assert model.repository.load(ANNOTATION, analysis_id).events == corrections.events
    corrections.move(later, 10)
    assert corrections.annotation is None
    assert not (model.repository.directory(analysis_id) / ANNOTATION.file_name).exists()
    corrections.undo()
    # An unreadable file is set aside, not fatal.
    file = model.repository.directory(analysis_id) / "overrides.json"
    stored = file.read_bytes()
    file.write_text("broken")
    assert reopen().corrections.events == EventSet()
    assert file.with_name("overrides.json.damaged").read_text() == "broken"
    file.write_bytes(stored)

    # A placed joint stays exactly there (also after smoothing), changes the angle and can be undone.
    def neck() -> Vector2 | None:
        return reopen().result.athlete.processed.frames[3].position(Joint.NECK)

    detected, lean = neck(), review.angles(3)[-1][1]
    assert detected is not None
    target = detected + Vector2(60, 0)
    corrections.set_joint(3, Joint.NECK, target)
    assert neck() == target
    assert review.angles(3)[-1][1] != lean
    corrections.undo()
    assert (neck(), review.angles(3)[-1][1]) == (detected, lean)
    corrections.redo()
    # So is a calibration with changes of the user, which belongs to the camera.
    row = ConeRow(tuple(Vector2(100 + 100 * i, 100) for i in range(6)), (0, 1, 2, 3, 4, 5))
    review.recalibrate(CalibrationFeatures(3, row, (), (), edited=True), review.lane_width)
    assert review.calibration is not None
    # All of it is kept after a restart and a new automatic analysis; nothing is changed while it runs.
    model.queue.enqueue(analysis_id)
    with pytest.raises(UserFacingError):
        corrections.delete(later)
    qtbot.waitUntil(lambda: not model.queue.busy)
    assert (reopen().corrections.events, neck()) == (corrections.events, target)
    assert reopen().calibration == review.calibration

    # The user says how much slower the video runs: the corrections keep their frames.
    before = corrections.events
    model.set_slow_motion(analysis_id, 4)
    qtbot.waitUntil(lambda: not model.queue.busy)
    slowed = reopen()
    assert (slowed.clock.slow_motion_factor, slowed.result.manifest.slow_motion_given) == (4, True)
    after = slowed.corrections.events.events
    assert [e.frame_index for e in after] == [e.frame_index for e in before.events]
    assert [e.time for e in after] == pytest.approx([e.time / 4 for e in before.events])
    model.set_slow_motion(analysis_id, None)
    qtbot.waitUntil(lambda: not model.queue.busy)

    # Another athlete: the keyframes and joints belonged to the first, the calibration stays.
    assert not review.select_athlete(Vector2(900, 900))  # nobody there
    assert review.select_athlete(Vector2(1500, 200))  # the bystander
    assert (reopen().result.athlete.track_id, reopen().corrections.events) == (1, EventSet())
    assert not corrections.undo_stack.canUndo()
    assert not corrections.pose_overrides.corrections
    assert reopen().calibration == review.calibration
    # Somebody left without poses (nobody who could be the athlete) gets them when picked, and stays picked.
    boxes = review.unposed_person_at(Vector2(1020, 200))
    assert len(boxes) == 30
    poses = {f: (box, person(1000, 150)) for f, box in boxes.items()}
    assert review.select_athlete(Vector2(1020, 200), poses=poses)
    again()
    assert model.library.analysis(analysis_id).selected_track_id == 2
    # A file that was replaced by another video is not analysed; the results stay.
    make_video(path, [i / 60 for i in range(12)])
    again()
    failed = model.library.analysis(analysis_id)
    assert (failed.status, failed.selected_track_id) == (AnalysisStatus.READY, 2)
    assert failed.error_message == "Das ist nicht das Video dieser Analyse."


def test_results_reports_and_videos_show_the_run(
    qtbot: QtBot, tmp_path: Path, make_model: MakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, path = make_model(), video(tmp_path)
    session = model.save_session(None, "Start/VMax 23.12.", date(2026, 12, 23))
    review = analysed(qtbot, model, path, session)
    corrections = review.corrections
    for kind, side, frame in (
        (EventKind.TOUCHDOWN, Side.LEFT, 2),
        (EventKind.TOE_OFF, Side.LEFT, 9),
        (EventKind.TOUCHDOWN, Side.RIGHT, 14),
        (EventKind.TOE_OFF, Side.RIGHT, 19),
    ):
        corrections.add(kind, side, frame)
    # At a keyframe the video shows the angles of the metric engine, drawn where they are measured.
    review.seek(2)
    values = {MeasurementFormatting.angle(v.value) for v in review.result.metrics(corrections.overrides)}
    assert {m.label for m in review.marks().angles} <= values
    assert review.marks().angles
    review.seek(0)
    assert not review.marks().angles

    # History: the same figures, over the analyses of one athlete.
    runner = model.library.add_athlete("H").id
    model.library.set_athlete(model.analyses()[0].id, runner)
    [point], skipped = athlete_history(model, runner)
    assert not skipped
    assert point.values[CONTACT, None] == pytest.approx(6 / 60)
    history = HistoryDialog("H", [point, point], ["x: y"])
    history.show()
    history.grab()  # paints
    assert "Kontaktzeit" in [c.title for c in history.charts]
    history.close()
    # Results: more figures on request; a click on a value goes to its keyframe.
    dashboard = Dashboard(review)
    qtbot.addWidget(dashboard)
    dashboard.show()
    dashboard.details_button.setChecked(True)
    assert [dashboard.figures.cell(1, c).text() for c in range(3)] == ["Kontaktzeit (s)", "0,100", "0,117"]
    with qtbot.waitSignal(dashboard.seek_requested) as jump:
        dashboard.figures.cellClicked.emit(1, 1)
    assert jump.args == [2]

    # The report: the pictures in the order of the phases, one page across, no digits as text (PDF viewers
    # make rows of them clickable as telephone numbers), gradients only as images (some leave them out).
    [step] = kinogram_steps(corrections.events, review.result.athlete.processed, corrections.values)
    frames = [step.frames[phase] for phase in Phase]
    assert (frames[0], frames[3], frames) == (9, 14, sorted(frames))
    write_pdf(review, tmp_path / "report.pdf")
    pdf = (tmp_path / "report.pdf").read_bytes()
    assert re.search(rb"/Count 1\b", pdf)
    box = re.search(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", pdf)
    assert box is not None
    assert float(box[1]) > float(box[2])
    letters = b"".join(re.findall(rb"\[(<[^]]*)\]", pdf))  # of the fonts
    assert b"<004B>" in letters or sys.platform == "win32"  # K; the CI on Windows writes no letters
    assert not re.search(rb"<003\d>", letters)
    assert b"/Shading" not in pdf
    with pytest.raises(UserFacingError):
        write_pdf(review, tmp_path / "missing" / "report.pdf")
    # Saved in the folder of the session and athlete; no empty folders stay behind.
    folder = model.repository.root.parent / "Start-VMax 23.12" / "H"
    with monkeypatch.context() as patched:
        patched.setattr(QMessageBox, "information", lambda *_: None)
        patched.setattr(QFileDialog, "getSaveFileName", lambda *_: ("", ""))
        save_report_with_dialog(dashboard, review)
        assert not folder.parent.exists()
        patched.setattr(QFileDialog, "getSaveFileName", lambda *args: (args[2], ""))
        save_report_with_dialog(dashboard, review)
    assert [f.name for f in folder.iterdir()] == [f"{path.stem}-bericht.pdf"]

    # Video export: the analysed frames with their times, keyframes named and held for a second.
    overlays = video_overlays(review)
    assert overlays[2].caption == "Schritt 1 (links) · Flugzeit 0,083\u202fs\nTouchdown links"
    options = VideoOptions(slowdown=2, hold_keyframes=True, watermark=False)

    def export(target: Path, shown: list[Overlay]) -> str:
        job = VideoExport.of_video(path, target, shown, 0, options)
        with qtbot.waitSignal(job.finished) as done:
            job.start()
        assert done.args is not None
        return str(done.args[0])

    assert export(tmp_path / "overlay.mp4", overlays) == ""
    times = VideoMetadata.read(tmp_path / "overlay.mp4").frame_times
    assert len(times) == 30 + 4 * 30  # four keyframes held at 30 images a second
    assert times[-1] == pytest.approx(2 * 29 / 60 + 4, abs=1e-3)
    # With nothing drawn the grey code of each held or following image shows that none slips.
    assert export(tmp_path / "plain.mp4", [Overlay(keyframe=o.keyframe) for o in overlays]) == ""
    with VideoReader(tmp_path / "plain.mp4") as exported:
        assert [grey(exported.frame(p).image) for p in (2, 32, 33, 39, 70)] == [2, 2, 3, 9, 10]
    assert export(path, overlays) != ""  # never over the original
    assert VideoMetadata.read(path).frame_count == 30
    with pytest.raises(UserFacingError):  # the side view needs a calibration that tells the camera
        side_overlays(review)
    # On the plane (here in metres) the camera runs along with the hips, the ground stays put. Drawn
    # smoothed, but at a keyframe as measured.
    plane = SyntheticRunner(30, 1, 6, 4.5, 0, 1, 0.45, 0.45).sequence()
    stage = follow(plane, mirrored=False, short_side=360, keyframes=[plane.frames[10].time])
    assert stage.poses[10] == plane.frames[10].pose
    assert stage.poses[5] != plane.frames[5].pose
    for position in (12, 18):
        hip = plane.frames[position].position(Joint.ROOT)
        assert hip is not None
        assert abs(stage.point(hip, position).x - stage.width / 2) < 0.15 * stage.pixels_per_metre
    figures = [Overlay(stage.pose(f.pose, i), keyframe=i == 10) for i, f in enumerate(plane.frames)]
    seconds = plane.times.tolist()
    with pytest.raises(EncodeError):  # never over the original either
        render_side_view(path, path, stage, figures, seconds, options, CancelToken(), lambda done: None)
    assert VideoMetadata.read(path).frame_count == 30
    # Four times slower, still 30 images a second: three in between each two frames.
    for name, shown, count in (
        ("side.mp4", VideoOptions(hold_keyframes=True), 30 + 30),
        ("slow.mp4", VideoOptions(slowdown=4), 29 * 4 + 1),
    ):
        target = tmp_path / name
        render_side_view(path, target, stage, figures, seconds, shown, CancelToken(), lambda done: None)
        written = VideoMetadata.read(target)
        assert (written.upright_width, written.upright_height, written.frame_count) == (640, 360, count)
