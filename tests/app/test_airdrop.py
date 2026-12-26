import shutil
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from sprintsplit.app.library import airdrop
from sprintsplit.app.library.model import Filter, LibraryModel
from sprintsplit.app.library.run_type import RunTypeDialog
from sprintsplit.app.library.sessions import SessionsView
from sprintsplit.app.library.view import LibraryView
from sprintsplit.storage.library import AnalysisMode
from tests.app.test_library import video


def choose_run_type(monkeypatch: pytest.MonkeyPatch, mode: AnalysisMode | None) -> None:
    """Answers the question "Blockstart or VMax?" with a click on the field; `None` cancels it."""

    def answer(dialog: RunTypeDialog) -> int:
        if mode is None:
            dialog.reject()
        else:
            dialog.buttons[mode].click()
        return dialog.result()

    monkeypatch.setattr(RunTypeDialog, "exec", answer)


def test_airdropped_videos_go_to_the_chosen_athlete(
    qtbot: QtBot, tmp_path: Path, make_model: Callable[..., LibraryModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    agents = {"web.mp4": "Safari", "a.mp4": "sharingd"}
    monkeypatch.setattr(airdrop, "quarantine_agent", lambda path: agents.get(path.name))
    model = make_model()
    athlete = model.save_athlete(None, "Mia", None, "170", "", None)
    session = model.save_session(None, "Training", date(2026, 12, 6))
    model.add_session_athletes(session, [athlete])
    view = SessionsView(model)
    qtbot.addWidget(view)
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    old, clip = video(downloads, "old.mp4"), video(tmp_path, "clip.mp4")
    inbox = view.airdrop
    inbox.folder = downloads
    view.open_session(session)
    view.athletes.setCurrentRow(1)
    choose_run_type(monkeypatch, None)
    view.airdrop_button.click()
    assert not inbox.waiting
    choose_run_type(monkeypatch, AnalysisMode.TOP_SPEED)
    view.airdrop_button.click()
    assert "Mia · VMax · Training" in view.airdrop_title.text()

    # What was there, even renamed, downloads of other programs and incomplete files stay out.
    old.rename(downloads / "renamed.mp4")
    for name in ("web.mp4", "a.mp4"):
        shutil.copy(clip, downloads / name)
    partial = downloads / "partial.mp4"
    partial.write_bytes(clip.read_bytes()[:100])
    (downloads / "IMG_1").mkdir()  # "Alle Fotodaten": a folder per video
    shutil.copy(clip, downloads / "IMG_1" / "b.mp4")
    inbox.poll()
    assert not model.analyses()  # may still be growing
    for _ in range(3):
        inbox.poll()
    records = model.analyses(Filter(athlete, session_id=session))
    assert {r.video_path.name for r in records} == {"a.mp4", "b.mp4"}
    assert {r.mode for r in records} == {AnalysisMode.TOP_SPEED}
    assert {r.given_factor for r in records} == {None}  # slow motion is looked for
    assert "partial.mp4" in inbox.note

    # A transfer that stalled is taken once it is complete, even while another athlete is shown.
    view.athletes.setCurrentRow(0)
    shutil.copyfile(clip, partial)
    for _ in range(2):
        inbox.poll()
    assert len(model.analyses(Filter(athlete, session_id=session))) == 3

    # With "Alle" chosen they belong to nobody yet.
    view.airdrop_button.click()
    assert "Ohne Athlet · VMax · Training" in view.airdrop_title.text()
    shutil.copyfile(clip, downloads / "c.mp4")
    for _ in range(2):
        inbox.poll()
    assert [r.video_path.name for r in model.analyses() if r.athlete_id is None] == ["c.mp4"]

    # The athlete's page filters by type, status and quality.
    page = LibraryView(model, filters=True)
    qtbot.addWidget(page)
    page.set_scope(Filter(athlete))
    assert page.table.rowCount() == 3
    page.mode_filter.buttons()[1].click()  # Blockstart
    assert page.table.rowCount() == 0

    # Without the session there is nothing to import into.
    model.delete_session(session)
    assert not inbox.waiting
    assert "beendet" in view.airdrop_note.text()
