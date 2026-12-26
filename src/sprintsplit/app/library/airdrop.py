"""Waits for videos sent by AirDrop and imports each into a session, for one of its athletes or for nobody
yet. macOS only.

macOS has no interface for receiving AirDrop; it puts the files into "Downloads", so that folder is watched.
"""

import ctypes
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QStandardPaths, QTimer, Signal

from sprintsplit.app.library.model import VIDEO_SUFFIXES, LibraryModel, inspect_video
from sprintsplit.app.support.errors import UserFacingError
from sprintsplit.app.support.texts import MODE_NAMES, NO_ATHLETE
from sprintsplit.core.language import tr
from sprintsplit.storage.library import AnalysisMode

logger = logging.getLogger("sprintsplit.ui")

AIRDROP_SUPPORTED: bool = sys.platform == "darwin"
_AIRDROP_AGENT = "sharingd"
_INTERVAL_MS = 1000

type _State = tuple[int, int]
"""Size and modification time: unchanged between two looks means that the file is complete."""


def quarantine_agent(path: Path) -> str | None:
    """The program macOS noted as the source of a received file ("flags;time;agent;id"), if any."""
    if not AIRDROP_SUPPORTED:
        return None
    buffer = ctypes.create_string_buffer(1024)
    size = ctypes.CDLL(None).getxattr(
        os.fsencode(path), b"com.apple.quarantine", buffer, ctypes.c_size_t(len(buffer)), 0, 0
    )
    fields = buffer.raw[: max(size, 0)].decode(errors="replace").split(";")
    return fields[2] if len(fields) > 2 else None


@dataclass(frozen=True)
class _Target:
    session_id: str
    athlete_id: str | None
    mode: AnalysisMode


class AirDropInbox(QObject):
    """Keeps waiting after a video, as one AirDrop often brings several, until `stop` or another target."""

    changed = Signal()

    def __init__(self, model: LibraryModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.folder = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation))
        self.title = ""
        """Whom the videos are for."""
        self.note = ""
        """What happened last: a video received or a problem."""
        self._target: _Target | None = None
        self._received = 0
        self._known: set[int] = set()
        """Inodes of what was there before and of the videos imported; renaming a file keeps its inode."""
        self._states: dict[int, _State] = {}
        self._tried: dict[int, _State] = {}
        """Files refused; tried again only once they change, e.g. when a stalled transfer goes on."""
        self._timer = QTimer(self)
        self._timer.setInterval(_INTERVAL_MS)
        self._timer.timeout.connect(self.poll)
        model.changed.connect(self._update_target)

    @property
    def waiting(self) -> bool:
        return self._target is not None

    @property
    def mode(self) -> AnalysisMode | None:
        """What the videos are imported as; `None` while not waiting."""
        return None if self._target is None else self._target.mode

    def wait_for(self, session_id: str, athlete_id: str | None, mode: AnalysisMode) -> None:
        """Imports the videos arriving from now on for this athlete, `None` to assign them later; replaces an
        earlier target."""
        self.stop()
        try:
            self._known = {p.stat(follow_symlinks=False).st_ino for p in self.folder.iterdir()}
        except OSError as e:
            raise self._unreadable(e) from e
        self._states, self._tried, self._received = {}, {}, 0
        self._target = _Target(session_id, athlete_id, mode)
        self._timer.start()
        self._update_target()

    def stop(self, note: str = "") -> None:
        self._timer.stop()
        self._target = None
        self.title, self.note = "", note
        self.changed.emit()

    def poll(self) -> None:
        """Imports the new videos that did not change since the last look."""
        target = self._target
        if target is None:
            return
        try:
            videos = self._new_videos()
        except OSError as e:
            self.stop(self._unreadable(e).message)
            return
        for inode, (path, state) in videos.items():
            settled = self._states.get(inode) == state
            self._states[inode] = state
            if not settled or self._tried.get(inode) == state:
                continue
            self._tried[inode] = state
            if quarantine_agent(path) not in (None, _AIRDROP_AGENT):
                continue  # a download of a browser, for example
            candidate = inspect_video(path)
            if not candidate.usable:
                self._tell(f"{path.name}: {candidate.error}")
                continue
            try:
                self.model.import_videos(
                    [path], target.athlete_id, target.mode, None, session_id=target.session_id
                )
            except UserFacingError as e:
                self._tell(e.message)
                continue
            self._known.add(inode)
            self._received += 1
            count = (
                tr("1 Video", "1 video")
                if self._received == 1
                else tr(f"{self._received} Videos", f"{self._received} videos")
            )
            self._tell(tr(f"{count} empfangen, zuletzt {path.name}", f"{count} received, last {path.name}"))

    def _new_videos(self) -> dict[int, tuple[Path, _State]]:
        """By inode. With "Alle Fotodaten" the iPhone sends a folder per video: looks into new folders too."""
        found = {}
        for entry in sorted(self.folder.iterdir()):
            try:
                if entry.stat(follow_symlinks=False).st_ino in self._known:
                    continue
                # A folder with a suffix is a transfer in progress ("x.mov.download").
                inside = sorted(entry.iterdir()) if entry.is_dir() and not entry.suffix else [entry]
                for path in inside:
                    info = path.stat()
                    hidden = path.name.startswith(".")
                    if hidden or path.suffix.lower() not in VIDEO_SUFFIXES or not path.is_file():
                        continue
                    if info.st_ino not in self._known:
                        found[info.st_ino] = (path, (info.st_size, info.st_mtime_ns))
            except OSError as e:  # moved away meanwhile
                logger.info("Skipping %s: %s", entry, e)
        return found

    def _update_target(self) -> None:
        """Follows renamed athletes and sessions; ends when the athlete has left the session or it is gone."""
        target = self._target
        if target is None:
            return
        session = next((s for s in self.model.sessions() if s.id == target.session_id), None)
        if session is None:
            self.stop(
                tr(
                    "AirDrop beendet: Die Session gibt es nicht mehr.",
                    "AirDrop stopped: the session no longer exists.",
                )
            )
            return
        names = {a.id: a.name for a in self.model.session_athletes(session.id)}
        name = str(NO_ATHLETE) if target.athlete_id is None else names.get(target.athlete_id)
        if name is None:
            self.stop(
                tr(
                    "AirDrop beendet: Der Athlet ist nicht mehr in der Session.",
                    "AirDrop stopped: the athlete is no longer in the session.",
                )
            )
            return
        self.title = f"{name} · {MODE_NAMES[target.mode]} · {session.name}"
        self.changed.emit()

    def _tell(self, note: str) -> None:
        self.note = note
        self.changed.emit()

    def _unreadable(self, error: OSError) -> UserFacingError:
        logger.error("Reading %s failed", self.folder, exc_info=error)
        return UserFacingError(
            tr(
                "Kein Zugriff auf „Downloads“. Bitte in den Systemeinstellungen unter „Datenschutz & "
                "Sicherheit → Dateien und Ordner“ erlauben.",
                "No access to “Downloads”. Please allow it in the system settings under “Privacy & "
                "Security → Files and Folders”.",
            )
        )
