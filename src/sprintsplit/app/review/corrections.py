"""The user's changes to the events and joints of one analysis: undoable, saved at once, with everything that
depends on them computed anew."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from datetime import date

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack

from sprintsplit.app.support.errors import UserFacingError, busy, report
from sprintsplit.core.calibration import Calibration
from sprintsplit.core.compute import MetricSummary, summarize
from sprintsplit.core.errors import CoreError
from sprintsplit.core.events import (
    Annotation,
    EventKind,
    EventOverrides,
    EventSet,
    EventSource,
    KeyframeEvent,
)
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.language import tr
from sprintsplit.core.metrics import MetricValue
from sprintsplit.core.model import Joint, Side
from sprintsplit.core.processing import PoseOverrides
from sprintsplit.pipeline.pipeline import Pipeline
from sprintsplit.pipeline.progress import PipelineStage
from sprintsplit.pipeline.result import (
    AnalysisResult,
    load_annotation,
    load_calibration,
    load_overrides,
    load_pose_overrides,
    save_result,
)
from sprintsplit.pipeline.versions import PIPELINE_VERSION
from sprintsplit.storage.errors import StorageError
from sprintsplit.storage.library import AnalysisStatus, Library
from sprintsplit.storage.repository import ANNOTATION, EVENT_OVERRIDES, AnalysisRepository


class Corrections(QObject):
    changed = Signal()
    """The events or the poses changed."""
    failed = Signal(str)
    """A change could not be saved; the message is for the user."""

    def __init__(
        self,
        library: Library,
        repository: AnalysisRepository,
        analysis_id: str,
        result: AnalysisResult,
        is_busy: Callable[[str], bool],
        body_height: float | None = None,
    ) -> None:
        """Raises `StorageError`."""
        super().__init__()
        self._library = library
        self._repository = repository
        self._analysis_id = analysis_id
        self._is_busy = is_busy
        self.body_height = body_height
        """Metres, from the athlete's profile."""
        self.calibration: Calibration | None = None
        """Set with `calibrated` once saved."""
        self.undo_stack = QUndoStack(self)
        self.overrides = EventOverrides()
        self.pose_overrides = PoseOverrides()
        self.annotation: Annotation | None = None
        """Set while the clip is marked as completely checked."""
        self.events = EventSet()
        """The events that count: automatic ones with the corrections."""
        self.values: tuple[MetricValue, ...] = ()
        """Every measured value, computed from `events`."""
        self.figures: dict[str, MetricSummary] = {}
        """Per metric id, computed from `events`."""
        self.result = result
        """With the placed joints; the one copy the review works on."""
        self.reload(result)

    @property
    def editable(self) -> bool:
        """Results from before keyframes existed have to be computed again first."""
        return self.result.manifest.mode is not None

    def reload(self, result: AnalysisResult) -> None:
        """After `result` was replaced (e.g. another athlete): reads the stored corrections and calibration,
        forgets the history, so that undo cannot bring back those of the other one. Raises `StorageError`."""
        self.result = result
        self.overrides = load_overrides(self._repository, self._analysis_id)
        self.pose_overrides = load_pose_overrides(self._repository, self._analysis_id)
        self.calibration = load_calibration(self._repository, self._analysis_id)
        self.annotation = load_annotation(self._repository, self._analysis_id)
        self.undo_stack.clear()
        self._compute()

    # --- Changes ----------------------------------------------------------------------------------------

    def move(self, event: KeyframeEvent, position: int) -> KeyframeEvent | None:
        """Moves `event` to the frame at `position`; the event as it is now, `None` if it was not saved."""
        time, index = self._frame(position)
        if index == event.frame_index:
            return event
        moved = dataclasses.replace(
            event, time=time, frame_index=index, confidence=1.0, source=EventSource.MANUAL
        )
        saved = self._change(tr("Event verschieben", "Move event"), self.overrides.correcting(event, moved))
        return moved if saved else None

    def add(self, kind: EventKind, side: Side | None, position: int) -> KeyframeEvent | None:
        """The added event, `None` if it was not saved."""
        time, index = self._frame(position)
        added = KeyframeEvent(kind, side, time, index, source=EventSource.MANUAL)
        saved = self._change(tr("Event hinzufügen", "Add event"), self.overrides.correcting(None, added))
        return added if saved else None

    def delete(self, event: KeyframeEvent) -> None:
        self._change(tr("Event löschen", "Delete event"), self.overrides.correcting(event, None))

    def revert(self, event: KeyframeEvent) -> None:
        """Back to the automatic result for this event."""
        if event.source is EventSource.MANUAL:
            self._change(tr("Event zurücksetzen", "Reset event"), self.overrides.without(event))

    def revert_all(self) -> None:
        if self.overrides.corrections:
            self._change(tr("Alle Events zurücksetzen", "Reset all events"), EventOverrides())

    def set_joint(self, position: int, joint: Joint, point: Vector2 | None) -> None:
        """Places a joint in a pose frame (image pixels); `None` returns it to the detection."""
        index = self.result.athlete.raw.frames[position].index
        after = self.pose_overrides.setting(index, joint, point)
        if after != self.pose_overrides:
            self._push_poses(tr("Gelenk korrigieren", "Correct joint"), after)

    def revert_joints(self, position: int) -> None:
        """All joints of one frame back to the detection."""
        index = self.result.athlete.raw.frames[position].index
        after = PoseOverrides(tuple(c for c in self.pose_overrides.corrections if c.frame_index != index))
        if after != self.pose_overrides:
            self._push_poses(tr("Gelenke zurücksetzen", "Reset joints"), after)

    def set_checked(self, checked: bool) -> None:
        """Marks the keyframes as they are now as completely checked, or takes the mark away. A later
        correction takes it away too."""
        self._check()
        annotation = Annotation(self.events, date.today()) if checked else None
        try:
            if annotation is None:
                self._repository.remove(ANNOTATION, self._analysis_id)
            else:
                self._repository.save(self._analysis_id, (ANNOTATION, annotation))
        except StorageError as e:
            raise report(e, f"Saving the annotation of {self._analysis_id}") from e
        self.annotation = annotation
        self.changed.emit()

    def undo(self) -> None:
        self._check()
        self.undo_stack.undo()

    def redo(self) -> None:
        self._check()
        self.undo_stack.redo()

    # --- Internals --------------------------------------------------------------------------------------

    def _frame(self, position: int) -> tuple[float, int]:
        """Time and video frame index of the same pose frame: the metrics read the pose by the index."""
        frames = self.result.athlete.processed.frames
        first, end = self.result.detections.analysed_range or (0, len(frames))
        frame = frames[min(max(position, first), end - 1)]
        return frame.time, frame.index

    def _check(self) -> None:
        """Raises `UserFacingError` while the analysis cannot be changed."""
        if self._is_busy(self._analysis_id):
            raise busy()
        try:
            status = self._library.analysis(self._analysis_id).status
        except StorageError as e:
            raise report(e, f"Reading analysis {self._analysis_id}") from e
        if status is not AnalysisStatus.READY or not self.editable:
            raise UserFacingError(
                tr("Bitte die Analyse zuerst neu berechnen.", "Please recalculate the analysis first.")
            )

    def _change(self, text: str, after: EventOverrides) -> bool:
        self._check()
        self.undo_stack.push(_Change(text, self.store, self.overrides, after))
        return self.overrides == after

    def _push_poses(self, text: str, after: PoseOverrides) -> None:
        self._check()
        if self.result.manifest.pipeline_version != PIPELINE_VERSION:
            raise UserFacingError(
                tr("Bitte die Analyse zuerst neu berechnen.", "Please recalculate the analysis first.")
            )
        self.undo_stack.push(_Change(text, self.store_poses, self.pose_overrides, after))

    def store_poses(self, overrides: PoseOverrides) -> bool:
        """Like `store`: post-processing and event detection run again with the placed joints."""
        try:
            updated = Pipeline(self.result.manifest.configuration).recompute(
                self.result, PipelineStage.POST_PROCESS, pose_overrides=overrides
            )
            save_result(
                self._repository,
                self._analysis_id,
                updated,
                PipelineStage.POST_PROCESS,
                pose_overrides=overrides,
            )
        except (CoreError, StorageError) as e:
            self.failed.emit(report(e, f"Saving placed joints of {self._analysis_id}").message)
            return False
        self.result = updated
        self.pose_overrides = overrides
        self._publish()
        return True

    def _publish(self) -> None:
        self._compute()
        self.changed.emit()
        self._update_library()

    def _update_library(self) -> None:
        try:  # the change itself is saved; only the library's copy of the key figures may lag behind
            summary = self.result.summary(self.overrides, self.calibration, self.values)
            self._library.set_summary(self._analysis_id, summary)
        except StorageError as e:
            self.failed.emit(report(e, f"Updating the library of {self._analysis_id}").message)

    def store(self, overrides: EventOverrides) -> bool:
        """Saves and applies `overrides`; `False` (after `failed`) if they could not be saved."""
        marked = self.annotation is not None
        try:
            # First: a mark must never stand for keyframes that were changed after it.
            self._repository.remove(ANNOTATION, self._analysis_id)
            self.annotation = None
            self._repository.save(self._analysis_id, (EVENT_OVERRIDES, overrides))
        except StorageError as e:
            if marked and self.annotation is None:  # the mark is gone, the change is not saved
                self.changed.emit()
            self.failed.emit(report(e, f"Saving corrections of {self._analysis_id}").message)
            return False
        self.overrides = overrides
        self._publish()
        return True

    def _compute(self) -> None:
        self.events = self.result.effective_events(self.overrides)
        self.values = self.result.metrics(self.overrides, self.calibration, self.body_height)
        self.figures = {s.metric: s for s in summarize(self.values)}

    def calibrated(self, calibration: Calibration | None) -> None:
        """The figures with another calibration."""
        self.calibration = calibration
        self._compute()
        self.changed.emit()
        self._update_library()


class _Change[T](QUndoCommand):
    def __init__(self, text: str, store: Callable[[T], bool], before: T, after: T) -> None:
        super().__init__(text)
        self._store = store
        self._before = before
        self._after = after

    def redo(self) -> None:  # also called by `QUndoStack.push`
        if not self._store(self._after):
            self.setObsolete(True)

    def undo(self) -> None:
        if not self._store(self._before):
            self.setObsolete(True)
