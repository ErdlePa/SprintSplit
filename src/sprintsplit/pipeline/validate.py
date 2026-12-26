"""Accuracy report: today's pipeline on annotated analyses, from their stored detections.

An analysis is annotated by correcting its keyframes in the review view, completely by marking them as
checked there.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from sprintsplit.core import validation
from sprintsplit.core.compute import event_angles, measured_view
from sprintsplit.core.errors import CoreError
from sprintsplit.core.events import Annotation, EventKind, EventOverrides, EventSet, KeyframeEvent
from sprintsplit.core.language import decimal_mark, tr
from sprintsplit.core.metrics import EVENT_NAMES
from sprintsplit.core.modes import RUN_NAMES, RunMode
from sprintsplit.core.serialization import JSONObject
from sprintsplit.pipeline.errors import PipelineError
from sprintsplit.pipeline.pipeline import Pipeline
from sprintsplit.pipeline.progress import PipelineStage
from sprintsplit.pipeline.result import (
    MANIFEST,
    AnalysisResult,
    load_calibration,
    load_result,
)
from sprintsplit.pipeline.versions import PIPELINE_VERSION
from sprintsplit.storage.errors import FileMissingError, StorageError
from sprintsplit.storage.repository import ANNOTATION, EVENT_OVERRIDES, AnalysisRepository, StoredFile

logger = logging.getLogger("sprintsplit.pipeline")


@dataclass
class _Errors:
    """What was measured over the clips of one mode."""

    clips: int = 0
    frames: dict[EventKind, list[float]] = field(default_factory=dict)
    milliseconds: dict[EventKind, list[float]] = field(default_factory=dict)
    missed: dict[EventKind, int] = field(default_factory=dict)
    wrong_side: dict[EventKind, int] = field(default_factory=dict)
    contact_time: list[float] = field(default_factory=list)
    takeoff_angle: list[float] = field(default_factory=list)
    deleted: int = 0
    checked: int = 0
    extra: int = 0

    def add(self, result: AnalysisResult, found: validation.Comparison, complete: bool) -> None:
        self.clips += 1
        for manual, automatic in found.matched:
            self.frames.setdefault(manual.kind, []).append(automatic.frame_index - manual.frame_index)
            self.milliseconds.setdefault(manual.kind, []).append(1000 * (automatic.time - manual.time))
        for counts, events in ((self.missed, found.missed), (self.wrong_side, found.wrong_side)):
            for event in events:
                counts[event.kind] = counts.get(event.kind, 0) + 1
        self.contact_time += [1000 * e for e in validation.contact_time_errors(found)]
        self.deleted += found.deleted
        if complete:
            self.checked += 1
            self.extra += found.extra

    def to_dict(self) -> JSONObject:
        keyframes: JSONObject = {
            kind.value: {
                "frames": validation.statistics(self.frames.get(kind, [])),
                "milliseconds": validation.statistics(self.milliseconds.get(kind, [])),
                "missed": self.missed.get(kind, 0),
                "wrongSide": self.wrong_side.get(kind, 0),
            }
            for kind in validation.SCORED
            if kind in self.frames or kind in self.missed or kind in self.wrong_side
        }
        return {
            "clips": self.clips,
            "keyframes": keyframes,
            "contactTimeMilliseconds": validation.statistics(self.contact_time),
            "takeoffAngleDegrees": validation.statistics(self.takeoff_angle),
            "deleted": self.deleted,
            "checkedClips": self.checked,
            "extra": self.extra,
        }


def _takeoff_angle_changes(
    result: AnalysisResult,
    found: validation.Comparison,
    repository: AnalysisRepository,
    analysis_id: str,
) -> list[float]:
    """How much the take-off angle changes when it is read at the automatic instead of the manual frame."""
    mode, direction = result.manifest.mode, result.athlete.direction
    if mode is None or direction is None:
        return []
    view = measured_view(
        result.athlete.processed,
        direction,
        load_calibration(repository, analysis_id),
        result.detections.camera,
        mode=mode,
        contacts=result.effective_events().contacts(),
    )

    def angle(event: KeyframeEvent) -> float | None:
        values = event_angles(view.sequence, view.direction, EventSet((event,)), event, mode, cut=view.cut)
        return next((v.value for v in values if v.metric.endswith(".takeoffAngle")), None)

    changes = []
    for manual, automatic in found.matched:
        if manual.kind not in (EventKind.TOE_OFF, EventKind.FRONT_BLOCK_EXIT):
            continue
        there, here = angle(manual), angle(automatic)
        if there is not None and here is not None:
            changes.append(here - there)
    return changes


def _stored[P: (Annotation, EventOverrides)](file: StoredFile[P], folder: Path) -> P | None:
    """`None` if there is none. Unlike in the app, a file that cannot be read stays where it is: a report
    must not move the user's work out of the way. Raises `StorageError`."""
    try:
        return AnalysisRepository(folder.parent).load(file, folder.name)
    except FileMissingError:
        return None


def _folders(paths: Sequence[Path]) -> list[Path]:
    """Analysis folders themselves, or those inside a given folder (e.g. a library's `analyses`)."""
    folders: list[Path] = []
    for path in paths:
        path = path.resolve()
        if (path / MANIFEST.file_name).is_file():
            folders.append(path)
            continue
        inside = sorted(p.parent for p in path.glob(f"*/{MANIFEST.file_name}"))
        if not inside:
            raise FileMissingError(f"{path} contains no analysis")
        folders += inside
    return list(dict.fromkeys(folders))


def validate(paths: Sequence[Path]) -> JSONObject:
    """Compares today's automatic keyframes of the annotated analyses in `paths` with the manual ones.

    Every analysis is recomputed in memory from its detections, with the default settings. Analyses without
    a hand-set keyframe of a scored kind are left out; those that cannot be read or recomputed are listed as
    skipped. Raises `StorageError` if a path holds no analysis.
    """
    modes: dict[RunMode, _Errors] = {}
    clips: list[JSONObject] = []
    skipped: list[JSONObject] = []
    for folder in _folders(paths):
        repository = AnalysisRepository(folder.parent)
        files = (folder / f.file_name for f in (EVENT_OVERRIDES, ANNOTATION))
        if not any(file.exists() for file in files):
            continue  # never corrected nor checked
        try:
            annotation = _stored(ANNOTATION, folder)
            truth = annotation or _stored(EVENT_OVERRIDES, folder)
            if truth is None or not validation.compare(EventSet(), truth).missed:
                continue
            logger.info("Recomputing %s", folder.name)
            stored = load_result(repository, folder.name)
            result = Pipeline().recompute(stored, from_stage=PipelineStage.SELECT_ATHLETE)
            truth = truth.sped_up(result.manifest.slow_motion_factor / stored.manifest.slow_motion_factor)
            mode = result.manifest.mode
            if mode is None:
                continue
            found = validation.compare(result.events, truth)
            angles = _takeoff_angle_changes(result, found, repository, folder.name)
        except (StorageError, CoreError, PipelineError) as e:
            logger.warning("Skipping %s: %s", folder.name, e)
            skipped.append({"analysis": folder.name, "error": str(e)})
            continue
        errors = modes.setdefault(mode, _Errors())
        errors.add(result, found, annotation is not None)
        errors.takeoff_angle += angles
        frame_errors = [a.frame_index - m.frame_index for m, a in found.matched]
        clips.append(
            {
                "analysis": folder.name,
                "mode": mode.value,
                "frameErrors": validation.statistics(frame_errors),
                "missed": len(found.missed),
                "wrongSide": len(found.wrong_side),
            }
        )
    return {
        "pipelineVersion": PIPELINE_VERSION,
        "modes": {mode.value: errors.to_dict() for mode, errors in modes.items()},
        "clips": clips,
        "skipped": skipped,
    }


def _number(value: float, sign: bool = False) -> str:
    text = f"{value:+.1f}" if sign else f"{value:.1f}"
    return text.replace(".", decimal_mark())


def _cells(stats: JSONObject) -> str:
    if not stats["n"]:
        return "– | – | –"
    median, p90, bias = (float(str(stats[k])) for k in ("median", "p90", "bias"))
    return f"{_number(median)} | {_number(p90)} | {_number(bias, sign=True)}"


def markdown(report: JSONObject) -> str:
    """The report of `validate` as a Markdown document."""
    lines = [
        tr("# Genauigkeitsbericht", "# Accuracy report"),
        "",
        tr(
            f"Pipeline-Version {report['pipelineVersion']}. Verglichen wird die Automatik mit den von Hand "
            "gesetzten Keyframes. Verzerrung: Median mit Vorzeichen, + heißt zu spät bzw. zu groß.",
            f"Pipeline version {report['pipelineVersion']}. The automatic keyframes are compared "
            "with those set by hand. Bias: median with its sign, + means too late or too large.",
        ),
    ]
    modes = report["modes"]
    assert isinstance(modes, dict)
    if not modes:
        lines += ["", tr("Keine annotierten Analysen gefunden.", "No annotated analyses found.")]
    for mode, data in modes.items():
        lines += [
            "",
            f"## {RUN_NAMES[RunMode(mode)]} ({data['clips']} {tr('Clips', 'clips')})",
            "",
            tr(
                "| Keyframe | n | Median Bilder | P90 Bilder | Verzerrung Bilder "
                "| Median ms | P90 ms | Verzerrung ms | nicht gefunden | falsche Seite |",
                "| Keyframe | n | Median frames | P90 frames | Bias frames | Median ms | P90 ms | Bias "
                "ms | not found | wrong side |",
            ),
            "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
        ]
        for kind, row in data["keyframes"].items():
            lines.append(
                f"| {EVENT_NAMES[EventKind(kind)]} | {row['frames']['n']} | {_cells(row['frames'])} | "
                f"{_cells(row['milliseconds'])} | {row['missed']} | {row['wrongSide']} |"
            )
        lines += [
            "",
            tr("| Kennzahl | n | Median | P90 | Verzerrung |", "| Metric | n | Median | P90 | Bias |"),
            "|---|--:|--:|--:|--:|",
        ]
        for name, key in (
            (tr("Kontaktzeit-Fehler (ms)", "Contact time error (ms)"), "contactTimeMilliseconds"),
            (
                tr(
                    "Abdruckwinkel: Änderung durch den Keyframe-Fehler (°)",
                    "Push-off angle: change caused by the keyframe error (°)",
                ),
                "takeoffAngleDegrees",
            ),
        ):
            lines.append(f"| {name} | {data[key]['n']} | {_cells(data[key])} |")
        if data["checkedClips"]:
            lines += [
                "",
                tr(
                    f"Vollständig geprüfte Clips: {data['checkedClips']}, darin zusätzlich erkannte "
                    f"Keyframes: {data['extra']}.",
                    f"Fully checked clips: {data['checkedClips']}, with additional keyframes detected in "
                    f"them: {data['extra']}.",
                ),
            ]
        if data["deleted"]:
            lines += [
                "",
                tr(
                    f"Von Hand gelöschte Keyframes: {data['deleted']} (nicht bewertet).",
                    f"Keyframes deleted by hand: {data['deleted']} (not assessed).",
                ),
            ]
    clips = report["clips"]
    assert isinstance(clips, list)
    if clips:
        lines += [
            "",
            "## Clips",
            "",
            tr(
                "| Analyse | n | Median Bilder | P90 Bilder | Verzerrung Bilder "
                "| nicht gefunden | falsche Seite |",
                "| Analysis | n | Median frames | P90 frames | Bias frames | not found | wrong side |",
            ),
            "|---|--:|--:|--:|--:|--:|--:|",
        ]
        for clip in clips:
            assert isinstance(clip, dict)
            stats = clip["frameErrors"]
            assert isinstance(stats, dict)
            lines.append(
                f"| {str(clip['analysis'])[:8]} | {stats['n']} | {_cells(stats)} | {clip['missed']} | "
                f"{clip['wrongSide']} |"
            )
    skipped = report["skipped"]
    assert isinstance(skipped, list)
    if skipped:
        lines += ["", tr("## Übersprungen", "## Skipped"), ""]
        lines += [f"- {clip['analysis']}: {clip['error']}" for clip in skipped]
    return "\n".join(lines) + "\n"
