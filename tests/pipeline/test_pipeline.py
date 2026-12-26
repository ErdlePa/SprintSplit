import dataclasses
import json
import threading
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from sprintsplit.core.calibration import Calibration, CalibrationSource
from sprintsplit.core.configuration import (
    AnalysisConfiguration,
    ContactSettings,
    PostProcessingSettings,
)
from sprintsplit.core.events import (
    Annotation,
    EventKind,
    EventOverrides,
    EventSet,
    EventSource,
    KeyframeEvent,
)
from sprintsplit.core.geometry import Rect2, Vector2
from sprintsplit.core.model import Joint, Keypoint, PoseCandidate, Side
from sprintsplit.core.modes import RunMode
from sprintsplit.core.quality import QualityIssue
from sprintsplit.core.tracking import PoseTracker, RawDetections
from sprintsplit.pipeline.errors import AnalysisCancelledError
from sprintsplit.pipeline.export import export_raw_data
from sprintsplit.pipeline.pipeline import Pipeline
from sprintsplit.pipeline.progress import CancelToken, PipelineProgress, PipelineStage
from sprintsplit.pipeline.result import load_annotation, load_overrides, load_result, save_result
from sprintsplit.pipeline.source import DetectionsPoseSource, VideoPoseSource, pose_person
from sprintsplit.pipeline.validate import markdown, validate
from sprintsplit.pipeline.versions import PIPELINE_VERSION, STAGE_VERSIONS
from sprintsplit.pose.errors import InferenceError
from sprintsplit.storage.repository import (
    ANNOTATION,
    DETECTIONS,
    EVENT_OVERRIDES,
    EVENTS,
    AnalysisRepository,
)
from tests.golden.snapshot import FIXTURES
from tests.video.test_video import make_video


def person(x: float, height: float) -> PoseCandidate:
    return PoseCandidate(
        {
            Joint.NECK: Keypoint(Vector2(x, 100 + height)),
            Joint.ROOT: Keypoint(Vector2(x, 100 + height / 2)),
            Joint.LEFT_ANKLE: Keypoint(Vector2(x + height / 4, 100)),
        }
    )


def detections() -> RawDetections:
    """A running athlete (track 0), a smaller bystander (track 1) and somebody left without poses."""
    people = tuple((person(100 + 20 * i, 400), person(1500, 150)) for i in range(30))
    unposed = ((Rect2(1000, 100, 1040, 250),),) * 30
    return RawDetections(tuple(i / 60 for i in range(30)), people, 60, 1920, 1080, unposed=unposed)


def test_analysis_is_stored_recomputed_and_exported(tmp_path: Path) -> None:
    seen: list[PipelineProgress] = []
    result = Pipeline().analyze(DetectionsPoseSource(detections()), progress=seen.append)
    assert result.athlete.track_id == 0
    assert seen[-1] == PipelineProgress(PipelineStage.DETECT_EVENTS, 1)
    assert [p.overall for p in seen] == sorted(p.overall for p in seen)

    repository = AnalysisRepository(tmp_path)
    save_result(repository, "a", result)
    assert load_result(repository, "a") == result

    # Corrections are the user's: a new result must not touch them. Older analyses have no events file.
    touchdown = KeyframeEvent(EventKind.TOUCHDOWN, Side.LEFT, 0.1, 3, source=EventSource.MANUAL)
    overrides = EventOverrides().correcting(None, touchdown)
    assert load_overrides(repository, "a") == EventOverrides()
    repository.save("a", (EVENT_OVERRIDES, overrides))
    save_result(repository, "a", result)
    assert load_overrides(repository, "a") == overrides
    (tmp_path / "a" / EVENTS.file_name).unlink()
    assert load_result(repository, "a") == result

    assert Pipeline().stages_to_rerun(result) == ()
    other = Pipeline().recompute(result, track_id=1)
    assert other.athlete.track_id == 1
    smoothing = dataclasses.replace(PostProcessingSettings(), smoothing_enabled=False)
    changed = Pipeline(AnalysisConfiguration(post_processing=smoothing))
    assert changed.stages_to_rerun(other) == (PipelineStage.POST_PROCESS, PipelineStage.DETECT_EVENTS)
    unsmoothed = changed.recompute(other)
    assert unsmoothed.athlete.track_id == 1
    assert unsmoothed.manifest.configuration.post_processing == smoothing

    # An older version may have numbered the tracks differently: the stored poses decide, not the id. Its
    # detections are out of date since pose detection changed, but serve where the video is not looked at.
    old = dataclasses.replace(
        result,
        manifest=dataclasses.replace(result.manifest, pipeline_version=25, stage_versions=None),
        athlete=dataclasses.replace(result.athlete, track_id=1),
    )
    assert not Pipeline().detections_current(old)
    assert Pipeline().detections_current(result)
    updated = Pipeline().recompute(old)
    assert updated.athlete.track_id == 0
    assert updated.manifest.stage_versions == {**STAGE_VERSIONS, PipelineStage.EXTRACT_POSES: 1}
    events = {**STAGE_VERSIONS, PipelineStage.DETECT_EVENTS: 0}
    stale = dataclasses.replace(result, manifest=dataclasses.replace(result.manifest, stage_versions=events))
    assert Pipeline().stages_to_rerun(stale) == (PipelineStage.DETECT_EVENTS,)

    # A whole run without video: events and metrics survive saving, loading and recomputing.
    fixture = (FIXTURES / "unit" / "synthetic-sprint" / "detections.json").read_bytes()
    sprint = Pipeline().analyze(DetectionsPoseSource(AnalysisRepository.decode(DETECTIONS, fixture)))
    assert (sprint.manifest.mode, len(sprint.events.contacts())) == (RunMode.TOP_SPEED, 6)
    save_result(repository, "s", sprint)
    loaded = load_result(repository, "s")
    assert loaded == sprint
    # Equal up to rounding: Python sums stored floats more exactly than the NumPy floats of a fresh run.
    assert sprint.metrics() != ()
    assert [m.value for m in loaded.metrics()] == pytest.approx([m.value for m in sprint.metrics()])
    assert loaded.summary().contact_time == pytest.approx(0.15, abs=0.04)  # hard landings seem longer
    # The library shows a speed only where the lengths can be trusted.
    scale = Calibration.scale(Vector2(0, 0), Vector2(100, 0), 1, 0, 1920, 1080)
    speed = next(m.value for m in loaded.metrics(None, scale) if m.metric == "topSpeed.run.topSpeed")
    assert loaded.summary(calibration=scale).top_speed == speed
    guessed = loaded.summary(calibration=dataclasses.replace(scale, source=CalibrationSource.BODY_HEIGHT))
    assert (guessed.top_speed, guessed.measured_height) == (None, None)
    as_start = Pipeline().recompute(loaded.requesting(RunMode.BLOCK_START), PipelineStage.DETECT_EVENTS)
    assert as_start.athlete is loaded.athlete
    assert (as_start.manifest.mode, as_start.events.events) == (RunMode.BLOCK_START, ())
    stricter = AnalysisConfiguration(contacts=ContactSettings(minimum_duration=0.2))
    assert Pipeline(stricter).recompute(loaded).events.events == ()
    # The accuracy report compares today's keyframes with the hand-set ones: one moved, one the detection
    # does not find, one that is only there for the other foot, and a deleted one, which is not judged.
    first, second, third = sprint.events.of(EventKind.TOUCHDOWN)[:3]
    assert first.side is not None
    assert second.side is not None
    manual = EventSource.MANUAL
    moved = dataclasses.replace(
        first, frame_index=first.frame_index - 2, time=first.time - 2 / 60, source=manual
    )
    swapped = dataclasses.replace(second, side=second.side.opposite, source=manual)
    lost = KeyframeEvent(EventKind.TOE_OFF, Side.LEFT, 99, 5940, source=manual)
    annotated = EventOverrides().correcting(first, moved).correcting(None, swapped)
    annotated = annotated.correcting(None, lost).correcting(third, None)
    repository.save("s", (EVENT_OVERRIDES, annotated))
    repository.save("broken", (EVENT_OVERRIDES, annotated))  # without detections: must not end the report
    stored = {p.name: p.read_bytes() for p in (tmp_path / "s").iterdir()}
    (tmp_path / "broken" / "analysis.json").write_text("{", encoding="utf-8")
    report = validate([tmp_path])  # also finds "a", with its one hand-set touchdown
    assert {p.name: p.read_bytes() for p in (tmp_path / "s").iterdir()} == stored
    found = report["modes"]["topSpeed"]  # type: ignore[index]
    touchdowns = found["keyframes"]["touchdown"]
    assert touchdowns["frames"] == {"n": 1, "median": 2, "p90": 2, "bias": 2}
    assert (touchdowns["wrongSide"], found["keyframes"]["toeOff"]["missed"]) == (1, 1)
    assert (found["clips"], found["deleted"]) == (2, 1)
    assert [clip["analysis"] for clip in report["skipped"]] == ["broken"]  # type: ignore[attr-defined]
    assert "## VMax (2 Clips)" in markdown(report)

    # Marked as completely checked, every keyframe counts as it was then, and what else is found is too much.
    checked = EventSet(tuple(e for e in sprint.events.events if e != first))
    repository.save("s", (ANNOTATION, Annotation(checked, date(2026, 12, 16))))
    export_raw_data(tmp_path / "s", tmp_path / "checked")
    exported = (tmp_path / "checked" / ANNOTATION.file_name).read_bytes()
    assert AnalysisRepository.decode(ANNOTATION, exported).events == checked
    found = validate([tmp_path / "s"])["modes"]["topSpeed"]  # type: ignore[index]
    assert (found["checkedClips"], found["extra"]) == (1, 1)
    assert found["keyframes"]["touchdown"]["frames"] == {"n": 5, "median": 0, "p90": 0, "bias": 0}

    # A file the report cannot read stays where it is.
    (tmp_path / "s" / ANNOTATION.file_name).write_text('{"schemaVersion": 99}', encoding="utf-8")
    assert [clip["analysis"] for clip in validate([tmp_path / "s"])["skipped"]] == ["s"]  # type: ignore[attr-defined]

    repository.save("s", (EVENT_OVERRIDES, overrides))
    save_result(repository, "s", sprint, PipelineStage.SELECT_ATHLETE, reset_overrides=True)
    assert load_overrides(repository, "s") == EventOverrides()
    assert load_annotation(repository, "s") is None  # it was the other athlete's

    detections_file = tmp_path / "a" / DETECTIONS.file_name
    export_raw_data(tmp_path / "a", tmp_path / "fixture")
    assert (tmp_path / "fixture" / DETECTIONS.file_name).read_bytes() == detections_file.read_bytes()
    metadata = json.loads((tmp_path / "fixture" / "metadata.json").read_text(encoding="utf-8"))
    assert (metadata["formatVersion"], metadata["pipelineVersion"]) == (1, PIPELINE_VERSION)


class FakeEstimator:
    """A sprinter and a small bystander standing far off; the person search fails on the third image."""

    at_once = 1

    def __init__(self) -> None:
        self.calls = 0
        """Runs of the person search."""

    def persons(self, image: NDArray[np.uint8]) -> list[Rect2]:
        self.calls += 1
        if self.calls == 3:
            raise InferenceError("broken frame")
        people = (person(10 + 20 * self.calls, 40), person(1000, 20))
        return [box for p in people if (box := p.bounding_box) is not None]

    def poses(self, image: NDArray[np.uint8], boxes: Sequence[Rect2]) -> list[PoseCandidate]:
        return [person(box.min_x, box.height) for box in boxes]


def test_video_is_analysed_in_real_time_and_can_be_cancelled(tmp_path: Path) -> None:
    video = make_video(tmp_path / "v.mp4", [i / 60 for i in range(30)])

    result = Pipeline().analyze(VideoPoseSource(video, FakeEstimator(), slow_motion_factor=4))

    assert result.detections.times == pytest.approx([i / 240 for i in range(30)])
    assert result.detections.frame_rate == pytest.approx(240)
    assert result.detections.failed_frames == 1
    # Only the sprinter gets poses; the bystander keeps the box, for the user to pick them after all.
    assert [len(p) for p in result.detections.detections][:4] == [1, 1, 0, 1]
    assert [len(b) for b in result.detections.unposed][:4] == [1, 1, 0, 1]
    bystander = result.detections.unposed_track(Vector2(1000, 110), 5, PoseTracker())
    assert len(bystander) == 29
    poses = pose_person(video, FakeEstimator(), {5: bystander[5]}, lambda _: None, CancelToken())
    posed = result.detections.posing({5: [(bystander[5], poses[5])]})
    assert ([len(p) for p in posed.detections][5], posed.unposed[5]) == (2, ())
    # The athlete of an earlier analysis keeps their poses: the user may have picked them.
    again = VideoPoseSource(video, FakeEstimator(), previous_athlete=[person(1000, 20)] * 30)
    assert not any(again.extract_poses(lambda _: None, CancelToken()).detections.unposed)
    assert result.manifest.video is not None
    assert (result.manifest.video.width, result.manifest.slow_motion_factor) == (64, 4)

    # Only the chosen frames reach the model; there is still one entry per frame of the video.
    estimator = FakeEstimator()
    estimator.calls = 3  # past its failing call
    trimmed = Pipeline().analyze(VideoPoseSource(video, estimator, frame_range=(4, 9)))
    assert estimator.calls == 8
    assert [len(p) for p in trimmed.detections.detections][:12] == [0] * 4 + [2] * 5 + [0] * 3
    assert (trimmed.detections.analysed_range, trimmed.detections.failed_frames) == ((4, 9), 0)
    assert trimmed.athlete.quality.coverage == 1  # rated on the range only
    # The background is followed from the first frame on; this video is too small to match anything.
    assert [c.frame_index for c in result.detections.camera][:1] == [0]
    assert QualityIssue.CAMERA_MOVES not in result.athlete.quality.issues
    assert RawDetections.from_dict(result.detections.to_dict()) == result.detections

    cancel, estimator = CancelToken(), FakeEstimator()

    def stop_after_first_frame(progress: PipelineProgress) -> None:
        if progress.fraction > 0:
            cancel.cancel()

    with pytest.raises(AnalysisCancelledError):
        Pipeline().analyze(VideoPoseSource(video, estimator), progress=stop_after_first_frame, cancel=cancel)
    assert estimator.calls <= 4  # that one and those begun ahead of it
    assert not [t for t in threading.enumerate() if t.name.startswith("inference")]
