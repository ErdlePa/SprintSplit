"""Stage `post_process`: the athlete's poses cleaned up and the recording assessed."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sprintsplit.core.camera import CameraSample, camera_moved
from sprintsplit.core.configuration import (
    AnalysisConfiguration,
    ContactSettings,
    PostProcessingSettings,
)
from sprintsplit.core.contacts import alternating_legs, detect_contacts
from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.events import stride_time
from sprintsplit.core.following import AthleteSelection
from sprintsplit.core.identity import Same
from sprintsplit.core.kinematics import RunningDirection
from sprintsplit.core.model import PoseSequence
from sprintsplit.core.processing import PoseOverrides, PosePostProcessor
from sprintsplit.core.quality import RecordingQuality
from sprintsplit.core.serialization import (
    JSONObject,
    read_field,
    read_int,
    read_object,
)
from sprintsplit.core.tracking import RawDetections


def _direction_to_dict(result: JSONObject, direction: RunningDirection | None) -> JSONObject:
    if direction is not None:  # omitted when unknown
        result["direction"] = direction.value
    return result


def _direction_from_dict(obj: Mapping[str, object]) -> RunningDirection | None:
    value = obj.get("direction")
    if value is None:
        return None
    try:
        return RunningDirection(str(value))
    except ValueError:
        raise InvalidDataError(f"unknown running direction {value!r}") from None


@functools.lru_cache(maxsize=1)  # the same for every joint the user places
def _repaired(
    raw: Same[PoseSequence],
    processor: PosePostProcessor,
    direction: RunningDirection | None,
    contacts: ContactSettings | None,
    camera: Same[Sequence[CameraSample]],
) -> tuple[PoseSequence, float | None]:
    """The athlete's poses with labels put right and outliers dropped, and the seconds of a stride."""
    repaired = processor.repaired(raw.value)
    first = processor.finished(repaired)
    # The feet take turns on the ground, which tells legs exchanged for longer than their order does:
    # exchanged before the user's corrections, which were made to the legs as shown.
    exchanged = alternating_legs(first, direction, camera.value, contacts)
    if exchanged:
        repaired = processor.repaired(raw.value, exchanged)
    # Running repeats itself every stride, which the contacts tell.
    return repaired, stride_time(detect_contacts(first, direction, contacts, camera.value))


@dataclass(frozen=True, slots=True)
class AthletePoses:
    """Result of selecting and cleaning up the athlete's poses."""

    track_id: int
    raw: PoseSequence
    processed: PoseSequence
    direction: RunningDirection | None
    quality: RecordingQuality

    @property
    def selection(self) -> AthleteSelection:
        return AthleteSelection(self.track_id, self.raw, self.direction)

    @staticmethod
    def post_process(
        selection: AthleteSelection,
        failed_frames: int,
        settings: PostProcessingSettings | None = None,
        overrides: PoseOverrides | None = None,
        analysed_range: tuple[int, int] | None = None,
        camera: Sequence[CameraSample] = (),
        contacts: ContactSettings | None = None,
    ) -> AthletePoses:
        """Stage `post_process`: cleans up the selected athlete's poses and assesses the recording. `contacts`
        tells the feet's turns and the stride, as stage `detect_events` finds the contacts."""
        settings = settings or PostProcessingSettings()
        processor = PosePostProcessor.configured(settings, selection.raw.frame_rate)
        rated = selection.raw
        if analysed_range is not None:  # outside it nobody was looked for
            rated = dataclasses.replace(rated, frames=rated.frames[slice(*analysed_range)])
        repaired, stride = _repaired(
            Same(selection.raw), processor, selection.direction, contacts, Same(camera)
        )
        processed = processor.finished(repaired, overrides, stride)
        return AthletePoses(
            selection.track_id,
            selection.raw,
            processed,
            selection.direction,
            RecordingQuality.assess(
                rated,
                failed_frames,
                # A camera whose ground was followed carries its calibration along.
                camera_moved(
                    camera,
                    selection.raw.image_width,
                    settings.maximum_camera_drift,
                    settings.maximum_camera_zoom,
                )
                and all(c.ground is None for c in camera),
            ),
        )

    @staticmethod
    def make(
        detections: RawDetections,
        track_id: int | None = None,
        configuration: AnalysisConfiguration | None = None,
    ) -> AthletePoses:
        """Runs `select_athlete` and `post_process`; raises `NoPersonDetectedError` without any person."""
        configuration = configuration or AnalysisConfiguration()
        selection = AthleteSelection.select(detections, track_id, configuration.tracking)
        return AthletePoses.post_process(
            selection,
            detections.failed_frames,
            configuration.post_processing,
            analysed_range=detections.analysed_range,
            camera=detections.camera,
            contacts=configuration.contacts,
        )

    def to_dict(self) -> JSONObject:
        return _direction_to_dict(
            {
                "trackID": self.track_id,
                "raw": self.raw.to_dict(),
                "processed": self.processed.to_dict(),
                "quality": self.quality.to_dict(),
            },
            self.direction,
        )

    @staticmethod
    def from_dict(data: object) -> AthletePoses:
        obj = read_object(data, "AthletePoses")
        return AthletePoses(
            read_int(obj, "trackID"),
            PoseSequence.from_dict(read_field(obj, "raw")),
            PoseSequence.from_dict(read_field(obj, "processed")),
            _direction_from_dict(obj),
            RecordingQuality.from_dict(read_field(obj, "quality")),
        )
