import dataclasses
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from sprintsplit.app.library.model import LibraryModel
from sprintsplit.app.main import open_model
from sprintsplit.app.processing.queue import SourceFactory
from sprintsplit.pipeline.source import DetectionsPoseSource, PoseSource
from tests.pipeline.test_pipeline import detections


@pytest.fixture
def make_model(tmp_path: Path) -> Iterator[Callable[..., LibraryModel]]:
    """A library in a temporary folder whose analyses use the given source instead of a pose model."""
    models: list[LibraryModel] = []

    def trimmed(
        path: Path, factor: float | None, frame_range: tuple[int, int] | None, *_: object
    ) -> PoseSource:
        return DetectionsPoseSource(dataclasses.replace(detections(), analysed_range=frame_range))

    def make(source: SourceFactory | None = None) -> LibraryModel:
        model = open_model(tmp_path / "data", source or trimmed)
        models.append(model)
        return model

    yield make
    for model in models:
        model.queue.shutdown()
        model.library.close()  # closing twice is allowed
