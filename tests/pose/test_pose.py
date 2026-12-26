import hashlib
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sprintsplit.core.configuration import DetectionSettings
from sprintsplit.core.geometry import Rect2
from sprintsplit.core.model import Joint
from sprintsplit.pose import models, rtmpose
from sprintsplit.pose.errors import ModelDownloadError


class FakeSession:
    def __init__(self, *outputs: np.ndarray) -> None:
        self.outputs = list(outputs)
        self.inputs: list[np.ndarray] = []

    def get_inputs(self) -> list[Any]:
        return [type("Input", (), {"name": "input"})]

    def run(self, names: None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.inputs.append(feed["input"])
        return self.outputs


def test_joints_are_mapped_back_into_the_upright_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """Detector letterbox → box → padded 3:4 crop → SimCC bins → image pixels with y up."""
    # A 640x480 image is halved for the detector; one person at (100, 40)-(250, 440), one below the threshold.
    dets = np.array([[[50, 20, 125, 220, 0.9], [0, 0, 10, 10, 0.1]]], dtype=np.float32)
    simcc_x = np.zeros((1, 26, 384), dtype=np.float32)
    simcc_y = np.zeros((1, 26, 512), dtype=np.float32)
    simcc_x[0, :, 192] = simcc_y[0, :, 256] = 0.8  # every joint in the middle of the crop …
    simcc_x[0, 15] = 0
    simcc_x[0, 15, 0], simcc_y[0, 15] = 1.4, 0  # … except the left ankle: top-left corner, score above 1
    simcc_y[0, 15, 0] = 1.4
    sessions = {"det": FakeSession(dets, np.zeros((1, 2))), "pose": FakeSession(simcc_x, simcc_y)}
    monkeypatch.setattr(
        rtmpose, "_session", lambda path, *_: sessions["det" if "det" in path.name else "pose"]
    )
    monkeypatch.setattr(models.Model, "require", lambda self, directory=None: Path(self.name))
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[..., 0] = 200  # red

    (person,) = rtmpose.RtmPoseEstimator(DetectionSettings(tile_share=0)).estimate(image)

    middle = person[Joint.ROOT]
    assert middle is not None
    assert (middle.position.x, middle.position.y) == pytest.approx((175, 480 - 240))
    assert middle.confidence == pytest.approx(0.8)
    ankle = person[Joint.LEFT_ANKLE]
    assert ankle is not None
    assert ankle.confidence == 1
    # The box (150x400) padded by 25 % is 500 px high, hence 375 px wide at 3:4.
    assert (ankle.position.x, ankle.position.y) == pytest.approx((175 - 375 / 2, 480 - (240 - 500 / 2)))
    assert Joint.RIGHT_HEEL in person.joints
    assert len(person.joints) == 25  # the head point is dropped
    detector_input = sessions["det"].inputs[0]
    assert detector_input.shape == (1, 3, 320, 320)
    assert detector_input[0, 2, 10, 10] > 1 > detector_input[0, 0, 10, 10]  # BGR: red is the last channel
    pose_input = sessions["pose"].inputs[0]
    assert pose_input.shape == (1, 3, 256, 192)
    assert pose_input[0, 0, 128, 96] > 1 > pose_input[0, 2, 128, 96]  # RGB

    # Two tiles of 384 px, the second from x = 256: whom only the first sees is found where they are in the
    # whole picture; somebody cut off at a tile's inner border is left to the other looks.
    nobody = np.zeros((1, 1, 5), dtype=np.float32)
    cut = np.array([[[0, 20, 60, 220, 0.8]]], dtype=np.float32)
    # A part of the person, in a box of its own, is dropped.
    part = np.array([[[50, 20, 125, 220, 0.9], [60, 100, 120, 215, 0.4]]], dtype=np.float32)
    looks = iter([nobody, part, cut])
    monkeypatch.setattr(sessions["det"], "run", lambda names, feed: [next(looks)])
    assert rtmpose.RtmPoseEstimator().persons(image) == [Rect2(75, 150, 187.5, 450)]  # from the first tile


def test_download_keeps_only_a_model_with_the_right_checksum(tmp_path: Path) -> None:
    archive = tmp_path / "model.zip"
    with zipfile.ZipFile(archive, "w") as content:
        content.writestr("20230831/model/end2end.onnx", b"weights")
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    cache = tmp_path / "cache"

    with pytest.raises(ModelDownloadError):
        models.download(models.Model("m", archive.as_uri(), "0" * 64), cache)
    assert not list(cache.iterdir())

    def stop() -> None:
        raise KeyboardInterrupt  # stands for any way of cancelling

    with pytest.raises(KeyboardInterrupt):
        models.download(models.Model("m", archive.as_uri(), checksum), cache, check=stop)
    assert not list(cache.iterdir())
    assert models.download(models.Model("m", archive.as_uri(), checksum), cache).read_bytes() == b"weights"
    assert [p.name for p in cache.iterdir()] == ["m.onnx"]
