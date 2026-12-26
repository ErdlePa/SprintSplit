import struct
from fractions import Fraction
from pathlib import Path

import av
import av.video.stream
import numpy as np
import pytest

from sprintsplit.video.errors import FrameNotFoundError, VideoOpenError
from sprintsplit.video.metadata import VideoMetadata
from sprintsplit.video.reader import VideoReader
from sprintsplit.video.trim import trim_video
from sprintsplit.video.writer import VideoWriter

CFR = [i / 60 for i in range(12)]
VFR = [i / 30 for i in range(6)] + [5 / 30 + i / 60 for i in range(1, 7)]  # 30 → 60 fps within the clip
TIME_BASE = Fraction(1, 6000)
W, H = 64, 48


def make_video(
    path: Path,
    times: list[float],
    display_rotation: int = 0,
    codec: str = "mpeg4",
    options: dict[str, str] | None = None,
) -> Path:
    """Frame i: noise, a grey centre of 20·i (mod 240) and a white marker top-left in the upright image."""
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=60, options=options or {})
        assert isinstance(stream, av.video.stream.VideoStream)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        stream.time_base = stream.codec_context.time_base = TIME_BASE
        stream.set_display_rotation(display_rotation)
        # Place the marker so that it ends up top-left once the player applies the rotation.
        corner = {0: (0, 0), -90: (-1, 0), 180: (-1, -1), 90: (0, -1)}[display_rotation]
        rng = np.random.default_rng(0)
        for i, t in enumerate(times):
            # Noise around the centre makes the encoder use B-frames and open GOPs like real footage.
            image = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
            image[H // 2 - 8 : H // 2 + 8, W // 2 - 8 : W // 2 + 8] = 20 * i % 240
            rows = slice(0, 8) if corner[0] == 0 else slice(H - 8, H)
            cols = slice(0, 8) if corner[1] == 0 else slice(W - 8, W)
            image[rows, cols] = 255
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = round(t / TIME_BASE), TIME_BASE
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def grey(image: np.ndarray) -> int:
    """The frame number modulo 12 that `make_video` encoded into the image."""
    return round(float(image[H // 2 - 4 : H // 2 + 4, W // 2 - 4 : W // 2 + 4].mean()) / 20) % 12


def test_frames_are_read_upright_with_their_times_wherever_reading_starts(tmp_path: Path) -> None:
    # What `VideoWriter` writes keeps the given times; an unfinished file disappears.
    times = [0.0, 1 / 30, 2 / 30, 2 / 30 + 1 / 60]
    folder = tmp_path / "written"
    folder.mkdir()
    with VideoWriter(folder / "out.mp4", W, H, 30) as writer:
        for i, t in enumerate(times):
            writer.write(np.full((H, W, 3), 40 * i, dtype=np.uint8), t)
        writer.finish()
    assert VideoMetadata.read(folder / "out.mp4").frame_times == pytest.approx(times, abs=1e-4)
    with VideoWriter(folder / "unfinished.mp4", W, H, 30) as writer:
        writer.write(np.zeros((H, W, 3), dtype=np.uint8), 0)
    assert [p.name for p in folder.iterdir()] == ["out.mp4"]

    for times, variable in ((CFR, False), (VFR, True)):
        path = make_video(tmp_path / f"{variable}.mp4", times, options={"g": "4"})
        assert VideoMetadata.read(path).is_variable_frame_rate is variable
        with VideoReader(path) as reader:
            frames = list(reader.frames())
            assert [f.time for f in frames] == pytest.approx(times, abs=1e-6)
            assert [(f.index, grey(f.image)) for f in frames] == [(i, i) for i in range(12)]
            assert [grey(reader.frame(i).image) for i in (9, 2, 11, 0)] == [9, 2, 11, 0]
            assert [grey(f.image) for f in reader.frames(7)] == [7, 8, 9, 10, 11]
            with pytest.raises(FrameNotFoundError):
                reader.frame(12)
    for display_rotation, clockwise in ((0, 0), (-90, 90), (180, 180), (90, 270)):
        with VideoReader(make_video(tmp_path / f"{clockwise}.mp4", CFR[:3], display_rotation)) as reader:
            meta, image = reader.metadata, reader.frame(0).image
        assert meta.rotation == clockwise
        assert image.shape == (meta.upright_height, meta.upright_width, 3)
        assert image[:4, :4].mean() > 200  # marker top-left
        assert image[-4:, -4:].mean() < 200  # noise elsewhere

    # An iPhone's focal length sits in a QuickTime metadata box of the video track.
    def box(kind: bytes, content: bytes) -> bytes:
        return struct.pack(">I", 8 + len(content)) + kind + content

    key = b"com.apple.quicktime.camera.focal_length.35mm_equivalent"
    keys = box(b"keys", bytes(4) + struct.pack(">I", 1) + struct.pack(">I", 8 + len(key)) + b"mdta" + key)
    items = box(b"ilst", box(struct.pack(">I", 1), box(b"data", struct.pack(">II", 1, 0) + b"27")))
    assert VideoMetadata.read(path).focal_length_35mm is None
    with path.open("ab") as file:
        file.write(box(b"moov", box(b"trak", box(b"meta", keys + items))))
    assert VideoMetadata.read(path).focal_length_35mm == 27
    (tmp_path / "x.mp4").write_text("no video")
    with pytest.raises(VideoOpenError):
        VideoMetadata.read(tmp_path / "x.mp4")

    hevc = {"x265-params": "keyint=12:bframes=3:log-level=none"}
    for name, codec, options in (
        ("v.mp4", "libx265", hevc),  # iPhone HEVC: open GOP
        ("v.ts", "libx264", {"g": "12", "bf": "3"}),  # no index: seeking can land past the target
    ):
        path = make_video(tmp_path / name, [i / 60 for i in range(48)], codec=codec, options=options)
        with VideoReader(path) as reader:
            for frame in reader.frames():  # random access must not disturb the iteration
                sought = reader.frame(frame.index)
                assert (sought.index, grey(sought.image)) == (frame.index, frame.index % 12)
    # Cut on the phone: an edit list hides the first frames, which those shown depend on. A copy of any range
    # holds all its frames.
    path = make_video(tmp_path / "cut.mov", [i / 60 for i in range(-5, 43)], codec="libx265", options=hevc)
    with VideoReader(path) as reader:
        shown = [grey(f.image) for f in reader.frames()]
    assert len(shown) == 43
    for first, end in ((0, 4), (0, 43), (10, 18), (20, 30), (38, 43)):
        within = trim_video(path, tmp_path / "copy.mov", first, end)
        with VideoReader(tmp_path / "copy.mov") as reader:
            copied = [grey(f.image) for f in reader.frames()]
        start, stop = within or (0, len(copied))
        assert copied[start:stop] == shown[first:end]
