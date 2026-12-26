"""Metadata of a video file: size, rotation, frame rates, exact frame times, recording device.

All times are file seconds (before slow-motion correction), measured from the first frame and taken from the
presentation timestamps, never from index ÷ frame rate.
"""

from __future__ import annotations

import logging
import statistics
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import av
import av.container
import av.error

from sprintsplit.video.errors import VideoOpenError

logger = logging.getLogger("sprintsplit.video")

VFR_TOLERANCE = 0.25
"""Frame intervals deviating more than this share from their median indicate a variable frame rate.

iPhones jitter by one tick (10 or 11 ticks of 1/600 s at 60 fps); that is no frame-rate change."""
FOCAL_TAG = "com.apple.quicktime.camera.focal_length.35mm_equivalent"


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Everything known about a video before decoding it."""

    path: Path
    width: int
    """Coded width in pixels, before rotation."""
    height: int
    rotation: int
    """Degrees (0, 90, 180, 270) the coded image must be turned clockwise to be upright (display matrix)."""
    nominal_frame_rate: float
    """Frame rate the container declares, frames per file second."""
    frame_times: tuple[float, ...]
    """Presentation time of every frame in file seconds, from the first frame (0)."""
    device: str | None
    """Recording device, e.g. "Apple iPhone 13", if the file says so."""
    creation_time: str | None
    """Recording date as stored in the file (ISO 8601)."""
    focal_length_35mm: float | None = None
    """The lens's focal length as on 35-mm film (millimetres), if the file says so (Apple devices)."""

    @property
    def upright_width(self) -> int:
        return self.height if self.rotation in (90, 270) else self.width

    @property
    def upright_height(self) -> int:
        return self.width if self.rotation in (90, 270) else self.height

    @property
    def frame_count(self) -> int:
        return len(self.frame_times)

    @property
    def duration(self) -> float:
        """File seconds from the first frame to the end of the last one."""
        if not self.frame_times:
            return 0.0
        return self.frame_times[-1] + (1 / self.mean_frame_rate if self.mean_frame_rate > 0 else 0.0)

    @property
    def mean_frame_rate(self) -> float:
        """Frames per file second, averaged over the clip."""
        span = self.frame_times[-1] - self.frame_times[0] if self.frame_times else 0.0
        return (len(self.frame_times) - 1) / span if span > 0 else self.nominal_frame_rate

    @property
    def is_variable_frame_rate(self) -> bool:
        intervals = [b - a for a, b in zip(self.frame_times, self.frame_times[1:], strict=False)]
        if len(intervals) < 2:
            return False
        median = statistics.median(intervals)
        return any(abs(i - median) > VFR_TOLERANCE * median for i in intervals)

    @staticmethod
    def read(path: Path) -> VideoMetadata:
        """Reads the container and all packet timestamps (no decoding) plus the first frame's rotation."""
        try:
            with av.open(str(path)) as container:
                return scan(container, path).metadata
        except (av.error.FFmpegError, OSError) as e:
            logger.error("Cannot read metadata of %s: %s", path, e)
            raise VideoOpenError(f"cannot read {path}: {e}") from e


@dataclass(frozen=True, slots=True)
class Scan:
    """Result of reading a container once: the metadata and the timestamps `VideoReader` seeks by."""

    metadata: VideoMetadata
    pts: list[int]
    """Presentation timestamps of all shown frames (stream time base), sorted and unique."""
    keyframe_pts: list[int]
    """Presentation timestamps of the keyframes, sorted; also of one an edit list hides (a clip trimmed on the
    phone), which the first frames shown depend on."""


def scan(container: av.container.InputContainer, path: Path) -> Scan:
    """Demuxes all packets of the first video stream; raises `VideoOpenError` if there is nothing to show."""
    if not container.streams.video:
        raise VideoOpenError(f"{path} has no video stream")
    stream = container.streams.video[0]
    time_base = stream.time_base
    if time_base is None:
        raise VideoOpenError(f"{path}: video stream without time base")
    # Discarded packets lie before the start of an edit list (trimmed clips); the decoder never shows them.
    packets = [(p.pts, p.is_keyframe, p.is_discard) for p in container.demux(stream) if p.pts is not None]
    shown = [t for t, _, hidden in packets if not hidden]
    pts = sorted(set(shown))
    if len(pts) < len(shown):
        logger.warning("%s: %d frames share a timestamp; keeping one each", path, len(shown) - len(pts))
    if not pts:
        raise VideoOpenError(f"{path} contains no video frames")
    container.seek(pts[0], stream=stream)
    first = next(container.decode(stream), None)
    if first is None:
        raise VideoOpenError(f"{path}: no frame could be decoded")
    tags = container.metadata
    rate = stream.guessed_rate or stream.average_rate
    metadata = VideoMetadata(
        path=path,
        width=stream.width,
        height=stream.height,
        rotation=round(-first.rotation / 90) % 4 * 90,
        nominal_frame_rate=float(rate) if rate else 0.0,
        frame_times=tuple(float((t - pts[0]) * time_base) for t in pts),
        device=_device(tags),
        creation_time=tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time"),
        focal_length_35mm=_focal_length(path),
    )
    return Scan(metadata, pts, sorted(t for t, key, _ in packets if key))


def _focal_length(path: Path) -> float | None:
    """Apple's 35-mm equivalent focal length. It sits in a `meta` box of its own in `moov` that FFmpeg does
    not read, so the boxes are walked here; `None` if there is none or the file is not as expected."""
    try:
        with path.open("rb") as file:
            values = _quicktime_keys(file)
    except (OSError, struct.error, UnicodeDecodeError, ValueError):
        logger.debug("No focal length in %s", path, exc_info=True)
        return None
    try:
        value = float(values[FOCAL_TAG])
    except (KeyError, ValueError):
        return None
    return value if value > 0 else None


def _boxes(file: BinaryIO, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    """Type, content start and end of the boxes between `start` and `end`."""
    at = start
    while at + 8 <= end:
        file.seek(at)
        size, kind = struct.unpack(">I4s", file.read(8))
        header = 8
        if size == 1:
            (size,) = struct.unpack(">Q", file.read(8))
            header = 16
        elif size == 0:
            size = end - at
        if size < header:
            return
        yield kind, at + header, at + size
        at += size


def _quicktime_keys(file: BinaryIO) -> dict[str, str]:
    """The text values of the `keys`/`ilst` metadata in `moov`, its tracks and its user data (QuickTime
    metadata boxes; FFmpeg writes them into the user data)."""
    file.seek(0, 2)
    values: dict[str, str] = {}
    metas = []
    for kind, start, end in _boxes(file, 0, file.tell()):
        if kind != b"moov":
            continue
        for box, box_start, box_end in _boxes(file, start, end):
            if box == b"meta":
                metas.append((box_start, box_end))
            elif box in (b"trak", b"udta"):  # Apple puts the camera's keys with the video track
                metas += [(s, e) for inner, s, e in _boxes(file, box_start, box_end) if inner == b"meta"]
    for meta_start, meta_end in metas:
        file.seek(meta_start)
        if file.read(4) == bytes(4):  # a full box: version and flags first (as MP4 has it), no box
            meta_start += 4
        keys: list[str] = []
        items: dict[int, str] = {}
        for box, box_start, box_end in _boxes(file, meta_start, meta_end):
            if box == b"keys":
                file.seek(box_start + 4)
                (count,) = struct.unpack(">I", file.read(4))
                for _ in range(count):
                    size, _namespace = struct.unpack(">I4s", file.read(8))
                    keys.append(file.read(size - 8).decode())
            elif box == b"ilst":
                for index, item_start, item_end in _boxes(file, box_start, box_end):
                    for data, data_start, data_end in _boxes(file, item_start, item_end):
                        file.seek(data_start)
                        (kind_of_value,) = struct.unpack(">I", file.read(4))
                        if data == b"data" and kind_of_value & 0xFFFFFF == 1:  # UTF-8 text
                            file.seek(data_start + 8)
                            items[int.from_bytes(index)] = file.read(data_end - data_start - 8).decode()
        values.update({keys[i - 1]: v for i, v in items.items() if 0 < i <= len(keys)})
    return values


def _device(tags: dict[str, str]) -> str | None:
    make = tags.get("com.apple.quicktime.make") or tags.get("make")
    model = tags.get("com.apple.quicktime.model") or tags.get("model")
    return " ".join(t for t in (make, model) if t) or None
