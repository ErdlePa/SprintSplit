"""A shorter copy of a video, without encoding it anew: the frames are copied as they are.

A copy can only start at a key frame (the frames between depend on it), so it starts at the last one before
the first frame wanted (frames shown before it but decoded after it are left out: they need the ones before)
and ends at a key frame after the last one; where the frames wanted lie
within the copy is returned. The recording's metadata (time, device, rotation, Apple's focal length) goes
with it.
"""

from __future__ import annotations

import bisect
import logging
from pathlib import Path

import av

from sprintsplit.video.errors import EncodeError, VideoOpenError
from sprintsplit.video.metadata import FOCAL_TAG, scan

logger = logging.getLogger("sprintsplit.video")


def trim_video(source: Path, target: Path, first: int, end: int) -> tuple[int, int] | None:
    """Copies the frames `first` to `end` (exclusive; as `VideoMetadata.frame_times` counts them) of
    `source` to `target`, with the few around them up to the key frames, and returns where they lie in the
    copy (`None`: the copy holds just them). Raises `VideoOpenError` if `source` cannot be read,
    `EncodeError` if no copy can be written."""
    partial = target.with_name(target.name + ".part")
    try:
        with av.open(str(source)) as reader:
            found = scan(reader, source)
        shown, keys = found.pts, found.keyframe_pts
        if not 0 <= first < end <= len(shown):
            raise EncodeError(f"frames {first} to {end} are not in {source}")
        start = keys[max(0, bisect.bisect_right(keys, shown[first]) - 1)]
        following = bisect.bisect_right(keys, shown[end - 1])
        stop = keys[following] if following < len(keys) else None
        wanted = set(shown[first:end])
        with av.open(str(source)) as reader:  # from its beginning: a seek may land behind the key frame
            stream = reader.streams.video[0]
            copied: list[int] = []
            with av.open(
                str(partial), "w", format="mov", options={"movflags": "use_metadata_tags"}
            ) as writer:
                writer.metadata.update(reader.metadata)
                focal = found.metadata.focal_length_35mm
                if focal is not None:  # Apple keeps it with the track, where FFmpeg neither reads nor writes
                    writer.metadata[FOCAL_TAG] = str(focal)
                copy = writer.add_stream_from_template(stream)
                copy.metadata.update(stream.metadata)
                began = False
                for packet in reader.demux(stream):
                    if packet.pts is None:
                        continue
                    began = began or (packet.is_keyframe and packet.pts == start)
                    if not began or packet.pts < start:  # hidden ones stay: others may need them
                        continue  # shown before the key frame, it needs the frames before it (open GOP)
                    if stop is not None and packet.is_keyframe and packet.pts >= stop and not wanted:
                        break  # not before: frames shown just before a key frame may be stored after it
                    copied.append(packet.pts)
                    wanted.discard(packet.pts)
                    packet.pts -= start  # else the copy hides what lies before 0
                    if packet.dts is not None:
                        packet.dts -= start
                    packet.stream = copy
                    writer.mux(packet)
        order = sorted(copied)
        if wanted:
            raise EncodeError(f"the copy of {source} lacks frames {first} to {end}")
        partial.replace(target)
    except (av.FFmpegError, ValueError) as e:  # ValueError: a codec the copy cannot hold
        partial.unlink(missing_ok=True)
        raise EncodeError(f"cannot copy part of {source} to {target}: {e}") from e
    except OSError as e:
        partial.unlink(missing_ok=True)
        raise EncodeError(f"cannot write {target}: {e}") from e
    except (EncodeError, VideoOpenError):
        partial.unlink(missing_ok=True)
        raise
    logger.info("Copied frames %d to %d of %s to %s (%d frames)", first, end, source, target, len(order))
    within = order.index(shown[first]), order.index(shown[end - 1]) + 1
    return None if within == (0, len(order)) else within
