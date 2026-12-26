"""Exceptions of the video module.

Messages are for logs and developers; the app maps the exception types to texts for the user.
"""


class VideoError(Exception):
    """Base class of all errors raised by `sprintsplit.video`."""


class VideoOpenError(VideoError):
    """The file cannot be opened, is not a video or has no video stream."""


class DecodeError(VideoError):
    """Decoding failed in the middle of the file (e.g. a damaged file)."""


class EncodeError(VideoError):
    """A video could not be written (e.g. a full disk or a folder without write access)."""


class FrameNotFoundError(VideoError):
    """The requested frame index or time is outside the video."""
