"""Exceptions of the pose module.

Messages are for logs and developers; the app maps the exception types to texts for the user.
"""


class PoseError(Exception):
    """Base class of all errors raised by `sprintsplit.pose`."""


class ModelMissingError(PoseError):
    """A model has not been downloaded yet (`sprintsplit models download`)."""


class ModelDownloadError(PoseError):
    """A model could not be downloaded, or the download does not match its checksum."""


class ModelLoadError(PoseError):
    """ONNX Runtime cannot load a model or does not offer the requested execution provider."""


class InferenceError(PoseError):
    """Running a model on an image failed."""
