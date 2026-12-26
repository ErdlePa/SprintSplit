"""Exceptions of the persistence layer.

Messages are for logs and developers; the app maps the exception types to texts for the user.
"""


class StorageError(Exception):
    """Base class of all errors raised by `sprintsplit.storage`."""


class FileMissingError(StorageError):
    """A file that belongs to the analysis does not exist."""


class UnsupportedSchemaVersionError(StorageError):
    """The file or library was written by a newer (or unknown) program version."""


class CorruptFileError(StorageError):
    """The file exists but its content cannot be decoded."""


class FileAccessError(StorageError):
    """A file or folder could not be read, written, copied or deleted (e.g. disk full, no permission)."""


class DatabaseError(StorageError):
    """The library database could not be opened, migrated or changed."""


class RecordNotFoundError(StorageError):
    """No athlete or analysis with the given id exists."""


class InvalidTransitionError(StorageError):
    """The analysis is not in a status that allows this change (e.g. finishing one that is not running)."""


class FingerprintMismatchError(StorageError):
    """A video chosen to replace a moved one is a different file."""
