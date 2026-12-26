"""The only place that turns the language-neutral errors of the modules into texts for the user."""

import logging

from sprintsplit.core.errors import NoPersonDetectedError
from sprintsplit.core.language import Text, tr
from sprintsplit.pipeline.backend import (
    InferenceError,
    ModelDownloadError,
    ModelLoadError,
    ModelMissingError,
    PoseError,
)
from sprintsplit.storage.errors import (
    CorruptFileError,
    DatabaseError,
    FileAccessError,
    FileMissingError,
    FingerprintMismatchError,
    StorageError,
    UnsupportedSchemaVersionError,
)
from sprintsplit.video.errors import DecodeError, EncodeError, VideoError, VideoOpenError

logger = logging.getLogger("sprintsplit.ui")

# The first matching type counts, so subclasses come before their base class.
_MESSAGES: tuple[tuple[type[Exception], Text], ...] = (
    (
        VideoOpenError,
        Text(
            "Das Video lässt sich nicht öffnen: verschoben, beschädigt oder in einem nicht unterstützten "
            "Format.",
            "The video cannot be opened: moved, damaged or in an unsupported format.",
        ),
    ),
    (
        DecodeError,
        Text(
            "Das Video ist nicht vollständig lesbar, vielleicht beschädigt.",
            "The video cannot be read completely; it may be damaged.",
        ),
    ),
    (
        EncodeError,
        Text(
            "Das Video konnte nicht gespeichert werden. Bitte Speicherplatz und Ziel prüfen; das "
            "Original lässt sich nicht überschreiben.",
            "The video could not be saved. Please check disk space and target; the original cannot be "
            "overwritten.",
        ),
    ),
    (
        VideoError,
        Text(
            "Beim Lesen des Videos ist ein Fehler aufgetreten.",
            "Something went wrong while reading the video.",
        ),
    ),
    (
        ModelMissingError,
        Text(
            "Die Posemodelle fehlen. Bitte SprintSplit neu starten und dem Laden zustimmen.",
            "The pose models are missing. Please restart SprintSplit and agree to the download.",
        ),
    ),
    (
        ModelDownloadError,
        Text(
            "Die Posemodelle konnten nicht geladen werden. Bitte Internetverbindung und Speicherplatz "
            "prüfen und neu starten.",
            "The pose models could not be downloaded. Please check internet connection and disk space, "
            "then restart.",
        ),
    ),
    (
        ModelLoadError,
        Text(
            "Die Posemodelle konnten nicht geladen werden. Bitte in den Einstellungen das Rechenwerk prüfen.",
            "The pose models could not be loaded. Please check the processor in the settings.",
        ),
    ),
    (InferenceError, Text("Die Gelenkerkennung ist fehlgeschlagen.", "Joint detection failed.")),
    (
        PoseError,
        Text(
            "Bei der Gelenkerkennung ist ein Fehler aufgetreten.",
            "Something went wrong during joint detection.",
        ),
    ),
    (
        NoPersonDetectedError,
        Text("Im Video wurde keine Person erkannt.", "No person was detected in the video."),
    ),
    (
        FileMissingError,
        Text(
            "Daten dieser Analyse fehlen. Bitte die Analyse neu berechnen.",
            "Data of this analysis is missing. Please recalculate the analysis.",
        ),
    ),
    (
        UnsupportedSchemaVersionError,
        Text(
            "Die Daten stammen von einer neueren Programmversion. Bitte das Programm aktualisieren.",
            "The data comes from a newer version of the program. Please update the program.",
        ),
    ),
    (
        CorruptFileError,
        Text(
            "Die gespeicherten Daten sind beschädigt. Bitte die Analyse neu berechnen.",
            "The stored data is damaged. Please recalculate the analysis.",
        ),
    ),
    (
        FileAccessError,
        Text(
            "Dateien konnten nicht gelesen oder gespeichert werden. Ist genügend Speicherplatz frei?",
            "Files could not be read or saved. Is there enough free space?",
        ),
    ),
    (
        DatabaseError,
        Text(
            "Die Bibliothek konnte nicht gelesen oder gespeichert werden.",
            "The library could not be read or saved.",
        ),
    ),
    (
        FingerprintMismatchError,
        Text("Das ist nicht das Video dieser Analyse.", "This is not the video of this analysis."),
    ),
    (StorageError, Text("Beim Speichern ist ein Fehler aufgetreten.", "Something went wrong while saving.")),
)
_UNEXPECTED = Text("Ein unerwarteter Fehler ist aufgetreten: ", "An unexpected error occurred: ")


def in_current_language(message: str) -> str:
    """A message of this module stored earlier (in the library), perhaps in the other language."""
    for _, text in _MESSAGES:
        if message in (text.german, text.english):
            return str(text)
    for start in (_UNEXPECTED.german, _UNEXPECTED.english):
        if message.startswith(start):
            return f"{_UNEXPECTED}{message.removeprefix(start)}"
    return message


class UserFacingError(Exception):
    """A failure with a message for the user in the current language."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message

    @staticmethod
    def of(error: BaseException) -> "UserFacingError":
        if isinstance(error, UserFacingError):
            return error
        for kind, message in _MESSAGES:
            if isinstance(error, kind):
                return UserFacingError(str(message))
        return UserFacingError(f"{_UNEXPECTED}{error}")


def busy() -> UserFacingError:
    """The queue works on the analysis: nothing in it can be changed."""
    return UserFacingError(
        tr(
            "Die Analyse wird gerade berechnet. Bitte warten, bis sie fertig ist.",
            "The analysis is being calculated. Please wait until it is done.",
        )
    )


def report(error: BaseException, doing: str) -> UserFacingError:
    """Logs the technical cause and returns what to tell the user."""
    logger.error("%s failed", doing, exc_info=error)
    return UserFacingError.of(error)
