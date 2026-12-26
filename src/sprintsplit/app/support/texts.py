"""Names and sentences that several screens show for the values of the lower layers."""

from enum import StrEnum

from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.core.heightcheck import contact_time_error
from sprintsplit.core.language import Text, tr
from sprintsplit.core.metrics import SIDE_NAMES
from sprintsplit.core.model import Joint
from sprintsplit.core.modes import RUN_NAMES
from sprintsplit.core.quality import QualityIssue
from sprintsplit.storage.library import AnalysisMode, AnalysisStatus

NO_ATHLETE = Text("Ohne Athlet", "No athlete")
MODE_NAMES = {
    AnalysisMode.AUTOMATIC: Text(
        "Nicht gewählt", "Not chosen"
    ),  # only analyses from before the type was chosen on import
    **{AnalysisMode(mode.value): name for mode, name in RUN_NAMES.items()},
}
CHOOSABLE_MODES = (AnalysisMode.BLOCK_START, AnalysisMode.TOP_SPEED)
STATUS_NAMES = {
    AnalysisStatus.PENDING: Text("Nicht gestartet", "Not started"),
    AnalysisStatus.PROCESSING: Text("Wird berechnet", "Calculating"),
    AnalysisStatus.READY: Text("Fertig", "Done"),
    AnalysisStatus.FAILED: Text("Fehlgeschlagen", "Failed"),
}
ISSUE_TEXTS = {
    QualityIssue.FRAME_RATE_TOO_LOW: Text(
        "Unter 60 fps: Touchdown und Toe-off sind sehr ungenau.",
        "Below 60 fps: touchdown and toe-off are very imprecise.",
    ),
    QualityIssue.FRAME_RATE_BELOW_RECOMMENDED: Text(
        "Unter 100 fps: verwendbar, 120+ empfohlen.", "Below 100 fps: usable, 120+ recommended."
    ),
    QualityIssue.ATHLETE_TOO_SMALL: Text(
        "Der Athlet ist im Bild sehr klein.", "The athlete is very small in the picture."
    ),
    QualityIssue.LOW_COVERAGE: Text(
        "In vielen Bildern wurde der Athlet nicht erkannt.", "The athlete was not detected in many frames."
    ),
    QualityIssue.LOW_CONFIDENCE: Text(
        "Die Gelenke sind unsicher erkannt (Unschärfe, Dunkelheit, Verdeckung).",
        "The joints were detected with low confidence (blur, darkness, obstruction).",
    ),
    QualityIssue.LEGS_OFTEN_MISSING: Text(
        "Die Beine fehlen in vielen Bildern.", "The legs are missing in many frames."
    ),
    QualityIssue.DETECTION_ERRORS: Text(
        "Die Gelenkerkennung ist in einigen Bildern fehlgeschlagen.", "Joint detection failed in some frames."
    ),
    QualityIssue.CAMERA_MOVES: Text(
        "Die Kamera bewegt sich: Distanzen sind unzuverlässig. Bitte neu berechnen.",
        "The camera moves: distances are unreliable. Please recalculate.",
    ),
}


VARIABLE_RATE_HINT = Text(
    "Variable Bildrate, bei Originaldateien kein Problem.",
    "Variable frame rate, no problem with original files.",
)
SLOW_MOTION_HINT = Text(
    "Eine Zeitlupe erkennt die Analyse von selbst.",
    "The analysis recognises slow motion by itself.",
)


class QualityLevel(StrEnum):
    GOOD = "good"
    MEDIUM = "medium"
    WEAK = "weak"

    @staticmethod
    def of(score: float) -> "QualityLevel":
        if score >= 0.8:
            return QualityLevel.GOOD
        return QualityLevel.MEDIUM if score >= 0.5 else QualityLevel.WEAK


QUALITY_NAMES = {
    QualityLevel.GOOD: Text("gut", "good"),
    QualityLevel.MEDIUM: Text("mittel", "fair"),
    QualityLevel.WEAK: Text("schwach", "poor"),
}


def _joint_names() -> dict[Joint, Text]:
    names = {
        Joint.NOSE: Text("Nase", "Nose"),
        Joint.NECK: Text("Nacken", "Neck"),
        Joint.ROOT: Text("Hüftmitte", "Middle of the hips"),
        Joint.LEFT_EYE: Text("Auge links", "Left eye"),
        Joint.RIGHT_EYE: Text("Auge rechts", "Right eye"),
        Joint.LEFT_EAR: Text("Ohr links", "Left ear"),
        Joint.RIGHT_EAR: Text("Ohr rechts", "Right ear"),
    }
    parts = (
        (Joint.shoulder, "Schulter", "shoulder"),
        (Joint.elbow, "Ellbogen", "elbow"),
        (Joint.wrist, "Handgelenk", "wrist"),
        (Joint.hip, "Hüfte", "hip"),
        (Joint.knee, "Knie", "knee"),
        (Joint.ankle, "Sprunggelenk", "ankle"),
        (Joint.heel, "Ferse", "heel"),
        (Joint.big_toe, "Großzeh", "big toe"),
        (Joint.small_toe, "Kleinzeh", "small toe"),
    )
    for part, german, english in parts:
        for side, of in SIDE_NAMES.items():
            names[part(side)] = Text(f"{german} {of.german}", f"{of.english.capitalize()} {english}")
    return names


JOINT_NAMES = _joint_names()


def contact_time_help(frame_rate: float) -> str:
    """How exact a contact time is at this frame rate, for the help on the accuracy."""
    rate = MeasurementFormatting.frame_rate(frame_rate)
    error = MeasurementFormatting.number(1000 * contact_time_error(frame_rate), 0, "ms")
    return tr(
        f"Kontaktzeit bei {rate}: etwa ± {error}",
        f"Contact time at {rate}: about ± {error}",
    )
