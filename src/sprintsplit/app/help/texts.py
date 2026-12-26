"""The help texts. What to do, not how it works: that is in docs/, which is not installed with
the program."""

from __future__ import annotations

from collections.abc import Iterable
from html import escape

from sprintsplit.app.results.model import metric_label
from sprintsplit.app.support.texts import ISSUE_TEXTS, SLOW_MOTION_HINT, VARIABLE_RATE_HINT
from sprintsplit.core.language import Text, tr
from sprintsplit.core.metrics import METRICS
from sprintsplit.core.modes import RUN_NAMES
from sprintsplit.core.quality import QualityIssue

ISSUE_HELP = {
    QualityIssue.FRAME_RATE_TOO_LOW: Text(
        "Kontaktzeiten und Keyframes stimmen nur grob. Besser mit 120 oder 240 fps filmen.",
        "Contact times and keyframes are only roughly right. Better film at 120 or 240 fps.",
    ),
    QualityIssue.FRAME_RATE_BELOW_RECOMMENDED: Text(
        "Zeiten sind etwas ungenauer. Besser mit 120 oder 240 fps filmen.",
        "Times are a little less precise. Better film at 120 or 240 fps.",
    ),
    QualityIssue.ATHLETE_TOO_SMALL: Text(
        "Gelenke werden leichter verwechselt. Aus 8–12 m filmen.",
        "Joints are mixed up more easily. Film from 8–12 m.",
    ),
    QualityIssue.LOW_COVERAGE: Text(
        "Kennzahlen können fehlen. Prüfen, ob der richtige Athlet gewählt ist, und das Video auf den Lauf "
        "zuschneiden.",
        "Metrics may be missing. Check that the right athlete is chosen and trim the video to the run.",
    ),
    QualityIssue.LOW_CONFIDENCE: Text(
        "Mit mehr Licht und nicht gegen die Sonne filmen. Gelenke lassen sich im Bild verschieben.",
        "Film with more light and not against the sun. Joints can be moved in the picture.",
    ),
    QualityIssue.LEGS_OFTEN_MISSING: Text(
        "Ohne Beine gibt es keine Bodenkontakte und Beinwinkel. Der ganze Körper muss zu sehen sein.",
        "Without legs there are no ground contacts and leg angles. The whole body must be visible.",
    ),
    QualityIssue.DETECTION_ERRORS: Text(
        "Neu berechnen. Hilft das nicht, unter „Hilfe → Diagnose exportieren“ das Protokoll sichern.",
        "Recalculate. If that does not help, save the log under “Help → Export diagnostics”.",
    ),
    QualityIssue.CAMERA_MOVES: Text(
        "Winkel und Zeiten bleiben nutzbar. Nach dem Neuberechnen folgt die Kalibrierung der Kamera.",
        "Angles and times remain usable. After recalculating, the calibration follows the camera.",
    ),
}
HINT_HELP = {
    VARIABLE_RATE_HINT: Text(
        "Typisch für Handys. Bei Originaldateien stimmen die Zeiten.",
        "Typical of phones. The times of original files are right.",
    ),
    SLOW_MOTION_HINT: Text(
        "Erkennt sie die Zeitlupe nicht, den Faktor beim Import oder unter „Mehr → Zeitlupe“ angeben.",
        "If it does not, enter the factor when importing or under “More → Slow motion”.",
    ),
}


def explain(notes: Iterable[str]) -> str:
    """What the warnings among `notes` mean, for a tooltip; empty without any."""
    known = {str(ISSUE_TEXTS[issue]): text for issue, text in ISSUE_HELP.items()}
    known |= {str(hint): text for hint, text in HINT_HELP.items()}
    return "".join(f"<p><b>{escape(n)}</b><br>{escape(str(known[n]))}</p>" for n in notes if n in known)


def _list(title: str, items: Iterable[str]) -> str:
    return f"<h3>{title}</h3><ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


def recording_html() -> str:
    return tr("<h2>Richtig filmen</h2>", "<h2>How to film</h2>") + "".join(
        (
            _list(
                tr("Hütchen", "Cones"),
                (
                    tr(
                        "Alle 1 m <b>auf</b> beide Linien der Bahn, je zwei genau gegenüber; mindestens "
                        "3, besser 5 pro Reihe.",
                        "Every 1 m <b>on</b> both lines of the lane, in pairs exactly opposite; at least "
                        "3, better 5 per row.",
                    ),
                    tr(
                        "Jede Farbe außer Weiß und der Farbe der Bahn. Zur Not reicht eine Reihe.",
                        "Any colour except white and that of the track. If need be, one row will do.",
                    ),
                    tr(
                        "Bahnbreite einstellen, wenn sie nicht 1,22 m beträgt.",
                        "Set the lane width if it is not 1.22 m.",
                    ),
                ),
            ),
            _list(
                tr("Kamera", "Camera"),
                (
                    tr(
                        "Stativ auf Hüfthöhe, seitlich zur Bahn, 8–12 m entfernt.",
                        "Tripod at hip height, from the side, 8–12 m away.",
                    ),
                    tr(
                        "Querformat, Hauptkamera (1×), 120 oder 240 fps.",
                        "Landscape, main camera (1×), 120 or 240 fps.",
                    ),
                    tr(
                        "Am genauesten steht die Kamera still. Mitschwenken geht mit beiden Hütchenreihen, "
                        "misst aber etwas ungenauer. Nicht zoomen.",
                        "Most accurate with the camera at rest. Panning works with both rows of cones, but "
                        "measures a little less precisely. Do not zoom.",
                    ),
                ),
            ),
            _list(
                tr("Lauf", "Run"),
                (
                    tr(
                        "Der Athlet läuft in der Mitte der Bahn und ist ganz zu sehen, beim Sprint über "
                        "mindestens 5–8 m.",
                        "The athlete runs in the middle of the lane, fully visible, for sprints over at "
                        "least 5–8 m.",
                    ),
                    tr(
                        "Beim Blockstart sind Startlinie und Block im Bild.",
                        "For block starts, start line and blocks are in the picture.",
                    ),
                    tr(
                        "Gutes Licht, niemand vor dem Athleten.",
                        "Good light, nobody in front of the athlete.",
                    ),
                ),
            ),
            _list(
                tr("Import", "Import"),
                (
                    tr(
                        "Originaldatei übertragen, nicht per Messenger.",
                        "Transfer the original file, not through a messenger.",
                    ),
                    tr(
                        "Körpergröße im Profil eintragen und das Video auf den Lauf zuschneiden.",
                        "Enter the body height in the profile and trim the video to the run.",
                    ),
                ),
            ),
        )
    )


def calibration_html() -> str:
    return tr("<h2>Kalibrierung</h2>", "<h2>Calibration</h2>") + "".join(
        (
            _list(
                tr("So funktioniert es", "How it works"),
                (
                    tr(
                        "Aus Hütchen und Bahnlinien berechnet die App, wo die Kamera steht, und rechnet "
                        "Pixel in Meter um.",
                        "From cones and lane lines the app works out where the camera stands and "
                        "converts pixels into metres.",
                    ),
                    tr(
                        "Ohne Hütchen und Bahnlinien schätzt sie den Maßstab grob aus der Körpergröße.",
                        "Without cones and lane lines it estimates the scale roughly from the body height.",
                    ),
                    tr(
                        "Bei schwenkender Kamera misst sie Längen und Tempo, solange der Athlet neben den "
                        "beiden Hütchenreihen läuft. Winkel und Zeiten gibt es immer.",
                        "With a panning camera it measures lengths and speeds while the athlete runs beside "
                        "the two rows of cones. Angles and times are always there.",
                    ),
                ),
            ),
            _list(
                tr("Korrigieren", "Correcting"),
                (
                    tr(
                        "In der Prüfansicht „Kalibrieren“ wählen.",
                        "Choose “Calibrate” in the review.",
                    ),
                    tr(
                        "Klick setzt ein Hütchen, Ziehen oder Pfeiltasten verschieben es, "
                        "<b>Rücktaste</b> löscht es.",
                        "A click sets a cone, dragging or the arrow keys move it, <b>Backspace</b> "
                        "deletes it.",
                    ),
                    tr(
                        "Bahnlinie und Querlinie brauchen je zwei Klicks.",
                        "Lane line and cross line take two clicks each.",
                    ),
                    tr(
                        "„Neu kalibrieren“ übernimmt die Änderungen, „Neu erkennen“ sucht im gezeigten "
                        "Bild neu.",
                        "“Recalibrate” applies the changes, “Detect again” searches the frame shown.",
                    ),
                ),
            ),
        )
    )


def metrics_html() -> str:
    parts = [
        tr("<h2>Kennzahlen und Winkel</h2>", "<h2>Metrics and angles</h2>"),
        tr(
            "<p>Ein Klick auf einen Wert springt zu seinem Keyframe. Längen und Geschwindigkeiten "
            "brauchen eine "
            "Kalibrierung. Aufsetzdistanz, Unterschenkel- und Abdruckwinkel nur bei gleicher Bildrate "
            "vergleichen.</p>",
            "<p>A click on a value jumps to its keyframe. Lengths and speeds need a calibration. Compare "
            "touchdown distance, shin and push-off angle only at the same frame rate.</p>",
        ),
    ]
    for mode, title in ((mode.value, str(name)) for mode, name in RUN_NAMES.items()):
        entries = dict.fromkeys(
            (metric_label(d), str(d.description)) for d in METRICS.values() if d.id.startswith(f"{mode}.")
        )
        parts.append(_list(title, (f"<b>{escape(n)}</b>: {escape(text)}" for n, text in entries)))
    return "".join(parts)


def review_html() -> str:
    return tr("<h2>Prüfansicht</h2>", "<h2>Review</h2>") + "".join(
        (
            _list(
                tr("Abspielen", "Playback"),
                (
                    tr(
                        "<b>Leertaste</b>: abspielen, anhalten",
                        "<b>Space bar</b>: play, pause",
                    ),
                    tr(
                        "<b>←</b> <b>→</b>: ein Bild; mit <b>Strg</b> (Mac: <b>⌘</b>) zum nächsten Keyframe",
                        "<b>←</b> <b>→</b>: one frame; with <b>Ctrl</b> (Mac: <b>⌘</b>) to the next keyframe",
                    ),
                    tr(
                        "Mausrad: vergrößern; Ziehen verschiebt das Bild",
                        "Mouse wheel: zoom; dragging moves the picture",
                    ),
                ),
            ),
            _list(
                tr("Keyframes", "Keyframes"),
                (
                    tr(
                        "Ziehen oder Tasten <b>,</b> und <b>.</b>: verschieben",
                        "Drag or keys <b>,</b> and <b>.</b>: move",
                    ),
                    tr(
                        "<b>Entf</b>: löschen; <b>R</b>: zurücksetzen",
                        "<b>Delete</b>: delete; <b>R</b>: reset",
                    ),
                    tr(
                        "Rechtsklick auf die Zeitleiste: hinzufügen",
                        "Right click on the timeline: add",
                    ),
                    tr(
                        "<b>Strg</b> (Mac: <b>⌘</b>) mit Mausrad: Zeitleiste vergrößern",
                        "<b>Ctrl</b> (Mac: <b>⌘</b>) with the mouse wheel: enlarge the timeline",
                    ),
                    tr(
                        "Doppelklick auf einen Kontakt: nur ihn zeigen; daneben: alles",
                        "Double click on a contact: show only that one; beside it: everything",
                    ),
                ),
            ),
            _list(
                tr("Gelenke", "Joints"),
                (
                    tr(
                        "Ziehen oder anklicken und Pfeiltasten: verschieben",
                        "Drag, or click and use the arrow keys: move",
                    ),
                    tr(
                        "<b>Entf</b> oder <b>R</b>: Korrektur zurücknehmen",
                        "<b>Delete</b> or <b>R</b>: take back the correction",
                    ),
                    tr(
                        "Rechtsklick ins Bild: fehlendes Gelenk setzen",
                        "Right click in the picture: place a missing joint",
                    ),
                ),
            ),
            _list(
                tr("Rückgängig", "Undo"),
                (
                    tr(
                        "<b>Strg+Z</b> (Mac: <b>⌘Z</b>); wiederherstellen mit <b>Umschalt</b> dazu",
                        "<b>Ctrl+Z</b> (Mac: <b>⌘Z</b>); add <b>Shift</b> to redo",
                    ),
                ),
            ),
        )
    )


def warnings_html() -> str:
    entries = [(ISSUE_TEXTS[issue], ISSUE_HELP[issue]) for issue in QualityIssue] + list(HINT_HELP.items())
    return tr("<h2>Warnungen</h2>", "<h2>Warnings</h2>") + "".join(
        f"<h4>{escape(str(warning))}</h4><p>{escape(str(text))}</p>" for warning, text in entries
    )
