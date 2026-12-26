"""What the dialogs of several features have in common."""

from collections.abc import Collection, Sequence
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from sprintsplit.app.support.style import card
from sprintsplit.core.language import tr


def dialog_buttons(dialog: QDialog, accept: str) -> QDialogButtonBox:
    box = QDialogButtonBox()
    box.addButton(accept, QDialogButtonBox.ButtonRole.AcceptRole).setObjectName("primary")
    box.addButton(tr("Abbrechen", "Cancel"), QDialogButtonBox.ButtonRole.RejectRole)
    box.accepted.connect(dialog.accept)
    box.rejected.connect(dialog.reject)
    return box


def fill_with_form(dialog: QDialog, form: QFormLayout, accept: str) -> None:
    """The form on a white card, the buttons below it."""
    form.setHorizontalSpacing(20)
    form.setVerticalSpacing(12)
    frame, body = card()
    body.addLayout(form)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(18, 18, 18, 18)
    layout.setSpacing(16)
    layout.addWidget(frame)
    layout.addStretch()
    layout.addWidget(dialog_buttons(dialog, accept))


def lane_width_box(metres: float) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(0.5, 2.0)
    box.setDecimals(2)
    box.setSingleStep(0.01)
    box.setSuffix(" m")
    box.setValue(metres)
    return box


def tell_exported(window: QWidget, written: Sequence[Path], failed: Sequence[str]) -> None:
    """What an export wrote and, each with its name, what it could not."""
    lines = (
        [tr("Gespeichert in", "Saved in"), *map(str, written)]
        if written
        else [tr("Nichts exportiert.", "Nothing exported.")]
    )
    if failed:
        lines += ["", tr("Nicht exportiert:", "Not exported:"), *failed]
    show = QMessageBox.warning if failed else QMessageBox.information
    show(window, "Export", "\n".join(lines))


def free_path(folder: Path, name: str, taken: Collection[Path] = ()) -> Path:
    """`name` in `folder`, numbered if there is such a file already or it is `taken`. Names that differ only
    in upper and lower case are the same file on most systems."""
    path, number = folder / name, 2
    others = {str(t).casefold() for t in taken}
    while path.exists() or str(path).casefold() in others:
        path = folder / f"{Path(name).stem} ({number}){Path(name).suffix}"
        number += 1
    return path


def ask_target(window: QWidget, title: str, topic: str, proposed: Path, kind: str) -> Path | None:
    """The file to save as, with the suffix of `proposed`; `None` if the user cancelled or a file of that
    name with the suffix added exists. `kind` names the format, `topic` heads the warning."""
    suffix = proposed.suffix
    chosen, _ = QFileDialog.getSaveFileName(window, title, str(proposed), f"{kind} (*{suffix})")
    if not chosen:
        return None
    target = Path(chosen)
    if target.suffix.lower() != suffix:
        target = target.with_name(f"{target.name}{suffix}")
        if target.exists():  # the file dialog only asked about the name without the suffix
            QMessageBox.warning(
                window, topic, tr(f"{target.name} gibt es schon.", f"{target.name} already exists.")
            )
            return None
    return target
