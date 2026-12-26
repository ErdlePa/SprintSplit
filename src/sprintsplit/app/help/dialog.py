"""The help window; not modal, so that it can stay open beside the work."""

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QTabWidget, QTextBrowser, QVBoxLayout, QWidget

from sprintsplit.app.help.texts import (
    calibration_html,
    metrics_html,
    recording_html,
    review_html,
    warnings_html,
)
from sprintsplit.core.language import Text, tr

PAGES = (
    (Text("Richtig filmen", "How to film"), recording_html),
    (Text("Kalibrierung", "Calibration"), calibration_html),
    (Text("Kennzahlen und Winkel", "Metrics and angles"), metrics_html),
    (Text("Prüfansicht", "Review"), review_html),
    (Text("Warnungen", "Warnings"), warnings_html),
)


class HelpDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Hilfe", "Help"))
        self.resize(720, 640)
        self.tabs = QTabWidget()
        for title, html in PAGES:
            page = QTextBrowser()
            page.setHtml(html())
            self.tabs.addTab(page, str(title))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs)
        layout.addWidget(buttons)

    def show_page(self, index: int) -> None:
        self.tabs.setCurrentIndex(index)
        self.show()
        self.raise_()
        self.activateWindow()
