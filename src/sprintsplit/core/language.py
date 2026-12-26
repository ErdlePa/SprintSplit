"""The language of everything shown, printed and exported.

Both texts stand side by side where they are used: `tr("Abbrechen", "Cancel")`. A text that exists before
the language is chosen (a module's constant) is a `Text`, which turns into the current language only when it
is shown; `mypy` refuses one where a `str` is wanted, so none can be forgotten.
"""

from dataclasses import dataclass
from enum import StrEnum


class Language(StrEnum):
    """The values are stored in the settings."""

    GERMAN = "de"
    ENGLISH = "en"


LANGUAGE_SETTING = "app/language"
"""Its key in the settings, for the command line, which reads nothing else of them."""

_current = Language.GERMAN


def language() -> Language:
    return _current


def set_language(chosen: Language) -> None:
    global _current
    _current = chosen


def tr(german: str, english: str) -> str:
    """The one of the two in the current language."""
    return english if _current is Language.ENGLISH else german


@dataclass(frozen=True, slots=True)
class Text:
    """Both languages of one text; `str` gives the current one."""

    german: str
    english: str

    def __str__(self) -> str:
        return tr(self.german, self.english)

    def __format__(self, spec: str) -> str:
        return format(str(self), spec)


def decimal_mark() -> str:
    return tr(",", ".")
