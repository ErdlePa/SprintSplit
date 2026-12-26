from collections.abc import Iterator

import pytest

from sprintsplit import cli
from sprintsplit.core.language import Language, set_language


@pytest.fixture(autouse=True)
def german(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test starts in German, whatever this computer's app is set to."""
    monkeypatch.setattr(cli, "_use_app_language", lambda: None)
    set_language(Language.GERMAN)
    yield
    set_language(Language.GERMAN)
