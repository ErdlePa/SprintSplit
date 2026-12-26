"""Where the library and the analysis folders live."""

import os
from pathlib import Path

import platformdirs

DATA_DIR_VARIABLE = "SPRINTSPLIT_DATA_DIR"


def data_dir() -> Path:
    """`$SPRINTSPLIT_DATA_DIR` if set (tests), otherwise the platform's folder for user data.

    Linux `~/.local/share/SprintSplit`, macOS `~/Library/Application Support/SprintSplit`, Windows
    `%LOCALAPPDATA%\\SprintSplit`. A library from before the app was renamed stays in use where it is.
    """
    override = os.environ.get(DATA_DIR_VARIABLE)
    if override:
        return Path(override)
    current, former = (
        Path(platformdirs.user_data_dir(name, appauthor=False)) for name in ("SprintSplit", "TrackAnalysis")
    )
    # On Windows the logs lie in the data folder too, so only a library tells that it is in use.
    in_use = (former / "library.sqlite").is_file() and not (current / "library.sqlite").is_file()
    return former if in_use else current
