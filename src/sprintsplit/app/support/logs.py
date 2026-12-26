"""The log file and the diagnostics archive."""

import logging
import platform
import sys
import zipfile
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import TracebackType

import platformdirs

from sprintsplit import __version__
from sprintsplit.storage.errors import FileAccessError

LOG_NAME = "sprintsplit.log"


def log_dir() -> Path:
    return Path(platformdirs.user_log_dir("SprintSplit", appauthor=False))


def install_logging(directory: Path) -> None:
    """Logs to the console and to a rotating file; also records uncaught exceptions of Qt slots."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    problem: OSError | None = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(directory / LOG_NAME, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        )
    except OSError as e:
        problem = e
    logging.basicConfig(level=logging.INFO, handlers=handlers, format="%(asctime)s %(name)s: %(message)s")
    if problem is not None:
        logging.getLogger("sprintsplit.ui").error("No log file in %s: %s", directory, problem)

    def uncaught(kind: type[BaseException], error: BaseException, trace: TracebackType | None) -> None:
        logging.getLogger("sprintsplit.ui").critical("Uncaught exception", exc_info=(kind, error, trace))

    sys.excepthook = uncaught


def export_diagnostics(target: Path, directory: Path) -> None:
    """Writes the log files and the versions into a zip file; raises `FileAccessError`."""
    about = f"SprintSplit {__version__}\nPython {platform.python_version()}\n{platform.platform()}\n"
    try:
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("system.txt", about)
            for log in sorted(directory.glob(f"{LOG_NAME}*")):
                archive.write(log, log.name)
    except OSError as e:
        raise FileAccessError(f"cannot write {target}: {e}") from e
