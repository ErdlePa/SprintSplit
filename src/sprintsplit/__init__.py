"""SprintSplit: automatic biomechanical analysis of sprint block starts and top-speed running."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("sprintsplit")
except PackageNotFoundError:  # running from a source tree without installation (e.g. PYTHONPATH=src)
    __version__ = "0.0.0+unknown"
