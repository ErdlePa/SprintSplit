"""Exceptions of the analysis core.

Messages are for logs and developers; the app maps the exception types to texts for the user.
"""


class CoreError(Exception):
    """Base class of all errors raised by `sprintsplit.core`."""


class InvalidDataError(CoreError, ValueError):
    """Serialized data does not have the expected structure or types."""


class AnalysisError(CoreError):
    """Selecting or processing the athlete's poses failed."""


class NoPersonDetectedError(AnalysisError):
    """No person was detected in any analysed frame, so there is no athlete to select."""


UNSOLVABLE = (ValueError, ArithmeticError)
"""What fitting raises for points and lines that determine nothing: `InvalidDataError` and NumPy's
`LinAlgError` are `ValueError`s."""
