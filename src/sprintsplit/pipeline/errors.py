"""Exceptions of the pipeline itself; errors of the stages keep their own types (`VideoError`, `PoseError`,
`StorageError`, `AnalysisError`)."""


class PipelineError(Exception):
    """Base class of all errors raised by `sprintsplit.pipeline`."""


class AnalysisCancelledError(PipelineError):
    """The analysis was cancelled with its `CancelToken`."""
