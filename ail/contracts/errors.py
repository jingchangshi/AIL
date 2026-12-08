"""Backend-neutral error hierarchy for AIL."""


class AILError(Exception):
    """Base exception for all AIL errors."""


class BackendError(AILError):
    """Base exception for device backend failures."""


class CompilationError(BackendError):
    """Raised when program compilation or registration fails."""


class UnsupportedShapeError(BackendError):
    """Raised when an input/output shape or dtype is outside the backend contract."""


class InvalidBufferHandleError(BackendError):
    """Raised when a buffer handle is freed, stale (ABA), raw, or foreign."""


class DevicePoisonedError(BackendError):
    """Raised when a worker is invalidated after a prior device execution failure."""


class RequestRejectedError(AILError):
    """Raised when an inference request is invalid or rejected by policy/capacity."""


class QueueFullError(RequestRejectedError):
    """Raised when the single-device request queue has reached capacity."""


class RequestCancelledError(AILError):
    """Raised when a queued or active request is cancelled before completion."""


__all__ = [
    "AILError",
    "BackendError",
    "CompilationError",
    "UnsupportedShapeError",
    "InvalidBufferHandleError",
    "DevicePoisonedError",
    "RequestRejectedError",
    "QueueFullError",
    "RequestCancelledError",
]
