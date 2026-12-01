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


__all__ = [
    "AILError",
    "BackendError",
    "CompilationError",
    "UnsupportedShapeError",
    "InvalidBufferHandleError",
    "DevicePoisonedError",
]
