"""
Custom exceptions for the prompt injection detector.

These give callers something specific to catch instead of bare Exception.
"""


class PromptInjectionDetectorError(Exception):
    """Base exception for all detector errors."""
    pass


class ModelNotAvailableError(PromptInjectionDetectorError):
    """Raised when a required model is not downloaded or loadable."""

    def __init__(self, model_name: str, reason: str = ""):
        self.model_name = model_name
        self.reason = reason
        msg = f"Model '{model_name}' is not available"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)


class ModelLoadError(PromptInjectionDetectorError):
    """Raised when a model exists but fails to load."""

    def __init__(self, model_name: str, cause: Exception):
        self.model_name = model_name
        self.cause = cause
        super().__init__(f"Failed to load model '{model_name}': {cause}")


class InputTooLongError(PromptInjectionDetectorError):
    """Raised when input exceeds the configured maximum length."""

    def __init__(self, length: int, max_length: int):
        self.length = length
        self.max_length = max_length
        super().__init__(
            f"Input length ({length:,} chars) exceeds maximum ({max_length:,} chars)"
        )


class InputValidationError(PromptInjectionDetectorError):
    """Raised when input fails validation (empty, wrong type, etc.)."""
    pass


class VectorStoreError(PromptInjectionDetectorError):
    """Raised when the vector store can't be read or written."""

    def __init__(self, path: str, operation: str, cause: Exception):
        self.path = path
        self.operation = operation
        self.cause = cause
        super().__init__(f"Vector store {operation} failed at '{path}': {cause}")
