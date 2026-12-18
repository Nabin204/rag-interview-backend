"""Custom errors. Each one carries the HTTP status code it should produce."""


class AppError(Exception):
    status_code = 500

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class UnsupportedFileError(AppError):
    status_code = 400


class InvalidInputError(AppError):
    status_code = 422


class EmptyDocumentError(AppError):
    status_code = 422


class NotFoundError(AppError):
    status_code = 404


class ExternalServiceError(AppError):
    """Gemini, Qdrant or Redis failed or is not reachable."""

    status_code = 502
