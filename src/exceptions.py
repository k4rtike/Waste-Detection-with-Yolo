"""Custom exceptions and structured FastAPI error handlers for 5 HTTP failure states."""

from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.schemas import ErrorResponse


class WasteDetectionAPIError(Exception):
    """Base exception for structured API error responses."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        detail: Optional[Any] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.detail = detail


class InvalidImageError(WasteDetectionAPIError):
    """400 Bad Request: Corrupted, unreadable, or malformed image/base64 payload."""

    def __init__(
        self,
        message: str = "Corrupted, unreadable, or malformed image payload.",
        detail: Optional[Any] = None,
    ) -> None:
        super().__init__(400, "INVALID_IMAGE", message, detail)


class PayloadTooLargeError(WasteDetectionAPIError):
    """413 Payload Too Large: Uploaded file exceeds configured max size limit."""

    def __init__(
        self,
        message: str = "Uploaded file exceeds maximum allowed size.",
        detail: Optional[Any] = None,
    ) -> None:
        super().__init__(413, "PAYLOAD_TOO_LARGE", message, detail)


class UnsupportedMediaTypeError(WasteDetectionAPIError):
    """415 Unsupported Media Type: Invalid file extension or MIME type."""

    def __init__(
        self,
        message: str = "Unsupported media type. Only JPEG, PNG, and WEBP are allowed.",
        detail: Optional[Any] = None,
    ) -> None:
        super().__init__(415, "UNSUPPORTED_MEDIA_TYPE", message, detail)


class UnprocessableParameterError(WasteDetectionAPIError):
    """422 Unprocessable Entity: Invalid query, form, or body parameters."""

    def __init__(
        self,
        message: str = "Invalid request parameters.",
        detail: Optional[Any] = None,
    ) -> None:
        super().__init__(422, "UNPROCESSABLE_ENTITY", message, detail)


class ModelUnavailableError(WasteDetectionAPIError):
    """503 Service Unavailable: Model weights failed to load or inference timed out."""

    def __init__(
        self,
        message: str = "Detection model is unavailable or inference timed out.",
        detail: Optional[Any] = None,
    ) -> None:
        super().__init__(503, "SERVICE_UNAVAILABLE", message, detail)


def register_exception_handlers(app: FastAPI) -> None:
    """Register structured JSON exception handlers on the FastAPI application."""

    @app.exception_handler(WasteDetectionAPIError)
    async def handle_api_error(_request: Request, exc: WasteDetectionAPIError) -> JSONResponse:
        body = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            detail=exc.detail,
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        body = ErrorResponse(
            error_code="UNPROCESSABLE_ENTITY",
            message="Request validation failed.",
            detail=exc.errors(),
        )
        return JSONResponse(status_code=422, content=body.model_dump())
