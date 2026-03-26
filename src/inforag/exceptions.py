"""Custom exceptions and FastAPI exception handlers."""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger("inforag")


class InfoRAGError(Exception):
    """Base exception for InfoRAG."""

    def __init__(self, code: str, message: str, status_code: int = 500):
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class DocumentNotFoundError(InfoRAGError):
    def __init__(self, document_id: str):
        super().__init__(
            code="DOCUMENT_NOT_FOUND",
            message=f"Document '{document_id}' not found",
            status_code=404,
        )


class DocumentAlreadyProcessingError(InfoRAGError):
    def __init__(self, document_id: str):
        super().__init__(
            code="DOCUMENT_ALREADY_PROCESSING",
            message=f"Document '{document_id}' is already being processed",
            status_code=409,
        )


class ParserNotAvailableError(InfoRAGError):
    def __init__(self, parser_name: str, install_hint: str = ""):
        msg = f"Parser '{parser_name}' is not installed or available"
        if install_hint:
            msg += f". {install_hint}"
        super().__init__(
            code="PARSER_NOT_AVAILABLE",
            message=msg,
            status_code=503,
        )


class RAGNotInitializedError(InfoRAGError):
    def __init__(self):
        super().__init__(
            code="RAG_NOT_INITIALIZED",
            message="RAG engine is not initialized yet",
            status_code=503,
        )


class FileTooLargeError(InfoRAGError):
    def __init__(self, size_bytes: int, max_bytes: int):
        super().__init__(
            code="FILE_TOO_LARGE",
            message=f"File size {size_bytes // (1024*1024)}MB exceeds limit of {max_bytes // (1024*1024)}MB",
            status_code=413,
        )


class UnsupportedFileTypeError(InfoRAGError):
    def __init__(self, ext: str):
        super().__init__(
            code="UNSUPPORTED_FILE_TYPE",
            message=f"File type '{ext}' is not supported",
            status_code=400,
        )


class KnowledgebaseNotFoundError(InfoRAGError):
    def __init__(self, kb_id: str):
        super().__init__(
            code="KNOWLEDGEBASE_NOT_FOUND",
            message=f"Knowledgebase '{kb_id}' not found",
            status_code=404,
        )


class KnowledgebaseAlreadyExistsError(InfoRAGError):
    def __init__(self, name: str):
        super().__init__(
            code="KNOWLEDGEBASE_ALREADY_EXISTS",
            message=f"Knowledgebase with name '{name}' already exists",
            status_code=409,
        )


class BatchNotFoundError(InfoRAGError):
    def __init__(self, batch_id: str):
        super().__init__(
            code="BATCH_NOT_FOUND",
            message=f"Batch '{batch_id}' not found",
            status_code=404,
        )


class MetadataFieldNotFoundError(InfoRAGError):
    def __init__(self, field_id: str):
        super().__init__(
            code="METADATA_FIELD_NOT_FOUND",
            message=f"Metadata field '{field_id}' not found",
            status_code=404,
        )


class MetadataFieldAlreadyExistsError(InfoRAGError):
    def __init__(self, name: str):
        super().__init__(
            code="METADATA_FIELD_ALREADY_EXISTS",
            message=f"Metadata field with name '{name}' already exists in this knowledgebase",
            status_code=409,
        )


class BatchTooLargeError(InfoRAGError):
    def __init__(self, count: int, max_count: int):
        super().__init__(
            code="BATCH_TOO_LARGE",
            message=f"Batch contains {count} files, exceeding the limit of {max_count}",
            status_code=400,
        )


class AuthenticationError(InfoRAGError):
    def __init__(self):
        super().__init__(
            code="UNAUTHORIZED",
            message="Invalid or missing API key",
            status_code=401,
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Register custom exception handlers on the FastAPI app."""

    @app.exception_handler(InfoRAGError)
    async def inforag_error_handler(request: Request, exc: InfoRAGError):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "request_id": getattr(request.state, "request_id", None),
                }
            },
        )

    @app.exception_handler(Exception)
    async def generic_error_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "An unexpected error occurred",
                    "request_id": getattr(request.state, "request_id", None),
                }
            },
        )
