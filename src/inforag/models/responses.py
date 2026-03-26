"""Shared OpenAPI response schemas for Swagger documentation."""

from inforag.models.common import ErrorResponse

RESPONSE_400 = {
    "model": ErrorResponse,
    "description": "Bad request — invalid input.",
}

RESPONSE_401 = {
    "model": ErrorResponse,
    "description": "Authentication failed — missing or invalid API key.",
}

RESPONSE_404 = {
    "model": ErrorResponse,
    "description": "The requested resource was not found.",
}

RESPONSE_409 = {
    "model": ErrorResponse,
    "description": "Conflict — resource already exists or is in an incompatible state.",
}

RESPONSE_422 = {
    "description": "Validation error — request body or parameters failed validation.",
}

RESPONSE_500 = {
    "model": ErrorResponse,
    "description": "Internal server error.",
}

RESPONSE_503 = {
    "model": ErrorResponse,
    "description": "Service unavailable — RAG engine not yet initialized.",
}


def error_responses(*codes: int) -> dict[int, dict]:
    """Build a ``responses=`` dict for the given HTTP error codes.

    Usage::

        @router.get("/items", responses=error_responses(401, 404, 500))
    """
    mapping = {
        400: RESPONSE_400,
        401: RESPONSE_401,
        404: RESPONSE_404,
        409: RESPONSE_409,
        422: RESPONSE_422,
        500: RESPONSE_500,
        503: RESPONSE_503,
    }
    return {code: mapping[code] for code in codes if code in mapping}
