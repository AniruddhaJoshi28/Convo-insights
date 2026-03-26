"""Image serving endpoint for extracted document images."""

import re
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse, JSONResponse

import inforag.config as _cfg
from inforag.dependencies import verify_api_key
from inforag.models.responses import error_responses

router = APIRouter()

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".webp", ".svg"}

# Only allow safe filename characters: alphanumeric, hyphens, underscores, dots
_SAFE_FILENAME_RE = re.compile(r"^[a-zA-Z0-9_\-][a-zA-Z0-9_\-. ]*$")


@router.get(
    "/{document_id}/{filename}",
    summary="Serve document image",
    responses={
        200: {
            "description": "The image file.",
            "content": {
                "image/png": {},
                "image/jpeg": {},
                "image/gif": {},
                "image/webp": {},
                "image/svg+xml": {},
            },
        },
        **error_responses(400, 401, 404, 500),
    },
)
async def serve_image(
    document_id: str,
    filename: str,
    _auth: str = Depends(verify_api_key),
):
    """Serve an extracted image from document processing."""
    # --- Path traversal protection ---
    # Reject any path separators or traversal sequences
    if ".." in filename or "/" in filename or "\\" in filename:
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "INVALID_FILENAME", "message": "Invalid filename"}},
        )
    if not _SAFE_FILENAME_RE.match(filename):
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "INVALID_FILENAME", "message": "Invalid filename"}},
        )

    # Validate filename extension
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "INVALID_IMAGE_TYPE", "message": "Invalid file type"}},
        )

    # Search common image locations
    search_dirs = [
        Path(_cfg.settings.parser_output_dir),
        Path(_cfg.settings.upload_dir) / document_id,
        Path(_cfg.settings.working_dir),
        Path(_cfg.settings.kb_storage_dir),
    ]

    for base_dir in search_dirs:
        if not base_dir.is_dir():
            continue

        # Direct path
        candidate = base_dir / filename
        # Verify resolved path stays within base_dir (defense in depth)
        try:
            candidate.resolve().relative_to(base_dir.resolve())
        except ValueError:
            continue
        if candidate.is_file():
            return FileResponse(str(candidate))

        # Search recursively (limited depth)
        for match in base_dir.rglob(filename):
            try:
                match.resolve().relative_to(base_dir.resolve())
            except ValueError:
                continue
            if match.is_file():
                return FileResponse(str(match))

    return JSONResponse(
        status_code=404,
        content={"error": {"code": "IMAGE_NOT_FOUND", "message": "Image not found"}},
    )
