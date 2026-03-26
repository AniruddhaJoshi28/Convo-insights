"""Upload security: file size limits and filename sanitization."""

import re
from pathlib import PurePosixPath, PureWindowsPath

from inforag.config import settings
from inforag.exceptions import FileTooLargeError

# Strip everything except safe characters; collapse runs of underscores
_UNSAFE_CHARS_RE = re.compile(r"[^\w\s.\-]", re.UNICODE)
_MULTI_UNDERSCORE_RE = re.compile(r"_{2,}")


def sanitize_filename(filename: str | None) -> str:
    """Sanitize an uploaded filename to prevent path traversal and injection.

    - Strips directory components (handles both / and \\ separators)
    - Removes path traversal sequences (..)
    - Removes unsafe characters (keeps alphanumeric, spaces, hyphens, underscores, dots)
    - Falls back to 'uploaded_file' if nothing remains
    """
    if not filename:
        return "uploaded_file"

    # Extract just the filename part (strip any directory components)
    # Try both posix and windows path parsing to handle either separator
    name = PurePosixPath(filename).name
    name = PureWindowsPath(name).name

    # Remove any remaining traversal sequences
    name = name.replace("..", "")

    # Remove unsafe characters
    name = _UNSAFE_CHARS_RE.sub("_", name)
    name = _MULTI_UNDERSCORE_RE.sub("_", name)
    name = name.strip(" _.")

    if not name or name == ".":
        return "uploaded_file"

    return name


def validate_upload_size(content: bytes) -> None:
    """Raise FileTooLargeError if content exceeds the configured limit."""
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise FileTooLargeError(len(content), max_bytes)
