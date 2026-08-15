"""
File-system tools for the LLM File Assistant assignment.

Supported file types:
- PDF: extracted with pypdf
- DOCX: extracted with python-docx
- TXT: read as UTF-8 text

The functions return JSON-serializable dictionaries/lists so they can be
used directly as LLM tools.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import re

from docx import Document
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def _file_metadata(path: Path) -> dict[str, Any]:
    """Build common metadata for a file."""
    stat = path.stat()
    return {
        "name": path.name,
        "path": str(path),
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "modified_date": datetime.fromtimestamp(stat.st_mtime).isoformat(
            timespec="seconds"
        ),
    }


def _extract_text(path: Path) -> str:
    """Extract plain text from PDF, TXT, or DOCX."""
    extension = path.suffix.lower()

    if extension == ".txt":
        return path.read_text(encoding="utf-8")

    if extension == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n".join(pages).strip()

    if extension == ".docx":
        document = Document(str(path))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        return "\n".join(paragraphs).strip()

    raise ValueError(
        f"Unsupported file type: {extension}. "
        f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def read_file(filepath: str) -> dict[str, Any]:
    """
    Read a resume/document and return its text plus metadata.

    Returns:
        {
            "success": bool,
            "content": str,
            "metadata": dict,
            "error": str | None
        }
    """
    try:
        path = Path(filepath)

        if not path.exists():
            return {
                "success": False,
                "content": "",
                "metadata": {},
                "error": f"File not found: {filepath}",
            }

        if not path.is_file():
            return {
                "success": False,
                "content": "",
                "metadata": {},
                "error": f"Path is not a file: {filepath}",
            }

        metadata = _file_metadata(path)
        content = _extract_text(path)

        return {
            "success": True,
            "content": content,
            "metadata": metadata,
            "error": None,
        }

    except PermissionError:
        return {
            "success": False,
            "content": "",
            "metadata": {},
            "error": f"Permission denied: {filepath}",
        }
    except Exception as exc:
        return {
            "success": False,
            "content": "",
            "metadata": {},
            "error": f"{type(exc).__name__}: {exc}",
        }


def list_files(directory: str, extension: str | None = None) -> list[dict[str, Any]]:
    """
    List files in a directory and optionally filter by extension.

    The search is non-recursive by default, matching the assignment's
    'list files in a directory' requirement.
    """
    try:
        directory_path = Path(directory)

        if not directory_path.exists():
            return [{"error": f"Directory not found: {directory}"}]

        if not directory_path.is_dir():
            return [{"error": f"Path is not a directory: {directory}"}]

        normalized_extension = None
        if extension:
            normalized_extension = extension.lower()
            if not normalized_extension.startswith("."):
                normalized_extension = "." + normalized_extension

        results = []
        for path in sorted(directory_path.iterdir(), key=lambda p: p.name.lower()):
            if not path.is_file():
                continue
            if normalized_extension and path.suffix.lower() != normalized_extension:
                continue
            results.append(_file_metadata(path))

        return results

    except PermissionError:
        return [{"error": f"Permission denied: {directory}"}]
    except Exception as exc:
        return [{"error": f"{type(exc).__name__}: {exc}"}]


def write_file(filepath: str, content: str) -> dict[str, Any]:
    """
    Write text content to a file, creating parent directories when needed.
    """
    try:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

        return {
            "success": True,
            "filepath": str(path),
            "size_bytes": path.stat().st_size,
            "message": "File written successfully.",
            "error": None,
        }

    except PermissionError:
        return {
            "success": False,
            "filepath": filepath,
            "message": "",
            "error": f"Permission denied: {filepath}",
        }
    except Exception as exc:
        return {
            "success": False,
            "filepath": filepath,
            "message": "",
            "error": f"{type(exc).__name__}: {exc}",
        }


def search_in_file(
    filepath: str,
    keyword: str,
) -> dict[str, Any]:
    """
    Case-insensitively search a supported document and return matching
    lines with surrounding context.

    'context' contains up to one line before and one line after each match.
    """
    if not keyword:
        return {
            "success": False,
            "filepath": filepath,
            "keyword": keyword,
            "match_count": 0,
            "matches": [],
            "error": "Keyword cannot be empty.",
        }

    result = read_file(filepath)
    if not result["success"]:
        return {
            "success": False,
            "filepath": filepath,
            "keyword": keyword,
            "match_count": 0,
            "matches": [],
            "error": result["error"],
        }

    lines = result["content"].splitlines()
    keyword_pattern = re.compile(re.escape(keyword), re.IGNORECASE)
    matches = []

    for index, line in enumerate(lines):
        if keyword_pattern.search(line):
            start = max(0, index - 1)
            end = min(len(lines), index + 2)
            context = "\n".join(lines[start:end])

            matches.append(
                {
                    "line_number": index + 1,
                    "matched_line": line,
                    "context": context,
                }
            )

    return {
        "success": True,
        "filepath": filepath,
        "keyword": keyword,
        "match_count": len(matches),
        "matches": matches,
        "error": None,
    }
