"""Local PDF text extraction with PyMuPDF. Nothing here touches the network."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import List

import pymupdf

MIN_CHARS_PER_PAGE = 80  # below this on average, the PDF is probably scanned images


class PDFExtractionError(Exception):
    """Raised with a user-friendly message when a PDF cannot be used."""


@dataclass
class ExtractionResult:
    text: str
    page_count: int
    char_count: int
    file_hash: str
    warnings: List[str] = field(default_factory=list)
    pages: List[str] = field(default_factory=list)  # cleaned text of each page (index 0 = page 1)


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text(data: bytes, max_file_mb: int = 25, max_pages: int = 60) -> ExtractionResult:
    if not data:
        raise PDFExtractionError("The file is empty.")
    if len(data) > max_file_mb * 1024 * 1024:
        raise PDFExtractionError(
            f"The file is larger than {max_file_mb} MB. Please use a shorter lesson PDF."
        )
    if not data.lstrip()[:5].startswith(b"%PDF"):
        raise PDFExtractionError("This does not look like a PDF file.")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        raise PDFExtractionError("The PDF is corrupted or could not be opened.") from None

    with doc:
        if doc.needs_pass:
            raise PDFExtractionError("The PDF is password-protected. Remove the password and try again.")
        page_count = doc.page_count
        if page_count == 0:
            raise PDFExtractionError("The PDF has no pages.")
        if page_count > max_pages:
            raise PDFExtractionError(
                f"The PDF has {page_count} pages; the limit is {max_pages}. "
                "This app is designed for short (4-5 page) lessons."
            )
        try:
            pages = [page.get_text("text") for page in doc]
        except Exception:
            raise PDFExtractionError("Text could not be read from this PDF (it may be damaged).") from None

    text = _clean("\n\n".join(pages))
    if len(text) < MIN_CHARS_PER_PAGE * page_count:
        raise PDFExtractionError(
            "Very little text was found. This PDF is probably scanned images, and OCR "
            "(reading text from images) is not supported in version 1. "
            "Try a PDF with selectable text."
        )

    warnings: List[str] = []
    return ExtractionResult(
        text=text,
        page_count=page_count,
        char_count=len(text),
        file_hash=hashlib.sha256(data).hexdigest(),
        warnings=warnings,
        pages=[_clean(p) for p in pages],
    )
