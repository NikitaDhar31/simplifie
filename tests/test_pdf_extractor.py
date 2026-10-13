import pytest

from conftest import make_pdf
from pdf_extractor import PDFExtractionError, extract_text


def test_extracts_text_from_synthetic_pdf(good_pdf):
    result = extract_text(good_pdf)
    assert result.page_count == 4
    assert "Photosynthesis" in result.text
    assert len(result.file_hash) == 64


def test_empty_bytes():
    with pytest.raises(PDFExtractionError, match="empty"):
        extract_text(b"")


def test_not_a_pdf():
    with pytest.raises(PDFExtractionError, match="does not look like a PDF"):
        extract_text(b"hello world, definitely not a pdf")


def test_corrupted_pdf(good_pdf):
    with pytest.raises(PDFExtractionError):
        extract_text(good_pdf[:200])


def test_blank_pages_look_scanned():
    with pytest.raises(PDFExtractionError, match="OCR"):
        extract_text(make_pdf(["", "", ""]))


def test_oversized_file():
    with pytest.raises(PDFExtractionError, match="larger than"):
        extract_text(b"%PDF-" + b"0" * (2 * 1024 * 1024), max_file_mb=1)


def test_too_many_pages(good_pdf):
    with pytest.raises(PDFExtractionError, match="limit"):
        extract_text(good_pdf, max_pages=2)
