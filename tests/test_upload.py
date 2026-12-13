import io

import pytest
from pypdf import PdfReader, PdfWriter

from ingestion.upload import PDFRejected, check_pdf, check_text, load_pdf_bytes
from tests.helpers import make_blank_pdf, make_text_pdf

LONG_TEXT = "The Smart AgriBot monitors chili plants and predicts harvest time. " * 4


def test_valid_pdf_passes_and_returns_page_count():
    assert check_pdf(make_text_pdf(["one", "two", "three"])) == 3


def test_too_large_file_is_rejected():
    data = make_text_pdf(["x"]) + b"0" * (2 * 1024 * 1024)
    with pytest.raises(PDFRejected, match="limit is 1 MB"):
        check_pdf(data, max_mb=1)


def test_too_many_pages_is_rejected():
    with pytest.raises(PDFRejected, match="5 pages. The limit is 4"):
        check_pdf(make_blank_pdf(5), max_pages=4)


def test_non_pdf_is_rejected():
    with pytest.raises(PDFRejected, match="not a valid PDF"):
        check_pdf(b"PK\x03\x04 this is really a zip file")


def test_damaged_pdf_is_rejected():
    with pytest.raises(PDFRejected, match="could not be read"):
        check_pdf(b"%PDF-1.4\n garbage without any objects")


def test_password_protected_pdf_is_rejected():
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("secret")
    out = io.BytesIO()
    writer.write(out)
    with pytest.raises(PDFRejected, match="password"):
        check_pdf(out.getvalue())


def test_load_pdf_bytes_reads_text_and_uses_upload_name():
    documents = load_pdf_bytes(make_text_pdf([LONG_TEXT, "Page two"]), "my report.pdf")
    assert len(documents) == 2
    assert "Smart AgriBot" in documents[0].page_content
    assert all(d.metadata["source"] == "my report.pdf" for d in documents)


def test_scanned_pdf_without_text_is_rejected():
    documents = load_pdf_bytes(make_blank_pdf(2), "scan.pdf")
    with pytest.raises(PDFRejected, match="scanned"):
        check_text(documents)


def test_pdf_with_text_passes_text_check():
    documents = load_pdf_bytes(make_text_pdf([LONG_TEXT]), "ok.pdf")
    assert check_text(documents) >= 200


def test_blank_pdf_helper_really_has_no_text():
    reader = PdfReader(io.BytesIO(make_blank_pdf(1)))
    assert reader.pages[0].extract_text().strip() == ""
