"""
Checks and loading for PDFs that users upload in the Streamlit app.

All checks here run locally and cost nothing, so they happen before any
embedding (which costs money) and before an upload is counted against
the visitor's daily limit.
"""
import io
import logging
import os
import tempfile

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config import MAX_UPLOAD_MB, MAX_UPLOAD_PAGES, MIN_PDF_TEXT_CHARS
from ingestion.loader import load_pdf

logger = logging.getLogger(__name__)


class PDFRejected(Exception):
    """The uploaded file can't be used. The message is shown to the user."""


def check_pdf(data, max_mb=MAX_UPLOAD_MB, max_pages=MAX_UPLOAD_PAGES):
    """
    Check size, file type, encryption and page count. Returns the page count.
    Raises PDFRejected with a user-facing message if the file can't be used.
    """
    size_mb = len(data) / (1024 * 1024)
    if size_mb > max_mb:
        raise PDFRejected(f"The file is {size_mb:.1f} MB. The limit is {max_mb} MB.")

    # Every PDF starts with "%PDF-"; this catches renamed files of other types.
    if not data.lstrip()[:5] == b"%PDF-":
        raise PDFRejected("This file is not a valid PDF.")

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise PDFRejected("This PDF is password-protected. Please upload an unlocked copy.")
        pages = len(reader.pages)
    except PDFRejected:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError) as error:
        logger.warning("Unreadable PDF upload: %r", error)
        raise PDFRejected("This PDF could not be read. It may be damaged.") from error

    if pages == 0:
        raise PDFRejected("This PDF has no pages.")
    if pages > max_pages:
        raise PDFRejected(f"The PDF has {pages} pages. The limit is {max_pages} pages.")

    return pages


def load_pdf_bytes(data, filename):
    """
    Load an uploaded PDF into LangChain Documents. The file is written to a
    temporary file only while it is read, then deleted.
    """
    handle, temp_path = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
        documents = load_pdf(temp_path)
    finally:
        os.remove(temp_path)

    # Show the user's file name as the source, not the temporary path.
    for doc in documents:
        doc.metadata["source"] = filename
    return documents


def check_text(documents, min_chars=MIN_PDF_TEXT_CHARS):
    """Reject PDFs with (almost) no extractable text, e.g. scanned pages."""
    text_chars = sum(len(doc.page_content.strip()) for doc in documents)
    if text_chars < min_chars:
        raise PDFRejected(
            "No readable text was found in this PDF. It may be a scanned document "
            "(images of pages); this app can only read PDFs with selectable text."
        )
    return text_chars
