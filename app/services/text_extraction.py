"""Step 1 of ingestion: turn an uploaded PDF or TXT file into plain text."""
import io
import os

from pypdf import PdfReader

from app.core.exceptions import EmptyDocumentError, UnsupportedFileError

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def get_extension(filename: str) -> str:
    return os.path.splitext(filename)[1].lower()


def _extract_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise UnsupportedFileError("Encrypted PDFs are not supported.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except UnsupportedFileError:
        raise
    except Exception as exc:  # pypdf raises several different error types
        raise UnsupportedFileError("The file is not a valid PDF.") from exc
    return "\n\n".join(pages)


def _decode_txt(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")  # also removes a BOM if present
    except UnicodeDecodeError:
        return data.decode("latin-1")  # never fails, good enough as a fallback


def extract_text(filename: str, data: bytes) -> str:
    """Return the text of a .pdf or .txt file. Raises a clear error otherwise."""
    extension = get_extension(filename)
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError("Only .pdf and .txt files are supported.")

    text = _extract_pdf(data) if extension == ".pdf" else _decode_txt(data)
    text = text.replace("\r\n", "\n").strip()
    if not text:
        raise EmptyDocumentError(
            "No text could be extracted. Scanned (image-only) PDFs are not supported."
        )
    return text
