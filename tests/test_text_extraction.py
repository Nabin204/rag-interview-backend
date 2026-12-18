import pytest

from app.core.exceptions import EmptyDocumentError, UnsupportedFileError
from app.services.text_extraction import extract_text


def make_pdf(text: str) -> bytes:
    """Build a tiny valid one-page PDF containing `text` (no extra libraries needed)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF".encode()
    return out


def test_extracts_txt():
    assert extract_text("notes.txt", b"Hello\r\nworld") == "Hello\nworld"


def test_extension_check_is_case_insensitive():
    assert extract_text("NOTES.TXT", b"hi") == "hi"


def test_extracts_pdf_text():
    assert "Hello PDF world" in extract_text("doc.pdf", make_pdf("Hello PDF world"))


def test_rejects_unsupported_extension():
    with pytest.raises(UnsupportedFileError):
        extract_text("image.png", b"data")


def test_rejects_invalid_pdf():
    with pytest.raises(UnsupportedFileError):
        extract_text("broken.pdf", b"this is not a pdf")


def test_rejects_empty_text():
    with pytest.raises(EmptyDocumentError):
        extract_text("empty.txt", b"   \n  ")
