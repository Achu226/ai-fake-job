import io
import zipfile

import pytest
from PIL import Image

import config
from src.documents import ocr
from src.documents.extractor import extract_text
from src.documents.pdf_extractor import extract_pdf
from src.security.file_validation import validate_upload
from src.utils.paths import safe_join, sanitize_filename


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(buf, "PNG")
    return buf.getvalue()


def _docx(text="Pay registration fee") -> bytes:
    import docx

    d = docx.Document()
    d.add_paragraph(text)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _pdf_without_text() -> bytes:
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(200, 200)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def test_extension_and_signature_checks():
    assert not validate_upload(b"MZ...", "malware.exe").ok
    assert not validate_upload(b"hello", "fake.pdf").ok            # signature mismatch
    assert not validate_upload(b"", "empty.txt").ok
    assert not validate_upload(_png(), "image.jpg").ok              # PNG bytes with .jpg extension
    assert validate_upload(_png(), "image.png").ok
    assert validate_upload(b"plain text job ad", "ad.txt").ok
    assert not validate_upload(b"\x00\x01binary", "ad.txt").ok
    assert validate_upload(_docx(), "offer.docx").ok
    assert validate_upload(_pdf_without_text(), "x.pdf").ok


def test_size_limit():
    big = b"a" * (2 * 1024 * 1024)
    assert "limit" in validate_upload(big, "big.txt", max_mb=1).error


def test_docx_without_document_rejected():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", "x")
    assert not validate_upload(buf.getvalue(), "x.docx").ok


def test_filename_sanitising_and_traversal():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("C:\\Windows\\system32\\evil.dll") == "evil.dll"
    assert "/" not in sanitize_filename("a/b/c.txt")
    with pytest.raises(ValueError):
        safe_join(config.DATA_DIR, "..", "outside.txt")
    assert safe_join(config.DATA_DIR, "inside.txt").parent == config.DATA_DIR.resolve()


def test_ocr_missing_tesseract_is_handled(monkeypatch):
    monkeypatch.setattr(ocr, "tesseract_path", lambda: None)
    res = ocr.run_ocr(_png())
    assert not res.success and "not installed" in res.error
    result, info = extract_text(_png(), "shot.png")
    assert not result.success and info["kind"] == "image"


def test_ocr_bad_image_handled(monkeypatch):
    monkeypatch.setattr(ocr, "tesseract_status", lambda: {"available": True, "languages": ["eng"], "path": "x",
                                                          "version": "test"})
    res = ocr.run_ocr(b"not an image")
    assert not res.success and "could not be processed" in res.error


def test_pdf_extraction_failures():
    assert "No text layer" in extract_pdf(_pdf_without_text()).error
    assert not extract_pdf(b"%PDF-1.4 garbage").success


def test_extract_dispatch_docx_txt():
    res, info = extract_text(_docx("Earn money from home"), "a.docx")
    assert res.success and "Earn money" in res.text and info["kind"] == "docx"
    res, _ = extract_text("Job ad text".encode("utf-8"), "a.txt")
    assert res.success and res.text == "Job ad text"
    res, _ = extract_text(b"whatever", "a.exe")
    assert not res.success and res.method == "validation"
