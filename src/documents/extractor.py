"""Single entry point: validate an upload, then extract text by file type."""
from __future__ import annotations

import config
from src.documents.docx_extractor import extract_docx, extract_txt
from src.documents.ocr import run_ocr
from src.documents.pdf_extractor import ExtractionResult, extract_pdf
from src.security.file_validation import validate_upload


def extract_text(data: bytes, filename: str, ocr_languages: str = "eng") -> tuple[ExtractionResult, dict]:
    check = validate_upload(data, filename, allowed_kinds={"pdf", "docx", "txt", "image"})
    info = {"filename": check.filename, "kind": check.kind, "size": check.size, "mime": check.mime}
    if not check.ok:
        return ExtractionResult(False, error=check.error, method="validation"), info
    if check.kind == "pdf":
        return extract_pdf(data, config.load_settings()["uploads"]["max_pdf_pages"]), info
    if check.kind == "docx":
        return extract_docx(data), info
    if check.kind == "txt":
        return extract_txt(data), info
    ocr = run_ocr(data, ocr_languages)
    info["ocr_confidence"] = ocr.mean_confidence
    info["ocr_steps"] = ocr.steps
    return ExtractionResult(ocr.success, ocr.text, ocr.error, method="tesseract OCR"), info
