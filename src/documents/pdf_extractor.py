"""PDF text extraction with pypdf (text layer only; scanned PDFs need OCR)."""
from __future__ import annotations

import io
from dataclasses import dataclass


@dataclass
class ExtractionResult:
    success: bool
    text: str = ""
    error: str = ""
    pages: int = 0
    method: str = ""
    warnings: list | None = None


def extract_pdf(data: bytes, max_pages: int = 30) -> ExtractionResult:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError:
        return ExtractionResult(False, error="pypdf is not installed.", method="pypdf")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                return ExtractionResult(False, error="PDF is password-protected.", method="pypdf")
        n = len(reader.pages)
        texts, warnings = [], []
        for page in reader.pages[:max_pages]:
            texts.append(page.extract_text() or "")
        if n > max_pages:
            warnings.append(f"Only the first {max_pages} of {n} pages were read.")
    except (PdfReadError, ValueError, KeyError, OSError) as exc:
        return ExtractionResult(False, error=f"PDF could not be read ({exc.__class__.__name__}).", method="pypdf")
    text = "\n".join(t.strip() for t in texts if t.strip())
    if not text:
        return ExtractionResult(False, error="No text layer found - the PDF may be scanned. Export pages as images "
                                             "and use the screenshot scanner.", pages=n, method="pypdf")
    return ExtractionResult(True, text, pages=n, method="pypdf", warnings=warnings)
