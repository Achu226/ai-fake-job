"""DOCX text extraction (paragraphs and tables) with python-docx."""
from __future__ import annotations

import io

from src.documents.pdf_extractor import ExtractionResult


def extract_docx(data: bytes) -> ExtractionResult:
    try:
        import docx
    except ImportError:
        return ExtractionResult(False, error="python-docx is not installed.", method="python-docx")
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        return ExtractionResult(False, error=f"DOCX could not be read ({exc.__class__.__name__}).",
                                method="python-docx")
    parts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(dict.fromkeys(cells)))
    text = "\n".join(parts)
    if not text:
        return ExtractionResult(False, error="The document contains no text.", method="python-docx")
    return ExtractionResult(True, text, pages=0, method="python-docx")


def extract_txt(data: bytes) -> ExtractionResult:
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            text = data.decode(enc).strip()
            break
        except UnicodeDecodeError:
            continue
    else:
        return ExtractionResult(False, error="Text encoding not recognised.", method="text")
    if not text:
        return ExtractionResult(False, error="The file is empty.", method="text")
    return ExtractionResult(True, text, method=f"text ({enc})")
