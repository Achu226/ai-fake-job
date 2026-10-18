"""Upload validation: extension allow-list, magic-byte (MIME) sniffing, size limits and
archive / decompression-bomb checks. Uploaded content is only parsed, never executed."""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass

import config
from src.utils.paths import sanitize_filename

ALLOWED = {
    ".pdf": ("pdf", "application/pdf"),
    ".docx": ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ".txt": ("txt", "text/plain"),
    ".png": ("image", "image/png"),
    ".jpg": ("image", "image/jpeg"),
    ".jpeg": ("image", "image/jpeg"),
    ".webp": ("image", "image/webp"),
    ".bmp": ("image", "image/bmp"),
    ".csv": ("csv", "text/csv"),
}
MAX_DOCX_UNCOMPRESSED = 50 * 1024 * 1024


@dataclass
class FileCheck:
    ok: bool
    filename: str
    extension: str = ""
    kind: str = ""
    mime: str = ""
    size: int = 0
    error: str = ""


def sniff_kind(data: bytes) -> str | None:
    if data.startswith(b"%PDF-"):
        return "pdf"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data.startswith(b"BM"):
        return "bmp"
    if data.startswith(b"PK\x03\x04"):
        return "zip"
    return None


def _is_text(data: bytes) -> bool:
    if b"\x00" in data[:8192]:
        return False
    for enc in ("utf-8", "utf-16", "cp1252"):
        try:
            data[:65536].decode(enc)
            return True
        except UnicodeDecodeError:
            continue
    return False


def validate_upload(data: bytes, filename: str, allowed_kinds: set[str] | None = None,
                    max_mb: float | None = None) -> FileCheck:
    settings = config.load_settings()["uploads"]
    max_bytes = int((max_mb or settings["max_file_mb"]) * 1024 * 1024)
    name = sanitize_filename(filename)
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    check = FileCheck(False, name, ext, size=len(data))
    if ext not in ALLOWED:
        check.error = f"File type '{ext or 'none'}' is not allowed."
        return check
    kind, mime = ALLOWED[ext]
    check.kind, check.mime = kind, mime
    if allowed_kinds and kind not in allowed_kinds:
        check.error = f"'{kind}' files are not accepted here."
        return check
    if len(data) == 0:
        check.error = "File is empty."
        return check
    if len(data) > max_bytes:
        check.error = f"File exceeds the {max_bytes // (1024 * 1024)} MB limit."
        return check
    sniffed = sniff_kind(data)
    if kind == "pdf" and sniffed != "pdf":
        check.error = "Content is not a valid PDF (signature mismatch)."
    elif kind == "image":
        expected = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp", ".bmp": "bmp"}[ext]
        if sniffed != expected:
            check.error = "Image content does not match its extension."
        else:
            check.error = _check_image(data, settings["max_image_pixels"])
    elif kind == "docx":
        check.error = _check_docx(data) if sniffed == "zip" else "Content is not a valid DOCX file."
    elif kind in ("txt", "csv") and (sniffed is not None or not _is_text(data)):
        check.error = "File does not contain plain text."
    check.ok = not check.error
    return check


def _check_image(data: bytes, max_pixels: int) -> str:
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as img:
            w, h = img.size
            if w * h > max_pixels:
                return "Image dimensions are too large."
            img.verify()
    except Exception:
        return "Image could not be decoded."
    return ""


def _check_docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            if "word/document.xml" not in names:
                return "Archive is not a Word document."
            if sum(i.file_size for i in zf.infolist()) > MAX_DOCX_UNCOMPRESSED:
                return "Document expands to an unsafe size."
            if any(n.startswith("/") or ".." in n for n in names):
                return "Document contains unsafe paths."
            if any(n.lower().endswith(("vbaproject.bin",)) for n in names):
                return "Macro-enabled content is not accepted."
    except zipfile.BadZipFile:
        return "Corrupted DOCX file."
    return ""
