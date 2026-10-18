"""OCR for screenshots using Tesseract (pytesseract) with OpenCV pre-processing.

Tesseract is an external program. Install it (Windows: https://github.com/UB-Mannheim/tesseract/wiki)
and, if it is not on PATH, set ``TESSERACT_CMD`` to the full path of ``tesseract.exe``.
When it is missing, ``run_ocr`` returns a failed result with instructions instead of raising.
"""
from __future__ import annotations

import io
import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.data.preprocessing import normalize_ocr_text

DEFAULT_WINDOWS_PATHS = [r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                         r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"]


@dataclass
class OCRResult:
    success: bool
    text: str = ""
    mean_confidence: float | None = None
    error: str = ""
    steps: list[str] = field(default_factory=list)
    languages: str = "eng"

    def to_dict(self) -> dict:
        return asdict(self)


def tesseract_path() -> str | None:
    env = os.getenv("TESSERACT_CMD")
    if env and Path(env).exists():
        return env
    found = shutil.which("tesseract")
    if found:
        return found
    return next((p for p in DEFAULT_WINDOWS_PATHS if Path(p).exists()), None)


def tesseract_status() -> dict:
    path = tesseract_path()
    if not path:
        return {"available": False, "message": "Tesseract OCR is not installed or not on PATH (set TESSERACT_CMD)."}
    try:
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = path
        version = str(pytesseract.get_tesseract_version())
        langs = pytesseract.get_languages(config="")
        return {"available": True, "path": path, "version": version, "languages": langs}
    except Exception as exc:
        return {"available": False, "message": f"Tesseract found but not usable ({exc.__class__.__name__})."}


def preprocess_image(img: Image.Image) -> tuple[np.ndarray, list[str]]:
    """Grayscale, upscale small images, denoise and adaptive-threshold for OCR."""
    import cv2

    steps = []
    img = ImageOps.exif_transpose(img).convert("RGB")
    arr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    steps.append("grayscale")
    h, w = arr.shape
    if max(h, w) < 1500:
        scale = 1500 / max(h, w)
        arr = cv2.resize(arr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        steps.append(f"upscaled x{scale:.1f}")
    arr = cv2.fastNlMeansDenoising(arr, h=10)
    steps.append("denoised")
    if arr.mean() < 110:  # dark-mode screenshot: invert so text is dark on light
        arr = 255 - arr
        steps.append("inverted (dark background)")
    arr = cv2.adaptiveThreshold(arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
    steps.append("adaptive threshold")
    return arr, steps


def run_ocr(data: bytes | Image.Image, languages: str = "eng") -> OCRResult:
    status = tesseract_status()
    if not status["available"]:
        return OCRResult(False, error=status["message"] + " You can still paste the advertisement text manually.")
    import pytesseract

    try:
        img = data if isinstance(data, Image.Image) else Image.open(io.BytesIO(data))
        processed, steps = preprocess_image(img)
    except Exception as exc:
        return OCRResult(False, error=f"Image could not be processed ({exc.__class__.__name__}).")
    available = set(status.get("languages", []))
    langs = "+".join(lang for lang in languages.split("+") if lang in available) or "eng"
    try:
        data_out = pytesseract.image_to_data(processed, lang=langs, output_type=pytesseract.Output.DICT,
                                             timeout=60)
        text = pytesseract.image_to_string(processed, lang=langs, timeout=60)
    except RuntimeError:
        return OCRResult(False, error="OCR timed out.", steps=steps)
    except Exception as exc:
        return OCRResult(False, error=f"OCR failed ({exc.__class__.__name__}).", steps=steps)
    confs = [float(c) for c in data_out.get("conf", []) if str(c) not in ("-1", "") and float(c) >= 0]
    text = normalize_ocr_text(text)
    if not text:
        return OCRResult(False, error="No text was recognised in the image.", steps=steps, languages=langs)
    return OCRResult(True, text, round(float(np.mean(confs)), 1) if confs else None, steps=steps, languages=langs)
