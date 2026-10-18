"""Company-logo impersonation checks against a local set of verified reference logos.

Reference logos live in ``data/reference_logos/<company_name>/*.png|jpg``. Only add
logos obtained from the company's official sources. Without references the result is
always "Inconclusive". Similarity uses a perceptual difference hash, a colour
histogram and ORB keypoint matching; thresholds are heuristic and NOT validated on a
labeled impersonation dataset.
"""
from __future__ import annotations

import io
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

import config

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MATCH_THRESHOLD = 0.80
SIMILAR_THRESHOLD = 0.65


@dataclass
class LogoResult:
    status: str  # "Matches reference" | "Possible impersonation" | "No close match" | "Inconclusive"
    explanation: str
    claimed_company: str | None = None
    best_match: str | None = None
    best_score: float | None = None
    scores: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _load(image: bytes | Image.Image | Path) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    return Image.open(io.BytesIO(image)).convert("RGB")


def dhash(img: Image.Image, size: int = 16) -> np.ndarray:
    gray = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    return (arr[:, 1:] > arr[:, :-1]).flatten()


def hash_similarity(a: Image.Image, b: Image.Image) -> float:
    ha, hb = dhash(a), dhash(b)
    return float(1.0 - np.count_nonzero(ha != hb) / ha.size)


def histogram_similarity(a: Image.Image, b: Image.Image) -> float:
    def hist(img):
        arr = np.asarray(img.resize((128, 128)), dtype=np.uint8)
        h, _ = np.histogramdd(arr.reshape(-1, 3), bins=(8, 8, 8), range=((0, 256),) * 3)
        h = h.flatten()
        return h / (h.sum() or 1)

    ha, hb = hist(a), hist(b)
    return float(np.minimum(ha, hb).sum())  # histogram intersection in [0, 1]


def orb_similarity(a: Image.Image, b: Image.Image) -> float | None:
    try:
        import cv2
    except ImportError:
        return None
    ga = cv2.cvtColor(np.asarray(a.resize((256, 256))), cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(np.asarray(b.resize((256, 256))), cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=500)
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None or not ka or not kb:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(da, db)
    good = [m for m in matches if m.distance < 48]
    return float(len(good) / max(1, min(len(ka), len(kb))))


def combined_similarity(a: Image.Image, b: Image.Image) -> dict:
    h, c, o = hash_similarity(a, b), histogram_similarity(a, b), orb_similarity(a, b)
    score = 0.5 * h + 0.2 * c + (0.3 * min(1.0, o * 2) if o is not None else 0.3 * h)
    return {"hash": round(h, 3), "color": round(c, 3), "orb": None if o is None else round(o, 3),
            "combined": round(float(score), 3)}


def list_references(root: Path | None = None) -> dict[str, list[Path]]:
    root = root or config.REFERENCE_LOGOS_DIR
    refs: dict[str, list[Path]] = {}
    if not root.exists():
        return refs
    for company_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        files = [f for f in company_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
        if files:
            refs[company_dir.name] = files
    return refs


def compare_logo(image: bytes | Image.Image, claimed_company: str | None = None,
                 root: Path | None = None) -> LogoResult:
    refs = list_references(root)
    if not refs:
        return LogoResult("Inconclusive", "No verified reference logos are configured in "
                          "data/reference_logos/, so no trustworthy comparison is possible.", claimed_company)
    query = _load(image)
    scores = []
    for company, files in refs.items():
        best = max((combined_similarity(query, _load(f)) for f in files), key=lambda s: s["combined"])
        scores.append({"company": company, **best})
    scores.sort(key=lambda s: s["combined"], reverse=True)
    top = scores[0]
    claimed_norm = (claimed_company or "").strip().lower()
    result = LogoResult("No close match", "", claimed_company, top["company"], top["combined"], scores)
    if top["combined"] >= MATCH_THRESHOLD:
        if claimed_norm and claimed_norm != top["company"].lower():
            result.status = "Possible impersonation"
            result.explanation = (f"Logo closely resembles the verified '{top['company']}' logo, but the "
                                  f"listing claims to be '{claimed_company}'. Verify independently.")
        else:
            result.status = "Matches reference"
            result.explanation = (f"Logo resembles the verified '{top['company']}' reference. A matching "
                                  "logo does NOT prove the listing is genuine - logos are easy to copy.")
    elif top["combined"] >= SIMILAR_THRESHOLD:
        result.status = "Inconclusive"
        result.explanation = f"Partial similarity to '{top['company']}'; not strong enough to conclude."
    else:
        result.explanation = "No reference logo is similar. This is not evidence of fraud."
    return result
