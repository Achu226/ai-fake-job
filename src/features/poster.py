"""Poster-specific checks: QR codes printed on the poster and contact patterns typical of
WhatsApp/Instagram scam posters. Text-level scam rules live in ``risk_indicators``."""
from __future__ import annotations

import re

import numpy as np

from src.features.url_features import URL_SHORTENERS

PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\s-]{8,14}\d)(?!\d)")
FREE_MAIL = re.compile(r"[\w.+-]+@(gmail|yahoo|hotmail|outlook|rediffmail|ymail)\.", re.I)
WEBSITE = re.compile(r"\b(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|in|org|net|co|io)\b", re.I)
GUARANTEE = re.compile(r"\b(100\s*%\s*(job|placement)|job\s+guarantee|guaranteed\s+(job|placement)|"
                       r"placement\s+guarantee)\b", re.I)
ANY_QUAL = re.compile(r"\b(10th|12th|sslc|hsc)\s*(/|or|,)?\s*(pass|passed|12th|any\s+degree)|any\s+graduate|"
                      r"freshers?\s+(can|may)\s+apply|students?,?\s+housewives\b", re.I)


def find_qr_codes(image: bytes) -> list[str]:
    """Decode every QR code in the image (OpenCV). Returns the decoded strings, possibly empty."""
    import cv2

    arr = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return []
    ok, decoded, _, _ = cv2.QRCodeDetector().detectAndDecodeMulti(arr)
    return [d for d in (decoded if ok else []) if d]


def _host(url: str) -> str:
    return re.sub(r"^(https?://)?(www\.)?", "", url.lower()).split("/")[0]


def poster_flags(text: str) -> list[dict]:
    """Extra contact/claim checks for posters. Each flag: severity, text, evidence."""
    flags = []
    phones, mails = PHONE.findall(text), FREE_MAIL.findall(text)
    # A shortened link (bit.ly etc.) hides its destination, so it is not a website the candidate can verify.
    has_site = any(_host(m.group(0)) not in URL_SHORTENERS for m in WEBSITE.finditer(FREE_MAIL.sub("", text)))
    if (phones or mails) and not has_site:
        flags.append({"severity": "medium", "text": "Only a phone number or personal e-mail is given: no company "
                      "website, office address or careers page to verify.", "evidence": ""})
    if GUARANTEE.search(text):
        flags.append({"severity": "medium", "text": "Promises a guaranteed job or placement. Real employers cannot "
                      "guarantee selection before an interview.", "evidence": GUARANTEE.search(text).group(0)})
    if ANY_QUAL.search(text):
        flags.append({"severity": "low", "text": "Open to anyone regardless of qualification (common on mass "
                      "scam posters, weak on its own).", "evidence": ANY_QUAL.search(text).group(0)})
    return flags
