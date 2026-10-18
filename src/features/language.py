"""Script / code-mixing detection for English and Indian languages.

This is a transparent Unicode-script and lexicon analysis, not a trained language
model. The fraud models were trained on English (EMSCAD) data only, so predictions on
Tamil, Hindi or code-mixed text are NOT validated; the decision engine routes such
inputs to human review.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

SCRIPT_RANGES = {
    "Tamil": (0x0B80, 0x0BFF), "Devanagari (Hindi/Marathi)": (0x0900, 0x097F),
    "Telugu": (0x0C00, 0x0C7F), "Kannada": (0x0C80, 0x0CFF), "Malayalam": (0x0D00, 0x0D7F),
    "Bengali": (0x0980, 0x09FF), "Gujarati": (0x0A80, 0x0AFF), "Gurmukhi (Punjabi)": (0x0A00, 0x0A7F),
}
# Small romanised-marker lexicons (Tanglish / Hinglish). High-precision function words only.
ROMANISED_MARKERS = {
    "Tamil (romanised)": {"irukku", "irukkanga", "panna", "pannunga", "sollunga", "venum", "vendam",
                          "illa", "romba", "enna", "unga", "neenga", "vela", "kattanum", "anuppunga",
                          "seyyunga", "naalaikku", "inniku"},
    "Hindi (romanised)": {"hai", "hain", "nahi", "karo", "kijiye", "aap", "apko", "aapko", "kya", "bhejo",
                          "paisa", "naukri", "zaroor", "jaldi", "abhi", "dijiye", "milega", "chahiye"},
}
_WORD = re.compile(r"[a-z]+")


@dataclass
class LanguageReport:
    script_shares: dict[str, float] = field(default_factory=dict)
    romanised_hits: dict[str, list[str]] = field(default_factory=dict)
    non_latin_share: float = 0.0
    primary: str = "English/Latin"
    code_mixed: bool = False
    validated_for_model: bool = True
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def analyze_language(text: str) -> LanguageReport:
    text = text or ""
    letters = [ch for ch in text if ch.isalpha()]
    total = len(letters) or 1
    counts = {"Latin": sum(1 for ch in letters if ch.isascii())}
    for name, (lo, hi) in SCRIPT_RANGES.items():
        n = sum(1 for ch in letters if lo <= ord(ch) <= hi)
        if n:
            counts[name] = n
    shares = {k: round(v / total, 3) for k, v in counts.items() if v}
    words = set(_WORD.findall(text.lower()))
    hits = {lang: sorted(words & markers) for lang, markers in ROMANISED_MARKERS.items()}
    hits = {k: v for k, v in hits.items() if len(v) >= 2}
    report = LanguageReport(script_shares=shares, romanised_hits=hits)
    report.non_latin_share = round(1 - shares.get("Latin", 0.0), 3) if letters else 0.0
    scripts_present = [k for k, v in shares.items() if v >= 0.05]
    if scripts_present:
        report.primary = max(shares, key=shares.get)
    report.code_mixed = len(scripts_present) >= 2 or bool(hits)
    report.validated_for_model = report.non_latin_share < 0.05 and not hits
    if report.code_mixed:
        report.note = ("Mixed-language or romanised Indian-language text detected. The trained models "
                       "were evaluated on English data only; treat model scores as unvalidated.")
    elif not report.validated_for_model:
        report.note = "Non-English script detected; model scores are not validated for this language."
    return report
