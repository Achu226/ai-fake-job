"""Reusable text and dataset preprocessing.

``prepare_dataset`` produces a cleaned copy of a dataset with:
  * all schema fields present (missing ones filled with empty / NaN markers),
  * ``label`` (1 fraudulent / 0 genuine / NaN unknown),
  * ``text``  - normalised combined text for TF-IDF models,
  * ``dl_text`` - lightly cleaned combined text for transformers,
  * ``content_hash`` - hash of the normalised text (used for leakage checks).
The original file is never modified.
"""
from __future__ import annotations

import html
import re
import unicodedata

import numpy as np
import pandas as pd

from src.data.dataset_loader import (BINARY_FIELDS, CATEGORICAL_FIELDS, LABEL_COLUMN, OTHER_FIELDS,
                                     TEXT_FIELDS)
from src.data.validation import normalize_labels
from src.utils.metrics_helpers import sha256_text

# EMSCAD anonymisation placeholders look like #URL_0123abcd...# / #EMAIL_...# / #PHONE_...#
_PLACEHOLDER = re.compile(r"#(URL|EMAIL|PHONE)_[0-9a-f]+#", re.IGNORECASE)
_URL = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
_JOINED_SENTENCE = re.compile(r"(?<=[a-z.!?:;])(?=[A-Z][a-z])")
_NON_TEXT = re.compile(r"[^\w\s$€£₹%!?.,'-]", re.UNICODE)
_SPACES = re.compile(r"\s+")

DL_FIELD_ORDER = ["title", "description", "requirements", "benefits", "company_profile"]


def _to_str(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if value is pd.NA:
        return ""
    return str(value)


def basic_normalize(text) -> str:
    """Unicode/HTML normalisation shared by all pipelines (keeps case and punctuation)."""
    text = _to_str(text)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace(" ", " ").replace("​", "")
    text = _JOINED_SENTENCE.sub(" ", text)  # "experience.We are" -> "experience. We are"
    return _SPACES.sub(" ", text).strip()


def clean_text(text) -> str:
    """Normalisation for bag-of-words models: lower-case, identifiers replaced by tokens."""
    text = basic_normalize(text)
    text = _PLACEHOLDER.sub(lambda m: f" {m.group(1).lower()}token ", text)
    text = _URL.sub(" urltoken ", text)
    text = _EMAIL.sub(" emailtoken ", text)
    text = _PHONE.sub(" phonetoken ", text)
    text = text.lower()
    text = text.replace("$", " dollarsign ").replace("₹", " rupeesign ").replace("€", " eurosign ")
    text = text.replace("£", " poundsign ")
    text = _NON_TEXT.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def light_clean(text) -> str:
    """Normalisation for transformers: keeps casing/punctuation, replaces identifiers."""
    text = basic_normalize(text)
    text = _PLACEHOLDER.sub(lambda m: f"[{m.group(1).upper()}]", text)
    text = _URL.sub("[URL]", text)
    text = _EMAIL.sub("[EMAIL]", text)
    return _PHONE.sub("[PHONE]", text)


def normalize_ocr_text(text: str) -> str:
    """Fix common OCR artefacts: hyphenated line breaks, stray line breaks, bullets."""
    text = _to_str(text).replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[•●▪■◦]", "-", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [ln.strip() for ln in text.split("\n")]
    return "\n".join(lines).strip()


def combine_fields(row: dict | pd.Series, fields: list[str] = TEXT_FIELDS, sep: str = " . ") -> str:
    parts = [basic_normalize(row.get(f, "")) for f in fields]
    return sep.join(p for p in parts if p)


def dl_text_from_row(row: dict | pd.Series) -> str:
    parts = []
    for f in DL_FIELD_ORDER:
        value = light_clean(row.get(f, ""))
        if value:
            parts.append(value)
    return " [SEP] ".join(parts)


def ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Add any missing schema columns so downstream feature code can rely on them."""
    out = df.copy()
    for col in TEXT_FIELDS + CATEGORICAL_FIELDS + OTHER_FIELDS:
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].map(_to_str).astype(object)
    for col in BINARY_FIELDS:
        if col not in out.columns:
            out[col] = np.nan  # unknown, not 0
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def add_derived_text(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    records = out.to_dict("records")
    combined = [combine_fields(r) for r in records]
    out["text"] = [clean_text(t) for t in combined]
    out["dl_text"] = [dl_text_from_row(r) for r in records]
    out["content_hash"] = [sha256_text(t) for t in out["text"]]
    return out


def prepare_dataset(df: pd.DataFrame, label_column: str = LABEL_COLUMN,
                    drop_unlabeled: bool = True) -> pd.DataFrame:
    """Clean a raw dataset. Unlabeled / invalid-label rows are dropped, never relabelled."""
    out = df.copy()
    if "text" in out.columns and "description" not in out.columns:
        out = out.rename(columns={"text": "description"})
    out = ensure_schema(out)
    if label_column in out.columns:
        out["label"] = normalize_labels(out[label_column])
    else:
        out["label"] = np.nan
    if drop_unlabeled:
        out = out[out["label"].notna()].copy()
        out["label"] = out["label"].astype(int)
    out = add_derived_text(out)
    out = out[out["text"].str.len() > 0].copy()
    out = out.reset_index(drop=True)
    out.insert(0, "row_id", np.arange(len(out)))
    return out


def single_record_frame(record: dict) -> pd.DataFrame:
    """Turn one job/message input into a one-row frame with the training schema."""
    frame = ensure_schema(pd.DataFrame([record]))
    return add_derived_text(frame)
