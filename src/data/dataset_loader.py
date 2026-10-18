"""Dataset loading and schema mapping.

The reference schema is the EMSCAD "Real or Fake Job Posting" dataset
(``fake_job_postings.csv``) with ``fraudulent`` as the binary label. Other datasets
can be mapped onto this schema with :func:`apply_schema_mapping`.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import IO

import pandas as pd

import config
from src.utils.paths import safe_join, sanitize_filename

LABEL_COLUMN = "fraudulent"

TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
CATEGORICAL_FIELDS = ["employment_type", "required_experience", "required_education",
                      "industry", "function"]
BINARY_FIELDS = ["telecommuting", "has_company_logo", "has_questions"]
OTHER_FIELDS = ["location", "department", "salary_range"]
SCHEMA_FIELDS = TEXT_FIELDS + CATEGORICAL_FIELDS + BINARY_FIELDS + OTHER_FIELDS
# A dataset is usable for text models if at least one of these is present.
MINIMUM_TEXT_FIELDS = ["description", "title", "text"]

MAX_CSV_BYTES = 300 * 1024 * 1024


class DatasetError(ValueError):
    """Raised when a dataset cannot be loaded or is unusable."""


def load_csv(source: str | Path | IO[bytes] | bytes, max_rows: int | None = None) -> pd.DataFrame:
    """Load a CSV from a path, bytes or a file-like object with defensive limits."""
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise DatasetError(f"Dataset file not found: {path.name}")
            if path.stat().st_size > MAX_CSV_BYTES:
                raise DatasetError("Dataset file is larger than the 300 MB limit")
            df = pd.read_csv(path, nrows=max_rows, low_memory=False)
        else:
            data = source if isinstance(source, bytes) else source.read()
            if len(data) > MAX_CSV_BYTES:
                raise DatasetError("Dataset file is larger than the 300 MB limit")
            df = pd.read_csv(io.BytesIO(data), nrows=max_rows, low_memory=False)
    except DatasetError:
        raise
    except (pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError) as exc:
        raise DatasetError(f"Could not parse CSV: {exc.__class__.__name__}") from exc
    if df.empty:
        raise DatasetError("Dataset contains no rows")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def apply_schema_mapping(df: pd.DataFrame, mapping: dict[str, str] | None) -> pd.DataFrame:
    """Rename source columns to schema columns. ``mapping`` is {schema_field: source_column}."""
    if not mapping:
        return df.copy()
    rename = {}
    for target, source in mapping.items():
        if not source:
            continue
        if source not in df.columns:
            raise DatasetError(f"Mapped column '{source}' does not exist in the dataset")
        rename[source] = target
    out = df.rename(columns=rename)
    # If several sources map to the same target keep the first occurrence.
    return out.loc[:, ~out.columns.duplicated()].copy()


def suggest_mapping(columns: list[str]) -> dict[str, str]:
    """Best-effort automatic mapping of common alternative column names."""
    aliases = {
        "title": ["title", "job_title", "position"],
        "description": ["description", "job_description", "text", "body", "content", "message"],
        "company_profile": ["company_profile", "company_description", "about_company"],
        "requirements": ["requirements", "qualifications"],
        "benefits": ["benefits", "perks"],
        "fraudulent": ["fraudulent", "label", "is_fake", "fake", "scam", "is_scam", "target", "class"],
        "employment_type": ["employment_type", "job_type"],
        "location": ["location", "city"],
        "salary_range": ["salary_range", "salary"],
        "industry": ["industry"],
        "function": ["function", "job_function"],
        "telecommuting": ["telecommuting", "remote"],
        "has_company_logo": ["has_company_logo", "logo"],
        "has_questions": ["has_questions"],
        "required_experience": ["required_experience", "experience"],
        "required_education": ["required_education", "education"],
    }
    lower = {c.lower(): c for c in columns}
    mapping = {}
    for target, names in aliases.items():
        for name in names:
            if name in lower:
                mapping[target] = lower[name]
                break
    return mapping


def list_raw_datasets() -> list[Path]:
    paths = sorted(config.RAW_DIR.glob("*.csv")) + sorted(config.UPLOADS_DIR.glob("*.csv"))
    return [p for p in paths if p.is_file()]


def save_uploaded_dataset(data: bytes, filename: str, external: bool = False) -> Path:
    """Persist an uploaded CSV without modifying it (originals are preserved)."""
    folder = config.EXTERNAL_TEST_DIR if external else config.UPLOADS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    name = sanitize_filename(filename)
    if not name.lower().endswith(".csv"):
        name += ".csv"
    target = safe_join(folder, name)
    stem, n = target.stem, 1
    while target.exists():
        target = safe_join(folder, f"{stem}_{n}.csv")
        n += 1
    target.write_bytes(data)
    return target
