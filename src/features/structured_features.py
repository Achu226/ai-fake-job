"""Engineered structured features for tree-based models (Random Forest, XGBoost).

All transformers here are stateless or fitted only on the training fold inside an
sklearn Pipeline, so no information leaks from validation/test data.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data.dataset_loader import BINARY_FIELDS, CATEGORICAL_FIELDS, TEXT_FIELDS
from src.features.risk_indicators import RULES, rule_counts

_UPPER = re.compile(r"[A-Z]")
_LETTER = re.compile(r"[A-Za-z]")

PRESENCE_FIELDS = TEXT_FIELDS[1:] + ["salary_range", "department"] + CATEGORICAL_FIELDS
NUMERIC_FEATURE_NAMES = (
    [f"bin_{c}" for c in BINARY_FIELDS] + [f"bin_{c}_unknown" for c in BINARY_FIELDS]
    + [f"has_{c}" for c in PRESENCE_FIELDS]
    + [f"logwords_{c}" for c in TEXT_FIELDS]
    + ["upper_ratio", "exclamations", "url_tokens", "email_tokens", "phone_tokens", "money_mentions"]
    + [f"rule_{r.rule_id}" for r in RULES]
)


def _present(value) -> int:
    if value is None:
        return 0
    if isinstance(value, float) and np.isnan(value):
        return 0
    return int(str(value).strip() not in ("", "nan", "None"))


PARALLEL_MIN_ROWS = 3000


def numeric_features(df: pd.DataFrame) -> np.ndarray:
    """Engineered features; large frames are processed in parallel chunks."""
    records = df.to_dict("records")
    if len(records) >= PARALLEL_MIN_ROWS:
        from joblib import Parallel, delayed

        chunks = [records[i:i + 1000] for i in range(0, len(records), 1000)]
        parts = Parallel(n_jobs=-1, prefer="processes")(delayed(_rows)(c) for c in chunks)
        return np.vstack(parts).astype(np.float32)
    return _rows(records)


def _rows(records: list[dict]) -> np.ndarray:
    rows = []
    for rec in records:
        raw_text = " ".join(str(rec.get(f) or "") for f in TEXT_FIELDS)
        text = str(rec.get("text") or "")
        letters = len(_LETTER.findall(raw_text)) or 1
        bins = [rec.get(c) for c in BINARY_FIELDS]
        bin_vals = [0.0 if (b is None or (isinstance(b, float) and np.isnan(b))) else float(b) for b in bins]
        bin_unknown = [1.0 if (b is None or (isinstance(b, float) and np.isnan(b))) else 0.0 for b in bins]
        counts = rule_counts(raw_text)
        row = (bin_vals + bin_unknown
               + [_present(rec.get(c)) for c in PRESENCE_FIELDS]
               + [float(np.log1p(len(str(rec.get(c) or "").split()))) for c in TEXT_FIELDS]
               + [len(_UPPER.findall(raw_text)) / letters, raw_text.count("!"),
                  text.count("urltoken"), text.count("emailtoken"), text.count("phonetoken"),
                  text.count("dollarsign") + text.count("rupeesign") + text.count("eurosign")
                  + text.count("poundsign")]
               + [float(counts[r.rule_id]) for r in RULES])
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)


class StructuredFeatures(BaseEstimator, TransformerMixin):
    """Stateless transformer producing the engineered numeric feature matrix."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return numeric_features(X)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(NUMERIC_FEATURE_NAMES, dtype=object)


class CategoricalCleaner(BaseEstimator, TransformerMixin):
    """Fills blanks with 'unknown' so the OneHotEncoder sees a consistent vocabulary."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = pd.DataFrame(X, columns=CATEGORICAL_FIELDS) if not isinstance(X, pd.DataFrame) else X
        return frame[CATEGORICAL_FIELDS].map(
            lambda v: str(v).strip().lower() if _present(v) else "unknown").to_numpy(dtype=object)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(CATEGORICAL_FIELDS, dtype=object)
