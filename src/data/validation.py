"""Dataset validation: schema checks, label validation, missing values, duplicates, imbalance."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from src.data.dataset_loader import LABEL_COLUMN, MINIMUM_TEXT_FIELDS, SCHEMA_FIELDS, TEXT_FIELDS

POSITIVE_LABELS = {"1", "1.0", "true", "yes", "fake", "fraud", "fraudulent", "scam", "spam"}
NEGATIVE_LABELS = {"0", "0.0", "false", "no", "real", "genuine", "legit", "legitimate", "ham"}
IMBALANCE_WARNING_RATIO = 0.2  # minority share below 20% triggers a warning


@dataclass
class ValidationReport:
    n_rows: int
    n_columns: int
    present_schema_fields: list[str]
    missing_schema_fields: list[str]
    missing_values: dict[str, int]
    duplicate_rows: int
    duplicate_texts: int
    label_column: str | None
    class_distribution: dict[str, int] = field(default_factory=dict)
    invalid_label_count: int = 0
    unlabeled_count: int = 0
    minority_share: float | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        data = asdict(self)
        data["is_valid"] = self.is_valid
        return data


def normalize_labels(series: pd.Series) -> pd.Series:
    """Map label values to 1/0. Unknown or missing values become NaN (never genuine)."""
    def _map(value):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return np.nan
        text = str(value).strip().lower()
        if text in POSITIVE_LABELS:
            return 1.0
        if text in NEGATIVE_LABELS:
            return 0.0
        return np.nan

    return series.map(_map).astype("float64")


def validate_dataset(df: pd.DataFrame, label_column: str | None = LABEL_COLUMN,
                     require_labels: bool = True) -> ValidationReport:
    present = [c for c in SCHEMA_FIELDS if c in df.columns]
    missing = [c for c in SCHEMA_FIELDS if c not in df.columns]
    text_cols = [c for c in TEXT_FIELDS if c in df.columns]
    dup_texts = int(df.duplicated(subset=text_cols).sum()) if text_cols else 0
    report = ValidationReport(
        n_rows=len(df), n_columns=df.shape[1], present_schema_fields=present,
        missing_schema_fields=missing,
        missing_values={c: int(df[c].isna().sum()) for c in df.columns},
        duplicate_rows=int(df.astype(str).duplicated().sum()), duplicate_texts=dup_texts,
        label_column=label_column if label_column in df.columns else None,
    )
    if not any(c in df.columns for c in MINIMUM_TEXT_FIELDS):
        report.errors.append("No usable text column found (need 'description', 'title' or 'text').")
    if missing:
        report.warnings.append(
            f"{len(missing)} schema field(s) missing: {', '.join(missing)}. They will be treated as "
            "absent, which can shift structured-feature distributions.")
    if report.duplicate_texts:
        report.warnings.append(f"{report.duplicate_texts} rows duplicate the text of another row; "
                               "group-aware splitting is recommended.")

    if label_column is None or label_column not in df.columns:
        if require_labels:
            report.errors.append(f"Label column '{label_column}' not found.")
        return report

    raw = df[label_column]
    labels = normalize_labels(raw)
    report.unlabeled_count = int(raw.isna().sum())
    report.invalid_label_count = int(labels.isna().sum() - report.unlabeled_count)
    counts = labels.dropna().astype(int).value_counts().to_dict()
    report.class_distribution = {"genuine (0)": int(counts.get(0, 0)),
                                 "fraudulent (1)": int(counts.get(1, 0))}
    if report.invalid_label_count:
        report.warnings.append(f"{report.invalid_label_count} rows have unrecognised labels and will be "
                               "excluded (they are NOT treated as genuine).")
    if report.unlabeled_count:
        report.warnings.append(f"{report.unlabeled_count} rows are unlabeled and will be excluded from "
                               "supervised training and evaluation.")
    total = sum(counts.values())
    if total == 0:
        report.errors.append("No valid labels found.")
    elif len(counts) < 2:
        report.errors.append("Only one class present; binary training/evaluation needs both classes.")
    else:
        report.minority_share = min(counts.values()) / total
        if report.minority_share < IMBALANCE_WARNING_RATIO:
            report.warnings.append(
                f"Class imbalance: minority class is {report.minority_share:.1%} of labeled rows. "
                "Accuracy is misleading; use precision/recall/average precision.")
    return report
