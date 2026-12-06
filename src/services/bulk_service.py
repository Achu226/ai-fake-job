"""Bulk check: run every row of an uploaded CSV through the same pipeline as a single check.

Nothing is saved: bulk rows would otherwise flood the database, review queue and case matching.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from src.services.detection_service import analyze

# shortcut: one analyze() call per row (~0.1-0.3 s each); batch the model scoring if larger files are needed.
MAX_ROWS = 2000
RESULT_COLUMNS = ["check_verdict", "check_risk_score", "check_risk_level", "check_warning_signs"]


def bulk_check(df: pd.DataFrame, mapping: dict[str, str], mode: str, manager,
               progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
    """Return the first ``MAX_ROWS`` rows of ``df`` with the check result appended as ``check_*`` columns.

    ``mapping`` is {schema_field: csv_column}, e.g. {"title": "job_title", "description": "text"}.
    """
    rows = df.head(MAX_ROWS)
    out = []
    for i, (_, row) in enumerate(rows.iterrows(), 1):
        fields = {f: str(row[c]) for f, c in mapping.items() if pd.notna(row[c]) and str(row[c]).strip()}
        if len(" ".join(fields.values()).split()) < 3:
            out.append(("Skipped (no text)", None, "", ""))
        else:
            try:
                d = analyze(fields, "job_form", mode, manager, persist=False)["decision"]
                signs = "; ".join(dict.fromkeys(x["category"] for x in d["indicators"] if not x.get("weak")))
                out.append((d["prediction"], round(d["risk_score"], 1), d["risk_category"], signs))
            except Exception as exc:  # one bad row must not lose the whole run
                out.append((f"Error: {type(exc).__name__}", None, "", ""))
        if progress:
            progress(i, len(rows))
    return rows.assign(**dict(zip(RESULT_COLUMNS, zip(*out)))) if out else rows.assign(**{c: [] for c in RESULT_COLUMNS})
