"""Bulk CSV check: verdict columns appended, empty rows skipped, row cap, one failing row does not stop the run."""
import pandas as pd

from src.models.predict import ModelManager
from src.services import bulk_service

SCAM = ("Urgent hiring! Earn $500 per day from home. Pay a registration fee on WhatsApp now. "
        "No interview needed, send bank account details for salary processing today.")
REAL = ("We are hiring a senior accountant to manage month-end close, reconciliations and audits. "
        "Interview with the finance team. Benefits include health insurance and paid leave.")


def _df():
    return pd.DataFrame({"job_title": ["Data entry", "Accountant", ""], "text": [SCAM, REAL, ""], "ref": [1, 2, 3]})


def test_bulk_appends_results_and_skips_empty(trained):
    seen = []
    out = bulk_service.bulk_check(_df(), {"title": "job_title", "description": "text"}, "ml", ModelManager(),
                                  progress=lambda i, n: seen.append((i, n)))
    assert list(out["ref"]) == [1, 2, 3]  # original columns kept, row order unchanged
    assert set(bulk_service.RESULT_COLUMNS) <= set(out.columns)
    assert out["check_verdict"].iloc[0] in ("Fake", "Needs Review", "Genuine")
    assert out["check_risk_score"].iloc[0] > out["check_risk_score"].iloc[1]
    assert out["check_verdict"].iloc[2] == "Skipped (no text)"
    assert seen[-1] == (3, 3)


def test_bulk_caps_rows_and_survives_row_errors(trained, monkeypatch):
    monkeypatch.setattr(bulk_service, "MAX_ROWS", 2)
    real_analyze = bulk_service.analyze

    def flaky(fields, *a, **k):
        if "Accountant" in fields.get("title", ""):
            raise RuntimeError("boom")
        return real_analyze(fields, *a, **k)

    monkeypatch.setattr(bulk_service, "analyze", flaky)
    out = bulk_service.bulk_check(_df(), {"title": "job_title", "description": "text"}, "ml", ModelManager())
    assert len(out) == 2
    assert out["check_verdict"].iloc[1] == "Error: RuntimeError"
