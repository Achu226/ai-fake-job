"""Report and export generation (CSV / JSON). Exports contain masked or redacted text only."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

import config
from src.database import repository as repo
from src.models.hybrid_model import load_profiles
from src.research.evidence_timeline import get_timeline
from src.security.audit import audit
from src.security.privacy import mask_identifiers
from src.utils.metrics_helpers import read_json, timestamp_slug, to_serializable, utc_iso, write_json
from src.utils.paths import relative_to_base, safe_join, sanitize_filename


def save_export(name: str, payload, kind: str = "json", actor: str = "user") -> Path:
    config.EXPORT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = safe_join(config.EXPORT_REPORTS_DIR, f"{sanitize_filename(name)}_{timestamp_slug()}.{kind}")
    if kind == "json":
        write_json(path, payload)
    else:
        pd.DataFrame(payload).to_csv(path, index=False)
    audit("export", actor, relative_to_base(path), {"kind": kind})
    return path


def to_csv_bytes(rows) -> bytes:
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def to_json_bytes(payload) -> bytes:
    return json.dumps(to_serializable(payload), indent=2).encode("utf-8")


def predictions_table(limit: int = 5000) -> pd.DataFrame:
    rows = repo.list_predictions(limit)
    cols = ["created_at", "listing_id", "submission_id", "title", "source_type", "prediction", "risk_score",
            "risk_category", "model_score", "calibrated", "uncertainty", "mode", "profile_id", "model_version"]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["title"] = df["title"].fillna("").map(mask_identifiers)
    return df[[c for c in cols if c in df.columns]]


def case_report(submission_id: str) -> dict:
    sub = repo.get_submission(submission_id)
    if not sub:
        raise KeyError("Submission not found")
    return {
        "generated_at": utc_iso(),
        "disclaimer": "Automated findings and user allegations are not proof. Only events classed as "
                      "'verified_evidence' were independently verified, and even those reflect the verifier's method.",
        "submission": {k: sub[k] for k in ("id", "listing_id", "source_type", "title", "company_name_masked",
                                           "content_hash", "created_at", "retention_until")}
                      | {"text_masked": mask_identifiers(sub["redacted_text"])},
        "predictions": repo.predictions_for_submission(submission_id),
        "review_decisions": repo.decisions_for(submission_id),
        "timeline": get_timeline(sub["listing_id"]),
        "fraud_reports": repo.reports_for_listing(sub["listing_id"]),
        "related_cases": repo.related_matches(submission_id),
    }


def model_comparison() -> dict:
    reports = sorted(config.EVALUATION_REPORTS_DIR.glob("ml_comparison_*.json"))
    ml = read_json(reports[-1]) if reports else None
    profiles = load_profiles()
    prof_rows = []
    for pid, p in profiles.items():
        m = p["test_metrics"]
        prof_rows.append({"profile": pid, "mode": p["mode"], "components": ", ".join(
            f"{k}={v}" for k, v in p["components"].items()), "weights": json.dumps(p["weights"]),
            "calibration": p["calibration"]["selected"], "threshold": p["threshold"],
            "test_precision": m["precision"], "test_recall": m["recall"], "test_f1": m["f1"],
            "test_average_precision": m["average_precision"], "test_roc_auc": m["roc_auc"],
            "test_brier_after": p["test_calibration"]["brier_after"],
            "test_brier_before": p["test_calibration"]["brier_before"]})
    return {"ml_comparison": ml, "profiles": prof_rows}


def list_report_files() -> list[dict]:
    files = []
    for folder in (config.EVALUATION_REPORTS_DIR, config.EXPERIMENT_REPORTS_DIR, config.EXPORT_REPORTS_DIR,
                   config.REVIEWED_LABELS_DIR):
        if folder.exists():
            for f in folder.glob("*"):
                if f.is_file() and f.suffix in (".json", ".csv"):
                    files.append({"folder": folder.name, "name": f.name, "path": f, "size_kb": round(f.stat().st_size / 1024, 1),
                                  "modified": f.stat().st_mtime})
    return sorted(files, key=lambda r: r["modified"], reverse=True)


def zip_bytes(paths: list[Path]) -> bytes:
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in paths:
            zf.write(p, arcname=p.name)
    return buf.getvalue()
