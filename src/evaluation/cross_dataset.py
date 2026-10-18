"""Cross-dataset generalisation testing.

Two clearly distinguished protocols:

1. ``evaluate_external`` - INDEPENDENT dataset: a model trained on dataset A is applied,
   frozen, to an uploaded dataset B (after schema mapping). Nothing is fitted on B: the
   decision threshold and calibration come from A's validation split. Rows of B that
   exactly duplicate A's training rows are excluded and counted.
2. ``domain_shift_experiment`` - WITHIN-dataset domain shift: train on one sub-population of
   A (e.g. postings located in the US) and test on held-out rows of the same and of the
   other sub-population. This is *not* an independent dataset and is labelled as such.
Both are different from an ordinary random train/test split.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import config
from src.data.dataset_loader import BINARY_FIELDS, CATEGORICAL_FIELDS, TEXT_FIELDS, apply_schema_mapping
from src.data.preprocessing import prepare_dataset
from src.data.store import get_split, load_prepared
from src.data.validation import validate_dataset
from src.evaluation.metrics import compute_metrics, curve_points
from src.models.predict import ModelManager
from src.utils.metrics_helpers import timestamp_slug, utc_iso, write_json
from src.utils.paths import relative_to_base


def compatibility_report(df: pd.DataFrame, structured_model: bool) -> dict:
    present_text = [f for f in TEXT_FIELDS if f in df.columns and df[f].notna().any()]
    present_struct = [f for f in BINARY_FIELDS + CATEGORICAL_FIELDS if f in df.columns and df[f].notna().any()]
    issues = []
    if "description" not in present_text:
        issues.append("No 'description' field: text models see only the remaining fields.")
    missing_text = [f for f in TEXT_FIELDS if f not in present_text]
    if missing_text:
        issues.append(f"Text fields absent in external data: {', '.join(missing_text)}. Missing company profiles "
                      "are themselves a fraud cue in EMSCAD, so absence can inflate scores.")
    if structured_model and len(present_struct) < len(BINARY_FIELDS + CATEGORICAL_FIELDS):
        issues.append("The structured-feature model expects fields the external data lacks; a text-only model is "
                      "used instead to avoid misleading results.")
    return {"text_fields_present": present_text, "structured_fields_present": present_struct, "issues": issues,
            "structured_compatible": all(f in present_struct for f in BINARY_FIELDS)}


def evaluate_external(raw: pd.DataFrame, mapping: dict | None, label_column: str = "fraudulent",
                      manager: ModelManager | None = None, mode: str = "ml", source_dataset_id: str | None = None,
                      external_name: str = "external", batch_size: int = 512, progress=None) -> dict:
    progress = progress or (lambda m: None)
    manager = manager or ModelManager()
    mapped = apply_schema_mapping(raw, mapping)
    validation = validate_dataset(mapped, label_column)
    if not validation.is_valid:
        return {"ok": False, "errors": validation.errors, "validation": validation.to_dict()}
    compat = compatibility_report(mapped, structured_model=False)
    ext = prepare_dataset(mapped, label_column)
    overlap = 0
    source_id = source_dataset_id or config.DEFAULT_DATASET_ID
    try:
        src = load_prepared(source_id)
        train_hashes = set(get_split(src, "train")["content_hash"])
        dup = ext["content_hash"].isin(train_hashes)
        overlap = int(dup.sum())
        ext = ext[~dup].reset_index(drop=True)
    except Exception:
        compat["issues"].append("Source training data not available; overlap with training rows was not checked.")
    if ext.empty or ext["label"].nunique() < 2:
        return {"ok": False, "errors": ["After removing rows that duplicate training data, the external set has "
                                        "fewer than two classes."], "overlap_with_training": overlap}
    structured_known = compat["structured_compatible"] and mode != "dl"
    scores, info = [], None
    for i in range(0, len(ext), batch_size):
        progress(f"Scoring rows {i:,}-{min(i + batch_size, len(ext)):,} of {len(ext):,}")
        res = manager.score(ext.iloc[i:i + batch_size], mode, structured_known=structured_known)
        scores.append(res.scores)
        info = res
    s = np.concatenate(scores)
    ood = compute_metrics(ext["label"], s, info.threshold)
    in_dist = manager.profiles.get(info.profile_id, {}).get("test_metrics") if info.profile_id else None
    comparison = []
    if in_dist:
        for k in ("precision", "recall", "f1", "average_precision", "roc_auc", "false_positive_rate"):
            comparison.append({"metric": k, "in_distribution_test": in_dist.get(k), "external": ood.get(k),
                               "difference": None if in_dist.get(k) is None or ood.get(k) is None
                               else ood[k] - in_dist[k]})
    stamp = timestamp_slug()
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", external_name)[:40]
    csv_path = config.EXPERIMENT_REPORTS_DIR / f"cross_dataset_{safe}_{stamp}.csv"
    pd.DataFrame({"external_row": ext["row_id"], "y_true": ext["label"], "score": s,
                  "predicted": (s >= info.threshold).astype(int)}).to_csv(csv_path, index=False)
    report = {"ok": True, "protocol": "independent external dataset (no fitting on external data)",
              "created_at": utc_iso(), "external_name": external_name, "source_dataset": source_id,
              "mode": mode, "profile_id": info.profile_id, "model_version": info.model_version,
              "calibrated": info.calibrated, "threshold_from": "source validation split", "threshold": info.threshold,
              "rows_evaluated": int(len(ext)), "overlap_with_training_removed": overlap,
              "validation": validation.to_dict(), "compatibility": compat, "external_metrics": ood,
              "in_distribution_test_metrics": in_dist, "comparison": comparison,
              "external_curves": curve_points(ext["label"], s), "notes": info.notes,
              "scores_csv": relative_to_base(csv_path)}
    json_path = config.EXPERIMENT_REPORTS_DIR / f"cross_dataset_{safe}_{stamp}.json"
    write_json(json_path, report)
    report["report_path"] = relative_to_base(json_path)
    return report


def country_of(location: str) -> str:
    loc = str(location or "").strip()
    return loc.split(",")[0].strip().upper() if loc else "UNKNOWN"


def domain_shift_experiment(dataset_id: str = config.DEFAULT_DATASET_ID, column: str = "country",
                            source_values: list[str] | None = None, seed: int = 42, progress=None) -> dict:
    """Train a TF-IDF + LR baseline on one sub-population; test in- and out-of-domain."""
    from src.models.train_ml import build_pipeline, score_pipeline
    from src.evaluation.metrics import best_f1_threshold

    progress = progress or (lambda m: None)
    df = load_prepared(dataset_id)
    if column == "country":
        df["domain_value"] = df["location"].map(country_of)
    elif column in df.columns:
        df["domain_value"] = df[column].fillna("").astype(str).str.strip().replace("", "UNKNOWN")
    else:
        raise ValueError(f"Column '{column}' not in dataset")
    source_values = source_values or [df["domain_value"].value_counts().index[0]]
    in_src = df["domain_value"].isin(source_values)
    train = df[(df["split"] == "train") & in_src]
    val = df[(df["split"] == "val") & in_src]
    test_in = df[(df["split"] == "test") & in_src]
    test_out = df[(df["split"] == "test") & ~in_src]
    for name, part in (("train", train), ("val", val), ("in-domain test", test_in), ("out-of-domain test", test_out)):
        if part["label"].nunique() < 2:
            return {"ok": False, "errors": [f"The {name} subset has fewer than two classes; choose other values."]}
    progress(f"Training baseline on {len(train):,} source-domain rows")
    pipe = build_pipeline("logreg", seed)
    pipe.fit(train, train["label"])
    thr = best_f1_threshold(val["label"], score_pipeline(pipe, val))
    m_in = compute_metrics(test_in["label"], score_pipeline(pipe, test_in), thr)
    m_out = compute_metrics(test_out["label"], score_pipeline(pipe, test_out), thr)
    report = {"ok": True, "protocol": "within-dataset domain shift (NOT an independent dataset)",
              "created_at": utc_iso(), "dataset_id": dataset_id, "column": column, "source_values": source_values,
              "model": "TF-IDF + Logistic Regression (trained for this experiment only)", "threshold": thr,
              "sizes": {"train": len(train), "val": len(val), "test_in": len(test_in), "test_out": len(test_out)},
              "fraud_rates": {"train": float(train["label"].mean()), "test_in": float(test_in["label"].mean()),
                              "test_out": float(test_out["label"].mean())},
              "in_domain_test": m_in, "out_of_domain_test": m_out,
              "note": "Uses the stored group-aware split, so no duplicate group spans train and test."}
    path = config.EXPERIMENT_REPORTS_DIR / f"domain_shift_{column}_{timestamp_slug()}.json"
    write_json(path, report)
    report["report_path"] = relative_to_base(path)
    return report
