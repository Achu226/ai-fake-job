"""Training of the traditional ML models on fixed train/val/test splits.

Models and feature representations (chosen per algorithm, not forced into one):
  * logreg        - TF-IDF word 1-2 grams -> Logistic Regression (baseline)
  * linear_svm    - TF-IDF word 1-2 grams -> Linear SVM (sigmoid-calibrated inside the train fold
                    so it can emit scores)
  * random_forest - compact TF-IDF + engineered structured features + one-hot categoricals
  * xgboost       - same representation as random_forest (only if xgboost is installed)

Selection uses validation average precision; the test split is scored once and
reported, never used for selection or threshold tuning.
"""
from __future__ import annotations

import time
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import config
from src.data.store import dataset_meta, get_split, load_prepared
from src.evaluation.metrics import best_f1_threshold, compute_metrics, curve_points
from src.features.text_features import text_and_structured_features, text_only_features, top_terms
from src.models import registry
from src.utils.logging_config import get_logger
from src.utils.metrics_helpers import timestamp_slug, utc_iso, write_json
from src.utils.paths import relative_to_base

log = get_logger("train_ml")

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    XGBOOST_AVAILABLE = False

TEXT_MODELS = {"logreg", "linear_svm"}
STRUCTURED_REQUIRED_INPUTS = ["has_company_logo", "has_questions", "telecommuting"]


def available_models() -> list[str]:
    names = ["logreg", "linear_svm", "random_forest"]
    if XGBOOST_AVAILABLE:
        names.append("xgboost")
    return names


def build_pipeline(name: str, seed: int = 42, pos_weight: float = 1.0) -> Pipeline:
    if name == "logreg":
        clf = LogisticRegression(C=8.0, class_weight="balanced", max_iter=3000, solver="liblinear",
                                 random_state=seed)
        return Pipeline([("features", text_only_features()), ("clf", clf)])
    if name == "linear_svm":
        svm = LinearSVC(C=0.5, class_weight="balanced", random_state=seed, max_iter=5000)
        clf = CalibratedClassifierCV(svm, method="sigmoid", cv=3)
        return Pipeline([("features", text_only_features()), ("clf", clf)])
    if name == "random_forest":
        clf = RandomForestClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=1,
                                     class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
        return Pipeline([("features", text_and_structured_features()), ("clf", clf)])
    if name == "xgboost":
        if not XGBOOST_AVAILABLE:
            raise ImportError("xgboost is not installed")
        clf = XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.08, subsample=0.9,
                            colsample_bytree=0.5, min_child_weight=1, scale_pos_weight=pos_weight,
                            eval_metric="aucpr", tree_method="hist", n_jobs=-1, random_state=seed)
        return Pipeline([("features", text_and_structured_features()), ("clf", clf)])
    raise ValueError(f"Unknown model '{name}'")


def score_pipeline(pipeline: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    return pipeline.predict_proba(frame)[:, 1]


def _evaluate(name, pipe, val, test) -> dict:
    val_scores, test_scores = score_pipeline(pipe, val), score_pipeline(pipe, test)
    thr = best_f1_threshold(val["label"], val_scores)
    return {
        "val_scores": val_scores, "test_scores": test_scores, "threshold": thr,
        "val": compute_metrics(val["label"], val_scores, thr),
        "test": compute_metrics(test["label"], test_scores, thr),
        "test_at_0_5": compute_metrics(test["label"], test_scores, 0.5),
        "test_curves": curve_points(test["label"], test_scores),
        "val_curves": curve_points(val["label"], val_scores),
    }


def train_single(name: str, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                 dataset_id: str, seed: int = 42, save: bool = True) -> dict:
    t0 = time.time()
    pos = max(1, int(train["label"].sum()))
    pipe = build_pipeline(name, seed, pos_weight=(len(train) - pos) / pos)
    pipe.fit(train, train["label"].to_numpy())
    result = _evaluate(name, pipe, val, test)
    version = f"{name}-{timestamp_slug()}"
    feature_set = "text" if name in TEXT_MODELS else "text+structured"
    meta = {
        "version": version, "name": name, "kind": "ml", "feature_set": feature_set,
        "required_inputs": [] if feature_set == "text" else STRUCTURED_REQUIRED_INPUTS,
        "dataset_id": dataset_id, "seed": seed, "trained_at": utc_iso(),
        "train_seconds": round(time.time() - t0, 1), "train_rows": int(len(train)),
        "threshold": result["threshold"], "val_metrics": result["val"], "test_metrics": result["test"],
        "test_metrics_at_0_5": result["test_at_0_5"], "score_type": "uncalibrated model score",
    }
    if save:
        out_dir = config.ML_ARTIFACTS_DIR / version
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, out_dir / "model.joblib", compress=3)
        pd.DataFrame({"row_id": val["row_id"], "y_true": val["label"], "score": result["val_scores"]}) \
            .to_csv(out_dir / "val_scores.csv", index=False)
        pd.DataFrame({"row_id": test["row_id"], "y_true": test["label"], "score": result["test_scores"]}) \
            .to_csv(out_dir / "test_scores.csv", index=False)
        write_json(out_dir / "metrics.json", {**meta, "test_curves": result["test_curves"],
                                              "val_curves": result["val_curves"],
                                              "top_terms": top_terms(pipe, 30) if name in TEXT_MODELS else {}})
        meta["path"] = relative_to_base(out_dir / "model.joblib")
        meta["dir"] = relative_to_base(out_dir)
        registry.register_model(meta)
    log.info("Trained %s: val AP=%.3f test AP=%.3f", name, result["val"]["average_precision"] or 0,
             result["test"]["average_precision"] or 0)
    return {"meta": meta, "pipeline": pipe, **result}


def train_ml_models(dataset_id: str = config.DEFAULT_DATASET_ID, models: list[str] | None = None,
                    seed: int | None = None, set_production: bool = True,
                    progress: Callable[[str], None] | None = None) -> dict:
    progress = progress or (lambda msg: None)
    seed = config.load_settings()["random_seed"] if seed is None else seed
    df = load_prepared(dataset_id)
    train, val, test = get_split(df, "train"), get_split(df, "val"), get_split(df, "test")
    models = models or available_models()
    results = {}
    for name in models:
        progress(f"Training {name} on {len(train):,} rows")
        try:
            results[name] = train_single(name, train, val, test, dataset_id, seed)
        except ImportError as exc:
            progress(f"Skipped {name}: {exc}")
    if not results:
        raise RuntimeError("No model could be trained")

    comparison = [{"model": n, "version": r["meta"]["version"], "feature_set": r["meta"]["feature_set"],
                   "val_average_precision": r["val"]["average_precision"], "val_f1": r["val"]["f1"],
                   "test_average_precision": r["test"]["average_precision"], "test_f1": r["test"]["f1"],
                   "test_precision": r["test"]["precision"], "test_recall": r["test"]["recall"],
                   "test_roc_auc": r["test"]["roc_auc"], "threshold": r["threshold"],
                   "train_seconds": r["meta"]["train_seconds"]} for n, r in results.items()]
    by_val = sorted(comparison, key=lambda c: c["val_average_precision"] or 0, reverse=True)
    best_full = by_val[0]
    text_candidates = [c for c in by_val if c["feature_set"] == "text"]
    best_text = text_candidates[0] if text_candidates else None
    if set_production:
        if best_text:
            registry.set_production("ml_text", best_text["version"])
        registry.set_production("ml_full", best_full["version"])
    summary = {
        "dataset_id": dataset_id, "dataset": dataset_meta(dataset_id), "seed": seed, "created_at": utc_iso(),
        "selection_metric": "validation average precision", "comparison": comparison,
        "selected": {"ml_text": best_text["version"] if best_text else None, "ml_full": best_full["version"]},
    }
    report_path = config.EVALUATION_REPORTS_DIR / f"ml_comparison_{timestamp_slug()}.json"
    write_json(report_path, summary)
    summary["report_path"] = relative_to_base(report_path)
    return summary
