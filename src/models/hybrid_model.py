"""Hybrid ML-DL score combination and validation-tuned scoring profiles.

Combination strategy (documented):
    hybrid_raw = sum_i (w_i * s_i) / sum_i w_i     over the *available, valid* model scores s_i
Weights are either configured or tuned on the validation split (grid search maximising
validation average precision). The combined score is then calibrated on the validation
split (Platt or isotonic, see calibration.py) and a decision threshold is chosen on
validation (max F1). The test split is scored once with everything frozen.

A *scoring profile* bundles: component model versions, weights, calibrator, threshold and
validation/test metrics. Profiles: ml_text, ml_full, dl, lstm, hybrid_text, hybrid_full.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config
from src.evaluation.metrics import best_f1_threshold, compute_metrics, curve_points
from src.models import registry
from src.models.calibration import ScoreCalibrator, select_and_fit
from src.utils.logging_config import get_logger
from src.utils.metrics_helpers import read_json, timestamp_slug, utc_iso, write_json
from src.utils.paths import relative_to_base

log = get_logger("hybrid")

def profiles_path() -> Path:
    return config.HYBRID_ARTIFACTS_DIR / "profiles.json"


def calibrator_dir() -> Path:
    return config.HYBRID_ARTIFACTS_DIR / "calibrators"


def combine_scores(scores: dict[str, float | np.ndarray | None], weights: dict[str, float]) -> tuple:
    """Weighted mean over valid scores. Returns (combined, normalised weights used)."""
    valid = {k: v for k, v in scores.items()
             if v is not None and weights.get(k, 0) > 0 and np.all(np.isfinite(np.asarray(v, dtype=float)))}
    if not valid:
        raise ValueError("No valid model scores to combine")
    total = sum(weights[k] for k in valid)
    used = {k: weights[k] / total for k in valid}
    combined = sum(used[k] * np.asarray(valid[k], dtype=float) for k in valid)
    return combined, used


def tune_weights(val_scores: dict[str, np.ndarray], y: np.ndarray, step: float = 0.05) -> tuple[dict, float]:
    """Grid-search the ML weight (DL weight = 1 - w) for two components on validation AP."""
    from sklearn.metrics import average_precision_score

    keys = list(val_scores)
    if len(keys) != 2:
        raise ValueError("Weight tuning implemented for exactly two components")
    best_w, best_ap = 0.5, -1.0
    for w in np.round(np.arange(0, 1 + 1e-9, step), 4):
        combined = w * val_scores[keys[0]] + (1 - w) * val_scores[keys[1]]
        ap = average_precision_score(y, combined)
        if ap > best_ap + 1e-9 or (abs(ap - best_ap) <= 1e-9 and abs(w - 0.5) < abs(best_w - 0.5)):
            best_w, best_ap = float(w), float(ap)
    return {keys[0]: best_w, keys[1]: round(1 - best_w, 4)}, best_ap


def _load_scores(meta: dict, split: str) -> pd.DataFrame | None:
    path = config.BASE_DIR / meta.get("dir", "") / f"{split}_scores.csv"
    return pd.read_csv(path) if path.exists() else None


def _aligned(metas: dict[str, dict], split: str) -> tuple[pd.DataFrame | None, str | None]:
    frames = []
    for key, meta in metas.items():
        df = _load_scores(meta, split)
        if df is None:
            return None, f"{key} model has no stored {split} scores"
        frames.append(df.rename(columns={"score": key}).set_index("row_id"))
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.join(f.drop(columns=["y_true"]), how="inner")
    if len(merged) != len(frames[0]):
        return None, f"{split} rows of the component models do not align"
    return merged.reset_index(), None


def _build_profile(profile_id: str, mode: str, metas: dict[str, dict], roles: dict[str, str],
                   settings: dict, seed: int) -> dict:
    ids = {m["dataset_id"] for m in metas.values()}
    if len(ids) != 1:
        return {"profile_id": profile_id, "available": False,
                "reason": "Component models were trained on different datasets; cannot combine."}
    val, err = _aligned(metas, "val")
    test, err2 = _aligned(metas, "test")
    if err or err2:
        return {"profile_id": profile_id, "available": False, "reason": err or err2}
    keys = list(metas)
    y_val, y_test = val["y_true"].to_numpy(), test["y_true"].to_numpy()
    weights_source = "single model"
    weights = {keys[0]: 1.0}
    if len(keys) == 2:
        hcfg = settings["hybrid"]
        if hcfg.get("use_tuned_weights", True):
            weights, _ = tune_weights({k: val[k].to_numpy() for k in keys}, y_val)
            weights_source = "tuned on validation average precision"
        else:
            weights = {k: float(hcfg.get(f"{k}_weight", 0.5)) for k in keys}
            weights_source = "configured in settings"
    raw_val, used = combine_scores({k: val[k].to_numpy() for k in keys}, weights)
    raw_test, _ = combine_scores({k: test[k].to_numpy() for k in keys}, weights)
    calibrator, cal_info = select_and_fit(raw_val, y_val, seed,
                                          settings["hybrid"].get("calibration_method", "platt"))
    cal_val, cal_test = calibrator.transform(raw_val), calibrator.transform(raw_test)
    threshold = best_f1_threshold(y_val, cal_val)
    calibrator_dir().mkdir(parents=True, exist_ok=True)
    cal_path = calibrator_dir() / f"{profile_id}.joblib"
    joblib.dump(calibrator, cal_path)
    test_cal = compute_metrics(y_test, cal_test, threshold)
    test_raw = compute_metrics(y_test, raw_test, best_f1_threshold(y_val, raw_val))
    return {
        "profile_id": profile_id, "available": True, "mode": mode, "dataset_id": ids.pop(),
        "components": {k: metas[k]["version"] for k in keys}, "roles": roles,
        "component_names": {k: metas[k].get("name") for k in keys},
        "weights": used, "weights_source": weights_source,
        "calibrated": True, "calibration": cal_info, "calibrator_path": relative_to_base(cal_path),
        "threshold": float(threshold), "threshold_rule": "max F1 on validation (calibrated scores)",
        "val_metrics": compute_metrics(y_val, cal_val, threshold), "test_metrics": test_cal,
        "test_metrics_uncalibrated": test_raw,
        "test_calibration": {"brier_before": test_raw["brier"], "brier_after": test_cal["brier"],
                             "ece_before": test_raw["ece"], "ece_after": test_cal["ece"]},
        "test_curves": curve_points(y_test, cal_test), "created_at": utc_iso(),
    }


def build_profiles(settings: dict | None = None) -> dict:
    settings = settings or config.load_settings()
    seed = settings["random_seed"]
    metas = {role: registry.production_meta(role) for role in ("ml_text", "ml_full", "dl", "lstm")}
    plan = []
    if metas["ml_text"]:
        plan.append(("ml_text", "ml", {"ml": metas["ml_text"]}, {"ml": "ml_text"}))
    if metas["ml_full"] and (not metas["ml_text"] or metas["ml_full"]["version"] != metas["ml_text"]["version"]):
        plan.append(("ml_full", "ml", {"ml": metas["ml_full"]}, {"ml": "ml_full"}))
    if metas["dl"]:
        plan.append(("dl", "dl", {"dl": metas["dl"]}, {"dl": "dl"}))
        if metas["ml_text"]:
            plan.append(("hybrid_text", "hybrid", {"ml": metas["ml_text"], "dl": metas["dl"]},
                         {"ml": "ml_text", "dl": "dl"}))
        if metas["ml_full"] and metas["ml_full"]["version"] != (metas["ml_text"] or {}).get("version"):
            plan.append(("hybrid_full", "hybrid", {"ml": metas["ml_full"], "dl": metas["dl"]},
                         {"ml": "ml_full", "dl": "dl"}))
    if metas["lstm"]:
        plan.append(("lstm", "lstm", {"lstm": metas["lstm"]}, {"lstm": "lstm"}))
    profiles = {}
    for pid, mode, comp, roles in plan:
        try:
            profiles[pid] = _build_profile(pid, mode, comp, roles, settings, seed)
        except Exception as exc:  # keep other profiles usable
            log.warning("Profile %s failed: %s", pid, exc)
            profiles[pid] = {"profile_id": pid, "available": False, "reason": str(exc)}
    payload = {"created_at": utc_iso(), "profiles": profiles}
    write_json(profiles_path(), payload)
    write_json(config.EVALUATION_REPORTS_DIR / f"scoring_profiles_{timestamp_slug()}.json", payload)
    return payload


def load_profiles() -> dict:
    data = read_json(profiles_path(), default={}) or {}
    return {k: v for k, v in data.get("profiles", {}).items() if v.get("available")}


def load_calibrator(profile: dict) -> ScoreCalibrator | None:
    path = config.BASE_DIR / profile.get("calibrator_path", "")
    if not profile.get("calibrator_path") or not Path(path).exists():
        return None
    return joblib.load(path)


def profile_scores(profile: dict, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recompute a profile's calibrated scores for the stored ``val`` or ``test`` split.

    Returns (row_ids, y_true, calibrated_scores) using the frozen weights and calibrator.
    """
    metas = {k: registry.get_model_meta(v) for k, v in profile["components"].items()}
    if any(m is None for m in metas.values()):
        raise ValueError("A component model of this profile is no longer registered")
    frame, err = _aligned(metas, split)
    if err:
        raise ValueError(err)
    combined, _ = combine_scores({k: frame[k].to_numpy() for k in metas}, profile["weights"])
    calibrator = load_calibrator(profile)
    scores = calibrator.transform(combined) if calibrator is not None else combined
    return frame["row_id"].to_numpy(), frame["y_true"].to_numpy().astype(int), np.clip(scores, 0, 1)
