"""Cost-sensitive threshold analysis (false-negative prevention).

Thresholds are selected on the VALIDATION split and then evaluated once on the TEST split.
Expected cost = C_fn * FN + C_fp * FP, with user-configurable costs (assumptions, not facts).
Pushing recall towards 100% is always reported together with the false-positive rate it costs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.evaluation.metrics import compute_metrics

OBJECTIVES = {
    "min_cost": "Minimise expected cost on validation",
    "max_f1": "Maximise F1 on validation",
    "recall_target": "Highest threshold reaching the target recall on validation",
    "precision_floor": "Highest recall while keeping precision >= floor on validation",
}


def threshold_sweep(y_true, scores, c_fn: float = 10.0, c_fp: float = 1.0, n: int = 201) -> pd.DataFrame:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    rows = []
    for t in np.linspace(0, 1, n):
        pred = s >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        tn = int((~pred & (y == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        cost = c_fn * fn + c_fp * fp
        rows.append({"threshold": round(float(t), 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": precision, "recall": recall, "f1": f1,
                     "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
                     "flagged_share": float(pred.mean()), "expected_cost": cost,
                     "cost_per_1000": 1000 * cost / max(1, len(y))})
    return pd.DataFrame(rows)


def recall_at_precision(y_true, scores, levels=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95)) -> list[dict]:
    p, r, t = precision_recall_curve(np.asarray(y_true).astype(int), scores)
    out = []
    for level in levels:
        mask = p[:-1] >= level
        if mask.any():
            i = int(np.argmax(np.where(mask, r[:-1], -1)))
            out.append({"precision_level": level, "max_recall": float(r[i]), "threshold": float(t[i])})
        else:
            out.append({"precision_level": level, "max_recall": 0.0, "threshold": None})
    return out


def recommend_threshold(sweep: pd.DataFrame, objective: str = "min_cost", recall_target: float = 0.9,
                        precision_floor: float = 0.5) -> dict:
    if objective not in OBJECTIVES:
        raise ValueError("Unknown objective")
    s = sweep[(sweep["threshold"] > 0) & (sweep["threshold"] < 1)]
    if objective == "min_cost":
        row = s.loc[s["expected_cost"].idxmin()]
    elif objective == "max_f1":
        row = s.loc[s["f1"].idxmax()]
    elif objective == "recall_target":
        ok = s[s["recall"] >= recall_target]
        row = ok.loc[ok["threshold"].idxmax()] if not ok.empty else s.loc[s["recall"].idxmax()]
    else:
        ok = s[(s["precision"] >= precision_floor) & (s["tp"] > 0)]
        row = ok.sort_values(["recall", "threshold"], ascending=[False, False]).iloc[0] if not ok.empty \
            else s.loc[s["precision"].idxmax()]
    return {"objective": objective, "description": OBJECTIVES[objective], **row.to_dict()}


def analyze(val_y, val_scores, test_y, test_scores, c_fn: float, c_fp: float, objective: str = "min_cost",
            recall_target: float = 0.9, precision_floor: float = 0.5) -> dict:
    sweep = threshold_sweep(val_y, val_scores, c_fn, c_fp)
    rec = recommend_threshold(sweep, objective, recall_target, precision_floor)
    test_metrics = compute_metrics(test_y, test_scores, rec["threshold"])
    test_cost = c_fn * test_metrics["fn"] + c_fp * test_metrics["fp"]
    comparisons = []
    for name in OBJECTIVES:
        r = recommend_threshold(sweep, name, recall_target, precision_floor)
        m = compute_metrics(test_y, test_scores, r["threshold"])
        comparisons.append({"objective": name, "threshold": r["threshold"], "val_recall": r["recall"],
                            "val_precision": r["precision"], "test_recall": m["recall"],
                            "test_precision": m["precision"], "test_fn": m["fn"], "test_fp": m["fp"],
                            "test_false_positive_rate": m["false_positive_rate"],
                            "test_expected_cost": c_fn * m["fn"] + c_fp * m["fp"]})
    return {"costs": {"false_negative": c_fn, "false_positive": c_fp}, "recommended": rec,
            "test_at_recommended": {**test_metrics, "expected_cost": test_cost},
            "recall_at_precision_val": recall_at_precision(val_y, val_scores),
            "objective_comparison": comparisons, "sweep": sweep}
