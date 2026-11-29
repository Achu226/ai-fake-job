"""Classification metrics, curves and matplotlib plots computed from real scores."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)


def _both_classes(y) -> bool:
    return len(np.unique(y)) == 2


def expected_calibration_error(y_true, scores, n_bins: int = 10) -> float:
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (scores >= lo) & (scores < hi if hi < 1 else scores <= hi)
        if mask.any():
            ece += mask.mean() * abs(scores[mask].mean() - y_true[mask].mean())
    return float(ece)


def compute_metrics(y_true, scores, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    scores = np.clip(np.asarray(scores, dtype=float), 0, 1)
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y_true)), "positives": int(y_true.sum()), "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float((tp + tn) / max(1, len(y_true))),
        "false_positive_rate": float(fp / max(1, fp + tn)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "brier": float(brier_score_loss(y_true, scores)) if _both_classes(y_true) else None,
        "ece": expected_calibration_error(y_true, scores),
    }
    if _both_classes(y_true):
        out["average_precision"] = float(average_precision_score(y_true, scores))
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
    else:
        out["average_precision"] = None
        out["roc_auc"] = None
        out["note"] = "Only one class present: AP and ROC-AUC are undefined."
    return out


def _downsample(*arrays, max_points: int = 300):
    n = len(arrays[0])
    if n <= max_points:
        return [np.asarray(a).tolist() for a in arrays]
    idx = np.unique(np.linspace(0, n - 1, max_points).astype(int))
    return [np.asarray(a)[idx].tolist() for a in arrays]


def curve_points(y_true, scores) -> dict:
    y_true = np.asarray(y_true).astype(int)
    if not _both_classes(y_true):
        return {}
    p, r, _ = precision_recall_curve(y_true, scores)
    fpr, tpr, _ = roc_curve(y_true, scores)
    prob_true, prob_pred = reliability_points(y_true, scores)
    pr_p, pr_r = _downsample(p, r)
    roc_f, roc_t = _downsample(fpr, tpr)
    return {"pr": {"precision": pr_p, "recall": pr_r}, "roc": {"fpr": roc_f, "tpr": roc_t},
            "reliability": {"prob_true": prob_true, "prob_pred": prob_pred}}


def reliability_points(y_true, scores, n_bins: int = 10):
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    bins = np.linspace(0, 1, n_bins + 1)
    prob_true, prob_pred = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (scores >= lo) & (scores < hi if hi < 1 else scores <= hi)
        if mask.sum() >= 5:
            prob_true.append(float(y_true[mask].mean()))
            prob_pred.append(float(scores[mask].mean()))
    return prob_true, prob_pred


def best_f1_threshold(y_true, scores) -> float:
    p, r, t = precision_recall_curve(np.asarray(y_true).astype(int), scores)
    f1 = np.where(p[:-1] + r[:-1] > 0, 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12), 0)
    return float(t[int(np.argmax(f1))]) if len(t) else 0.5


# ---------------------------------------------------------------- plotting (matplotlib)
# Transparent background and mid-grey ink: the same PNG reads on the light and the dark theme.
_COLORS = ["#3E8A80", "#C27A2C", "#5B6B8C", "#B8433A", "#8A7F2E", "#7F6A9E", "#8A8F94"]
_INK = "#8A8F94"
_STYLE = {
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": _INK, "axes.labelcolor": _INK, "text.color": _INK,
    "axes.edgecolor": "#8A8F9466", "xtick.color": _INK, "ytick.color": _INK,
    "grid.color": "#8A8F9433", "grid.linestyle": "-", "axes.facecolor": "none", "figure.facecolor": "none",
    "savefig.facecolor": "none", "savefig.transparent": True, "legend.frameon": False, "axes.prop_cycle": None,
}


def _fig(figsize=(5.2, 3.8)):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cycler import cycler

    matplotlib.rcParams.update({**_STYLE, "axes.prop_cycle": cycler(color=_COLORS)})
    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.8, lw=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def plot_confusion(cm, title: str = "Confusion matrix"):
    fig, ax = _fig((4.2, 3.6))
    ax.grid(False)
    cm = np.asarray(cm)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("brand", ["#D9E8E5", "#6FA79E", "#1F5A53"])
    ax.imshow(cm, cmap=cmap)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "#111827", fontsize=12, fontweight="bold")
    ax.set_xticks([0, 1], ["Pred genuine", "Pred fraud"])
    ax.set_yticks([0, 1], ["True genuine", "True fraud"])
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    return fig


def plot_curves(curves: dict[str, dict], kind: str = "pr", title: str | None = None):
    """``curves`` maps label -> curve_points() output."""
    fig, ax = _fig()
    for i, (label, pts) in enumerate(curves.items()):
        if not pts:
            continue
        color = _COLORS[i % len(_COLORS)]
        if kind == "pr":
            ax.plot(pts["pr"]["recall"], pts["pr"]["precision"], label=label, color=color, lw=2)
        elif kind == "roc":
            ax.plot(pts["roc"]["fpr"], pts["roc"]["tpr"], label=label, color=color, lw=2)
        else:
            ax.plot(pts["reliability"]["prob_pred"], pts["reliability"]["prob_true"], marker="o",
                    label=label, color=color, lw=2)
    if kind == "pr":
        ax.set_xlabel("Recall (fraud)"), ax.set_ylabel("Precision (fraud)")
    elif kind == "roc":
        ax.plot([0, 1], [0, 1], ls="--", color=_INK, lw=1)
        ax.set_xlabel("False positive rate"), ax.set_ylabel("True positive rate")
    else:
        ax.plot([0, 1], [0, 1], ls="--", color=_INK, lw=1, label="Perfect calibration")
        ax.set_xlabel("Mean predicted score"), ax.set_ylabel("Observed fraud rate")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1.02)
    ax.set_title(title or {"pr": "Precision-recall", "roc": "ROC", "rel": "Reliability"}.get(kind, kind),
                 fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig
