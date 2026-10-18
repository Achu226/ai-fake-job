"""Fraud detection under limited labeled data.

Protocols (all evaluated on the fixed, untouched TEST split; thresholds from VALIDATION):
  * ``subset``       - stratified random subsets of the training split of size N
                       (at least 2 fraud examples enforced), TF-IDF + Logistic Regression.
  * ``few_shot``     - k fraudulent + k genuine training examples (balanced k-shot per class).
  * ``self_training``- optional semi-supervised experiment: the N labeled rows plus the rest of
                       the training split with labels HIDDEN (-1) - unlabeled rows are never
                       assumed genuine. sklearn SelfTrainingClassifier pseudo-labels only
                       predictions above a confidence threshold.
  * ``full``         - fully supervised baseline on the whole training split.
Repeated over several seeds; mean and standard deviation are reported. No claim is made that
few-shot learning is effective unless the measured results show it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.semi_supervised import SelfTrainingClassifier

import config
from src.data.store import get_split, load_prepared
from src.evaluation.metrics import best_f1_threshold, compute_metrics
from src.features.text_features import text_only_features
from src.utils.metrics_helpers import timestamp_slug, utc_iso, write_json
from src.utils.paths import relative_to_base


def _lr_pipeline(seed: int, max_features: int = 30000) -> Pipeline:
    return Pipeline([("features", text_only_features(max_features)),
                     ("clf", LogisticRegression(C=8.0, class_weight="balanced", max_iter=3000, solver="liblinear",
                                                random_state=seed))])


def stratified_subset(train: pd.DataFrame, n: int, seed: int, min_pos: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pos = train[train["label"] == 1]
    neg = train[train["label"] == 0]
    n_pos = max(min_pos, int(round(n * len(pos) / len(train))))
    n_pos = min(n_pos, len(pos), n - 1)
    take_pos = pos.iloc[rng.choice(len(pos), n_pos, replace=False)]
    take_neg = neg.iloc[rng.choice(len(neg), n - n_pos, replace=False)]
    return pd.concat([take_pos, take_neg]).reset_index(drop=True)


def few_shot_subset(train: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pos = train[train["label"] == 1]
    neg = train[train["label"] == 0]
    return pd.concat([pos.iloc[rng.choice(len(pos), min(k, len(pos)), replace=False)],
                      neg.iloc[rng.choice(len(neg), k, replace=False)]]).reset_index(drop=True)


def _fit_eval(labeled, val, test, seed, unlabeled=None) -> dict:
    if unlabeled is not None and len(unlabeled):
        base = LogisticRegression(C=8.0, class_weight="balanced", max_iter=3000, solver="liblinear",
                                  random_state=seed)
        features = text_only_features(30000)
        combined = pd.concat([labeled, unlabeled], ignore_index=True)
        y = np.concatenate([labeled["label"].to_numpy(), -np.ones(len(unlabeled), dtype=int)])
        x = features.fit_transform(combined)  # unsupervised TF-IDF fit; labels are not used
        clf = SelfTrainingClassifier(base, threshold=0.95, max_iter=5).fit(x, y)
        score = lambda f: clf.predict_proba(features.transform(f))[:, 1]  # noqa: E731
        extra = {"pseudo_labeled": int((clf.transduction_[len(labeled):] != -1).sum())}
    else:
        pipe = _lr_pipeline(seed).fit(labeled, labeled["label"])
        score = lambda f: pipe.predict_proba(f)[:, 1]  # noqa: E731
        extra = {}
    thr = best_f1_threshold(val["label"], score(val))
    m = compute_metrics(test["label"], score(test), thr)
    return {"average_precision": m["average_precision"], "roc_auc": m["roc_auc"], "f1": m["f1"],
            "precision": m["precision"], "recall": m["recall"], "threshold": thr, **extra}


def run_limited_data(dataset_id: str = config.DEFAULT_DATASET_ID, sizes=(50, 100, 250, 500, 1000, 2500),
                     few_shot_k=(5, 10, 25), seeds=(0, 1, 2), self_training_sizes=(100, 500),
                     include_full: bool = True, progress=None) -> dict:
    progress = progress or (lambda m: None)
    df = load_prepared(dataset_id)
    train, val, test = get_split(df, "train"), get_split(df, "val"), get_split(df, "test")
    rows = []
    for seed in seeds:
        for n in sizes:
            if n >= len(train):
                continue
            progress(f"subset n={n} seed={seed}")
            sub = stratified_subset(train, n, seed)
            rows.append({"protocol": "subset", "labeled": n, "n_fraud": int(sub["label"].sum()), "seed": seed,
                         **_fit_eval(sub, val, test, seed)})
        for k in few_shot_k:
            progress(f"few-shot k={k} seed={seed}")
            sub = few_shot_subset(train, k, seed)
            rows.append({"protocol": "few_shot", "labeled": len(sub), "n_fraud": int(sub["label"].sum()),
                         "seed": seed, **_fit_eval(sub, val, test, seed)})
        for n in self_training_sizes:
            progress(f"self-training n={n} seed={seed}")
            sub = stratified_subset(train, n, seed)
            unlabeled = train[~train["row_id"].isin(sub["row_id"])].copy()
            unlabeled["label"] = -1  # hidden, NOT assumed genuine
            rows.append({"protocol": "self_training", "labeled": n, "n_fraud": int(sub["label"].sum()), "seed": seed,
                         "unlabeled": len(unlabeled), **_fit_eval(sub, val, test, seed, unlabeled)})
    if include_full:
        progress("full supervised baseline")
        rows.append({"protocol": "full", "labeled": len(train), "n_fraud": int(train["label"].sum()), "seed": 0,
                     **_fit_eval(train, val, test, 0)})
    table = pd.DataFrame(rows)
    agg = (table.groupby(["protocol", "labeled"])
           .agg(ap_mean=("average_precision", "mean"), ap_std=("average_precision", "std"),
                f1_mean=("f1", "mean"), f1_std=("f1", "std"), recall_mean=("recall", "mean"),
                runs=("seed", "count")).reset_index().fillna(0))
    stamp = timestamp_slug()
    csv_path = config.EXPERIMENT_REPORTS_DIR / f"limited_data_{stamp}.csv"
    table.to_csv(csv_path, index=False)
    report = {"created_at": utc_iso(), "dataset_id": dataset_id, "seeds": list(seeds), "sizes": list(sizes),
              "few_shot_k": list(few_shot_k), "self_training_sizes": list(self_training_sizes),
              "model": "TF-IDF + Logistic Regression", "evaluation": "fixed test split; threshold from validation",
              "runs": rows, "aggregate": agg.to_dict("records"), "runs_csv": relative_to_base(csv_path)}
    path = config.EXPERIMENT_REPORTS_DIR / f"limited_data_{stamp}.json"
    write_json(path, report)
    report["report_path"] = relative_to_base(path)
    return report


def plot_limited_data(report: dict):
    from src.evaluation.metrics import _COLORS, _fig

    agg = pd.DataFrame(report["aggregate"])
    fig, ax = _fig((6, 4))
    for i, proto in enumerate(["subset", "few_shot", "self_training"]):
        part = agg[agg["protocol"] == proto].sort_values("labeled")
        if part.empty:
            continue
        ax.errorbar(part["labeled"], part["ap_mean"], yerr=part["ap_std"], marker="o", capsize=3,
                    label=proto.replace("_", " "), color=_COLORS[i], lw=2)
    full = agg[agg["protocol"] == "full"]
    if not full.empty:
        ax.axhline(full["ap_mean"].iloc[0], ls="--", color="#64748B",
                   label=f"full supervised ({int(full['labeled'].iloc[0]):,})")
    ax.set_xscale("log")
    ax.set_xlabel("Labeled training examples (log scale)")
    ax.set_ylabel("Test average precision")
    ax.set_ylim(0, 1)
    ax.set_title("Performance vs labeled data (mean ± std over seeds)", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig
