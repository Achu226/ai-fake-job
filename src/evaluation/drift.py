"""Drift monitoring: are the texts people check, and the scores they get, still like the data
the models were trained and tested on?

Population Stability Index (PSI) per signal, with the usual bands:
< 0.10 stable · 0.10-0.25 moderate shift · > 0.25 significant shift (retraining recommended).
References: EMSCAD training text lengths, and the production models' own scores on the
untouched test split (test_scores.csv saved at training time).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.database import repository as repo
from src.models import registry

MIN_RECENT = 30
BANDS = ((0.10, "Stable"), (0.25, "Moderate shift"), (float("inf"), "Significant shift"))


def psi(reference, current, bins: int = 10) -> float:
    """PSI with quantile bins taken from the reference distribution."""
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def band(value: float) -> str:
    return next(name for limit, name in BANDS if value < limit)


def _reference_scores(role: str) -> np.ndarray | None:
    meta = registry.production_meta(role)
    if not meta:
        return None
    folder = config.BASE_DIR / (meta.get("dir") or Path(meta["path"]).parent)
    path = folder / "test_scores.csv"
    return pd.read_csv(path)["score"].to_numpy() if path.exists() else None


def _reference_lengths() -> np.ndarray | None:
    from src.data.store import load_prepared

    try:
        df = load_prepared(config.DEFAULT_DATASET_ID)
    except Exception:
        return None
    return df.loc[df["split"] == "train", "text"].str.split().str.len().to_numpy()


def drift_report(window: int = 300) -> dict:
    preds = pd.DataFrame(repo.list_predictions(window))
    report = {"window": window, "recent": int(len(preds)), "signals": [], "enough_data": len(preds) >= MIN_RECENT}
    if preds.empty:
        return report
    subs = {s["id"]: s for s in repo.list_submissions(window * 2)}
    lengths = [len(((subs.get(sid) or {}).get("redacted_text") or "").split()) for sid in preds["submission_id"]]
    candidates = [("Text length (words)", _reference_lengths(), np.asarray(lengths, float),
                   "Recent checks are much shorter or longer than the job ads the models learned from."),
                  ("ML model score", _reference_scores("ml_text"), preds["ml_score"].dropna().to_numpy(),
                   "The text model scores recent checks very differently from the test set."),
                  ("DistilBERT score", _reference_scores("dl"), preds["dl_score"].dropna().to_numpy(),
                   "The transformer scores recent checks very differently from the test set.")]
    for name, ref, cur, meaning in candidates:
        if ref is None or len(cur) < MIN_RECENT:
            report["signals"].append({"signal": name, "psi": None, "status": "Not enough data",
                                      "n_recent": int(len(cur)), "meaning": meaning})
            continue
        value = psi(ref, cur)
        report["signals"].append({"signal": name, "psi": round(value, 3), "status": band(value),
                                  "n_recent": int(len(cur)), "meaning": meaning,
                                  "reference": ref, "current": cur})
    flagged = preds["prediction"].isin(["Fake", "Needs Review"]).mean()
    report["flagged_share"] = float(flagged)
    report["retrain_recommended"] = any(s["status"] == "Significant shift" for s in report["signals"])
    return report
