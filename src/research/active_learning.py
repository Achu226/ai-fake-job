"""Active learning with human review.

* Uncertainty: distance of the (calibrated) score to the decision threshold, binary entropy
  and ML/DL disagreement are combined into a priority in [0, 1].
* Review queue: pending -> reviewed / disputed. A case is *disputed* when reviewers gave
  conflicting Fraudulent/Genuine labels and no adjudication decision exists.
* Only consensus (or adjudicated) Fraudulent/Genuine decisions become verified labels.
  Unreviewed predictions are never treated as ground truth.
* Retraining requires explicit approval, excludes reviewed items that duplicate validation
  or test rows, and reports before/after metrics on the unchanged validation and test splits.
  The new model is saved as a *candidate*; promotion is a separate explicit step.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd

import config
from src.data.preprocessing import clean_text, ensure_schema
from src.database import repository as repo
from src.models import registry
from src.research import evidence_timeline
from src.security.audit import audit
from src.utils.metrics_helpers import sha256_text, timestamp_slug, utc_iso, write_json
from src.utils.paths import relative_to_base

DECISIONS = ("Fraudulent", "Genuine", "Inconclusive")


def binary_entropy(p: float) -> float:
    p = min(max(float(p), 1e-9), 1 - 1e-9)
    return float(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)))


def uncertainty_priority(decision: dict, components: dict | None = None) -> tuple[float, str]:
    components = components or {}
    score, thr = decision.get("model_score"), decision.get("threshold")
    reasons = list(decision.get("review_reasons") or [])
    if score is None or thr is None:
        return 1.0, "No model score available"
    margin_term = decision.get("uncertainty") or 0.0
    entropy_term = binary_entropy(score)
    disagree = 0.0
    if "ml" in components and "dl" in components:
        a = components["ml"]["raw"] >= components["ml"]["threshold"]
        b = components["dl"]["raw"] >= components["dl"]["threshold"]
        disagree = 1.0 if a != b else 0.0
    priority = round(0.5 * margin_term + 0.3 * entropy_term + 0.2 * disagree, 4)
    return priority, "; ".join(reasons) or f"uncertainty {priority:.2f}"


def consensus(decisions: list[dict]) -> tuple[str, str | None]:
    """Return (status, label). status: pending | reviewed | disputed."""
    if not decisions:
        return "pending", None
    adjudications = [d for d in decisions if d["is_adjudication"]]
    if adjudications:
        label = adjudications[-1]["decision"]
        return "reviewed", label if label != "Inconclusive" else None
    latest_by_reviewer: dict[str, str] = {}
    for d in decisions:
        latest_by_reviewer[d["reviewer"].strip().lower()] = d["decision"]
    labels = {v for v in latest_by_reviewer.values() if v != "Inconclusive"}
    if len(labels) > 1:
        return "disputed", None
    return "reviewed", labels.pop() if labels else None


def record_decision(submission_id: str, decision: str, reviewer: str, notes: str = "",
                    is_adjudication: bool = False) -> dict:
    if decision not in DECISIONS:
        raise ValueError("Decision must be Fraudulent, Genuine or Inconclusive")
    reviewer = (reviewer or "").strip()
    if not reviewer:
        raise ValueError("Reviewer name is required")
    sub = repo.get_submission(submission_id)
    if not sub:
        raise KeyError("Submission not found")
    preds = repo.predictions_for_submission(submission_id)
    repo.add_review_decision(submission_id=submission_id, prediction_id=preds[-1]["id"] if preds else None,
                             decision=decision, reviewer=reviewer[:100], notes=(notes or "")[:2000],
                             is_adjudication=is_adjudication)
    status, label = consensus(repo.decisions_for(submission_id))
    repo.set_queue_status(submission_id, status)
    evidence_timeline.record_event(sub["listing_id"], "review_decision", "human_review",
                                   f"Reviewer decision: {decision}" + (" (adjudication)" if is_adjudication else "")
                                   + f"; case status now {status}.", reviewer,
                                   {"decision": decision, "status": status, "consensus_label": label},
                                   submission_id)
    audit("review_decision", reviewer, submission_id, {"decision": decision, "status": status})
    return {"status": status, "label": label}


def rank_unreviewed(limit: int = 50) -> list[dict]:
    """Rank the latest prediction of every unreviewed submission by uncertainty priority."""
    reviewed = {d["submission_id"] for d in repo.all_decisions()}
    seen, ranked = set(), []
    for p in repo.list_predictions(5000):
        if p["submission_id"] in seen or p["submission_id"] in reviewed:
            continue
        seen.add(p["submission_id"])
        comps = (p.get("details") or {}).get("components") or {}
        decision = {"model_score": p["model_score"], "threshold": (p.get("details") or {}).get("threshold"),
                    "uncertainty": p["uncertainty"], "review_reasons": p.get("review_reasons")}
        priority, reason = uncertainty_priority(decision, comps)
        ranked.append({**p, "priority": priority, "priority_reason": reason})
    ranked.sort(key=lambda r: r["priority"], reverse=True)
    return ranked[:limit]


def enqueue_top(n: int = 20) -> int:
    count = 0
    for item in rank_unreviewed(n):
        repo.upsert_queue_item(item["submission_id"], item["id"], item["priority"], item["priority_reason"])
        count += 1
    return count


def verified_labels() -> pd.DataFrame:
    decisions = repo.all_decisions()
    by_sub: dict[str, list] = {}
    for d in decisions:
        by_sub.setdefault(d["submission_id"], []).append(d)
    rows = []
    for sid, decs in by_sub.items():
        status, label = consensus(decs)
        if status != "reviewed" or label is None:
            continue
        sub = repo.get_submission(sid)
        if not sub:
            continue
        rows.append({"submission_id": sid, "listing_id": sub["listing_id"], "title": sub["title"] or "",
                     "description": sub["redacted_text"], "fraudulent": 1 if label == "Fraudulent" else 0,
                     "content_hash": sub["content_hash"], "n_reviews": len(decs),
                     "reviewers": len({d["reviewer"].lower() for d in decs}),
                     "last_reviewed": decs[-1]["created_at"]})
    return pd.DataFrame(rows)


def export_verified_labels(actor: str = "admin") -> tuple[pd.DataFrame, str | None]:
    df = verified_labels()
    if df.empty:
        return df, None
    path = config.REVIEWED_LABELS_DIR / f"verified_labels_{timestamp_slug()}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    audit("export_verified_labels", actor, relative_to_base(path), {"rows": int(len(df))})
    return df, relative_to_base(path)


def _leakage_filter(new: pd.DataFrame, holdout: pd.DataFrame, threshold: float = 0.9) -> tuple[pd.DataFrame, int]:
    """Drop reviewed items that duplicate / near-duplicate validation or test rows."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors

    exact = new["content_hash"].isin(set(holdout["content_hash"]))
    remaining = new[~exact]
    if remaining.empty:
        return remaining, int(exact.sum())
    vec = TfidfVectorizer(min_df=1, sublinear_tf=True).fit(holdout["text"])
    nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(vec.transform(holdout["text"]))
    dist, _ = nn.kneighbors(vec.transform(remaining["text"]))
    near = (1 - dist.ravel()) >= threshold
    return remaining[~near], int(exact.sum() + near.sum())


def retrain_with_verified(approved_by: str, approved: bool, dataset_id: str = config.DEFAULT_DATASET_ID) -> dict:
    if not approved or not (approved_by or "").strip():
        raise PermissionError("Retraining requires explicit approval and the approver's name")
    from src.data.store import get_split, load_prepared
    from src.evaluation.metrics import best_f1_threshold, compute_metrics
    from src.models.train_ml import train_single

    current = registry.production_meta("ml_text")
    if not current:
        raise RuntimeError("No production text model to compare against")
    labels = verified_labels()
    if labels.empty:
        raise RuntimeError("No verified labels available")
    df = load_prepared(dataset_id)
    train, val, test = get_split(df, "train"), get_split(df, "val"), get_split(df, "test")
    new = ensure_schema(labels.rename(columns={"fraudulent": "label"}))
    new["text"] = [clean_text(f"{t} . {d}") for t, d in zip(new["title"], new["description"])]
    new["dl_text"] = new["description"]
    new["content_hash"] = [sha256_text(t) for t in new["text"]]
    new, removed = _leakage_filter(new, pd.concat([val, test]))
    if new.empty:
        raise RuntimeError("All verified labels duplicate validation/test rows; nothing to add")
    new["row_id"] = -np.arange(1, len(new) + 1)
    augmented = pd.concat([train, new[train.columns.intersection(new.columns)]], ignore_index=True)
    augmented = ensure_schema(augmented)
    result = train_single(current["name"], augmented, val, test, dataset_id, current.get("seed", 42), save=True)
    cand = result["meta"]
    cand["candidate_of"] = current["version"]
    cand["added_verified_labels"] = int(len(new))
    registry.register_model(cand)
    report = {"created_at": utc_iso(), "approved_by": approved_by, "baseline": current["version"],
              "candidate": cand["version"], "added_rows": int(len(new)),
              "added_label_distribution": dict(Counter(new["label"].astype(int).tolist())),
              "removed_for_leakage": removed,
              "before": {"val": current["val_metrics"], "test": current["test_metrics"]},
              "after": {"val": cand["val_metrics"], "test": cand["test_metrics"]},
              "note": "Both models evaluated on the same untouched validation and test splits. "
                      "The candidate is NOT promoted automatically."}
    path = config.EXPERIMENT_REPORTS_DIR / f"retraining_{timestamp_slug()}.json"
    write_json(path, report)
    repo.record_training_run(kind="active_learning_retrain", dataset_id=dataset_id, status="candidate",
                             parameters={"approved_by": approved_by}, summary=report,
                             report_path=relative_to_base(path), started_by=approved_by)
    audit("retrain_with_verified_labels", approved_by, cand["version"], {"added": int(len(new))})
    report["report_path"] = relative_to_base(path)
    return report


def promote_candidate(version: str, approved_by: str) -> None:
    if not (approved_by or "").strip():
        raise PermissionError("Promotion requires the approver's name")
    meta = registry.get_model_meta(version)
    if not meta or meta.get("feature_set") != "text":
        raise ValueError("Candidate not found or not a text model")
    registry.set_production("ml_text", version)
    from src.models.hybrid_model import build_profiles

    build_profiles()
    audit("promote_model", approved_by, version, {"role": "ml_text"})
