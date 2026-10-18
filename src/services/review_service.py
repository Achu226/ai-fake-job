"""Review-center service layer used by the Streamlit pages."""
from __future__ import annotations

from src.database import repository as repo
from src.research import active_learning
from src.security.privacy import mask_identifiers


def queue(status: str | None = None) -> list[dict]:
    items = repo.queue_items(status)
    for item in items:
        item["preview"] = mask_identifiers(item["redacted_text"])[:220]
    return items


def case_detail(submission_id: str) -> dict | None:
    sub = repo.get_submission(submission_id)
    if not sub:
        return None
    decisions = repo.decisions_for(submission_id)
    status, label = active_learning.consensus(decisions)
    return {"submission": {**sub, "masked_text": mask_identifiers(sub["redacted_text"])},
            "predictions": repo.predictions_for_submission(submission_id), "decisions": decisions,
            "status": status, "consensus_label": label}


def submit_decision(submission_id: str, decision: str, reviewer: str, notes: str = "",
                    adjudication: bool = False) -> dict:
    return active_learning.record_decision(submission_id, decision, reviewer, notes, adjudication)


def review_history(limit: int = 500) -> list[dict]:
    decisions = repo.all_decisions()[-limit:]
    subs = {}
    for d in decisions:
        if d["submission_id"] not in subs:
            subs[d["submission_id"]] = repo.get_submission(d["submission_id"]) or {}
        d["listing_id"] = subs[d["submission_id"]].get("listing_id")
        d["title"] = subs[d["submission_id"]].get("title")
    return list(reversed(decisions))
