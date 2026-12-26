"""Data-access functions. All queries go through the ORM (parameterised by SQLAlchemy)."""
from __future__ import annotations

from datetime import timedelta
from typing import Any

from sqlalchemy import func, select

from src.database.connection import session_scope
from src.database.models import (AuditEvent, CaseFingerprint, EvaluationRun, FraudReport, JobSubmission,
                                 ModelVersion, PredictionResult, RelatedCaseMatch, ReviewDecision,
                                 ReviewQueueItem, TimelineEvent, TrainingRun)
from src.utils.metrics_helpers import utc_now, utc_iso

MAX_TEXT_CHARS = 50_000


def _clip(text: str | None, limit: int = MAX_TEXT_CHARS) -> str | None:
    return None if text is None else str(text)[:limit]


def row_to_dict(obj) -> dict[str, Any]:
    out = {}
    for col in obj.__table__.columns:
        value = getattr(obj, col.name)
        out[col.name] = utc_iso(value) if hasattr(value, "tzinfo") else value
    return out


# ------------------------------------------------------------------ submissions & predictions
def create_submission(**fields) -> str:
    fields["redacted_text"] = _clip(fields.get("redacted_text", "")) or ""
    fields["raw_text"] = _clip(fields.get("raw_text"))
    with session_scope() as s:
        sub = JobSubmission(**fields)
        s.add(sub)
        s.flush()
        return sub.id


def add_prediction(**fields) -> str:
    with session_scope() as s:
        pred = PredictionResult(**fields)
        s.add(pred)
        s.flush()
        return pred.id


def get_submission(submission_id: str) -> dict | None:
    with session_scope() as s:
        sub = s.get(JobSubmission, submission_id)
        return row_to_dict(sub) if sub else None


def latest_submission_for_listing(listing_id: str) -> dict | None:
    with session_scope() as s:
        sub = s.scalars(select(JobSubmission).where(JobSubmission.listing_id == listing_id)
                        .order_by(JobSubmission.created_at.desc())).first()
        return row_to_dict(sub) if sub else None


def list_submissions(limit: int = 500) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(JobSubmission).order_by(JobSubmission.created_at.desc()).limit(limit)).all()
        return [row_to_dict(r) for r in rows]


def predictions_for_submission(submission_id: str) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(PredictionResult).where(PredictionResult.submission_id == submission_id)
                         .order_by(PredictionResult.created_at)).all()
        return [row_to_dict(r) for r in rows]


def list_predictions(limit: int = 1000) -> list[dict]:
    with session_scope() as s:
        rows = s.execute(select(PredictionResult, JobSubmission)
                         .join(JobSubmission, PredictionResult.submission_id == JobSubmission.id)
                         .order_by(PredictionResult.created_at.desc()).limit(limit)).all()
        out = []
        for pred, sub in rows:
            d = row_to_dict(pred)
            d.update({"listing_id": sub.listing_id, "title": sub.title, "source_type": sub.source_type,
                      "company_name_masked": sub.company_name_masked, "redacted_text": sub.redacted_text})
            out.append(d)
        return out


def prediction_stats() -> dict:
    with session_scope() as s:
        by_pred = dict(s.execute(select(PredictionResult.prediction, func.count())
                                 .group_by(PredictionResult.prediction)).all())
        by_cat = dict(s.execute(select(PredictionResult.risk_category, func.count())
                                .group_by(PredictionResult.risk_category)).all())
        n_sub = s.scalar(select(func.count()).select_from(JobSubmission)) or 0
        n_rev = s.scalar(select(func.count()).select_from(ReviewDecision)) or 0
        pending = s.scalar(select(func.count()).select_from(ReviewQueueItem)
                           .where(ReviewQueueItem.status == "pending")) or 0
    return {"by_prediction": by_pred, "by_category": by_cat, "submissions": n_sub,
            "review_decisions": n_rev, "pending_reviews": pending}


# ------------------------------------------------------------------ fingerprints & matches
def add_fingerprints(submission_id: str, items: list[dict]) -> None:
    with session_scope() as s:
        for item in items:
            s.add(CaseFingerprint(submission_id=submission_id, **item))


def fingerprints_by_hash(hashes: list[str], exclude_submission: str | None = None) -> list[dict]:
    if not hashes:
        return []
    with session_scope() as s:
        q = select(CaseFingerprint).where(CaseFingerprint.keyed_hash.in_(hashes))
        if exclude_submission:
            q = q.where(CaseFingerprint.submission_id != exclude_submission)
        return [row_to_dict(r) for r in s.scalars(q).all()]


def fingerprints_for(submission_id: str) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(CaseFingerprint).where(CaseFingerprint.submission_id == submission_id)).all()
        return [row_to_dict(r) for r in rows]


def add_related_match(**fields) -> None:
    with session_scope() as s:
        s.add(RelatedCaseMatch(**fields))


def related_matches(submission_id: str) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(RelatedCaseMatch).where(RelatedCaseMatch.submission_id == submission_id)
                         .order_by(RelatedCaseMatch.score.desc())).all()
        return [row_to_dict(r) for r in rows]


# ------------------------------------------------------------------ timeline & reports
def add_timeline_event(**fields) -> str:
    fields["summary"] = (fields.get("summary") or "")[:500]
    with session_scope() as s:
        ev = TimelineEvent(**fields)
        s.add(ev)
        s.flush()
        return ev.id


def timeline_for_listing(listing_id: str) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(TimelineEvent).where(TimelineEvent.listing_id == listing_id)
                         .order_by(TimelineEvent.created_at, TimelineEvent.id)).all()
        return [row_to_dict(r) for r in rows]


def listing_ids() -> list[dict]:
    with session_scope() as s:
        rows = s.execute(select(JobSubmission.listing_id, func.max(JobSubmission.title),
                                func.count(JobSubmission.id), func.max(JobSubmission.created_at))
                         .group_by(JobSubmission.listing_id)
                         .order_by(func.max(JobSubmission.created_at).desc())).all()
        return [{"listing_id": r[0], "title": r[1], "submissions": r[2], "last_seen": utc_iso(r[3])}
                for r in rows]


def add_fraud_report(**fields) -> str:
    with session_scope() as s:
        rep = FraudReport(**fields)
        s.add(rep)
        s.flush()
        return rep.id


def reported_as_scam(submission_ids: list[str]) -> set[str]:
    """Submissions a user reported as a scam or a reviewer confirmed as fraudulent."""
    if not submission_ids:
        return set()
    with session_scope() as s:
        reported = s.scalars(select(FraudReport.submission_id).where(FraudReport.submission_id.in_(submission_ids)))
        confirmed = s.scalars(select(ReviewDecision.submission_id).where(
            ReviewDecision.submission_id.in_(submission_ids), ReviewDecision.decision == "Fraudulent"))
        return set(reported) | set(confirmed)


def reports_for_listing(listing_id: str) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(FraudReport).where(FraudReport.listing_id == listing_id)
                         .order_by(FraudReport.created_at)).all()
        return [row_to_dict(r) for r in rows]


# ------------------------------------------------------------------ review
def upsert_queue_item(submission_id: str, prediction_id: str | None, priority: float, reason: str) -> None:
    with session_scope() as s:
        item = s.scalars(select(ReviewQueueItem).where(ReviewQueueItem.submission_id == submission_id)).first()
        if item is None:
            s.add(ReviewQueueItem(submission_id=submission_id, prediction_id=prediction_id,
                                  priority=priority, reason=reason[:300]))
        elif item.status == "pending":
            item.priority, item.prediction_id = max(item.priority, priority), prediction_id
            item.reason, item.updated_at = reason[:300], utc_now()


def set_queue_status(submission_id: str, status: str) -> None:
    with session_scope() as s:
        item = s.scalars(select(ReviewQueueItem).where(ReviewQueueItem.submission_id == submission_id)).first()
        if item is None:
            s.add(ReviewQueueItem(submission_id=submission_id, status=status, reason="manual review"))
        else:
            item.status, item.updated_at = status, utc_now()


def queue_items(status: str | None = None) -> list[dict]:
    with session_scope() as s:
        q = select(ReviewQueueItem, JobSubmission).join(JobSubmission,
                                                         ReviewQueueItem.submission_id == JobSubmission.id)
        if status:
            q = q.where(ReviewQueueItem.status == status)
        rows = s.execute(q.order_by(ReviewQueueItem.priority.desc())).all()
        out = []
        for item, sub in rows:
            d = row_to_dict(item)
            d.update({"listing_id": sub.listing_id, "title": sub.title, "source_type": sub.source_type,
                      "redacted_text": sub.redacted_text, "submitted_at": utc_iso(sub.created_at)})
            out.append(d)
        return out


def add_review_decision(**fields) -> str:
    with session_scope() as s:
        dec = ReviewDecision(**fields)
        s.add(dec)
        s.flush()
        return dec.id


def decisions_for(submission_id: str) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(ReviewDecision).where(ReviewDecision.submission_id == submission_id)
                         .order_by(ReviewDecision.created_at)).all()
        return [row_to_dict(r) for r in rows]


def all_decisions() -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(ReviewDecision).order_by(ReviewDecision.created_at)).all()
        return [row_to_dict(r) for r in rows]


# ------------------------------------------------------------------ models, runs, audit
def record_model_version(meta: dict) -> None:
    with session_scope() as s:
        if s.get(ModelVersion, meta["version"]) is None:
            s.add(ModelVersion(version=meta["version"], name=meta.get("name", ""), kind=meta.get("kind", ""),
                               path=meta.get("path"), dataset_id=meta.get("dataset_id"),
                               metrics={"val": meta.get("val_metrics"), "test": meta.get("test_metrics")}))


def record_training_run(**fields) -> str:
    with session_scope() as s:
        run = TrainingRun(**fields)
        s.add(run)
        s.flush()
        return run.id


def list_training_runs(limit: int = 50) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(TrainingRun).order_by(TrainingRun.created_at.desc()).limit(limit)).all()
        return [row_to_dict(r) for r in rows]


def record_evaluation_run(**fields) -> str:
    with session_scope() as s:
        run = EvaluationRun(**fields)
        s.add(run)
        s.flush()
        return run.id


def list_evaluation_runs(kind: str | None = None, limit: int = 100) -> list[dict]:
    with session_scope() as s:
        q = select(EvaluationRun)
        if kind:
            q = q.where(EvaluationRun.kind == kind)
        rows = s.scalars(q.order_by(EvaluationRun.created_at.desc()).limit(limit)).all()
        return [row_to_dict(r) for r in rows]


def add_audit(action: str, actor: str | None, target: str | None = None, details: dict | None = None) -> None:
    with session_scope() as s:
        s.add(AuditEvent(action=action, actor=actor, target=target, details=details))


def list_audit(limit: int = 200) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(AuditEvent).order_by(AuditEvent.created_at.desc()).limit(limit)).all()
        return [row_to_dict(r) for r in rows]


def purge_expired(now=None) -> int:
    """Delete submissions whose retention period has expired (cascades to dependent rows)."""
    now = now or utc_now()
    with session_scope() as s:
        expired = s.scalars(select(JobSubmission).where(JobSubmission.retention_until.is_not(None))
                            .where(JobSubmission.retention_until < now)).all()
        ids = [e.id for e in expired]
        for sub in expired:
            s.query(TimelineEvent).filter(TimelineEvent.submission_id == sub.id).delete()
            s.query(ReviewDecision).filter(ReviewDecision.submission_id == sub.id).delete()
            s.query(ReviewQueueItem).filter(ReviewQueueItem.submission_id == sub.id).delete()
            s.query(CaseFingerprint).filter(CaseFingerprint.submission_id == sub.id).delete()
            s.query(RelatedCaseMatch).filter((RelatedCaseMatch.submission_id == sub.id)
                                             | (RelatedCaseMatch.matched_submission_id == sub.id)).delete()
            s.delete(sub)
        return len(ids)


def retention_deadline(days: int):
    return utc_now() + timedelta(days=int(days))
