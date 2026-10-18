"""ORM tables. Identifiers are UUID strings; timestamps are timezone-aware UTC.

Sensitive data minimisation: submissions store *redacted* text (e-mails, phones and ID
numbers replaced by tokens) unless ``privacy.store_raw_text`` is enabled; identifiers
used for case matching are stored only as keyed hashes.
"""
from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from src.utils.metrics_helpers import utc_now


def new_id() -> str:
    return uuid.uuid4().hex


class Base(DeclarativeBase):
    pass


class JobSubmission(Base):
    __tablename__ = "job_submissions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    listing_id: Mapped[str] = mapped_column(String(64), index=True)
    source_type: Mapped[str] = mapped_column(String(32))  # job_form | document | screenshot | message
    title: Mapped[str | None] = mapped_column(String(300))
    company_name_masked: Mapped[str | None] = mapped_column(String(200))
    company_key: Mapped[str | None] = mapped_column(String(64), index=True)  # keyed hash
    domain_key: Mapped[str | None] = mapped_column(String(64), index=True)   # keyed hash
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    redacted_text: Mapped[str] = mapped_column(Text)
    raw_text: Mapped[str | None] = mapped_column(Text)  # only if store_raw_text is enabled
    structured: Mapped[dict | None] = mapped_column(JSON)
    submitted_by: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    retention_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    predictions: Mapped[list["PredictionResult"]] = relationship(back_populates="submission",
                                                                 cascade="all, delete-orphan")


class PredictionResult(Base):
    __tablename__ = "prediction_results"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    submission_id: Mapped[str] = mapped_column(ForeignKey("job_submissions.id", ondelete="CASCADE"), index=True)
    profile_id: Mapped[str | None] = mapped_column(String(40))
    model_version: Mapped[str] = mapped_column(String(300))
    mode: Mapped[str] = mapped_column(String(20))
    ml_score: Mapped[float | None] = mapped_column(Float)
    dl_score: Mapped[float | None] = mapped_column(Float)
    model_score: Mapped[float | None] = mapped_column(Float)
    calibrated: Mapped[bool] = mapped_column(Boolean, default=False)
    indicator_score: Mapped[float] = mapped_column(Float, default=0.0)
    risk_score: Mapped[float] = mapped_column(Float)
    risk_category: Mapped[str] = mapped_column(String(20))
    prediction: Mapped[str] = mapped_column(String(20), index=True)
    uncertainty: Mapped[float | None] = mapped_column(Float)
    review_reasons: Mapped[list | None] = mapped_column(JSON)
    indicators: Mapped[list | None] = mapped_column(JSON)
    details: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    submission: Mapped[JobSubmission] = relationship(back_populates="predictions")


class ModelVersion(Base):
    __tablename__ = "model_versions"
    version: Mapped[str] = mapped_column(String(120), primary_key=True)
    name: Mapped[str] = mapped_column(String(60))
    kind: Mapped[str] = mapped_column(String(20))
    path: Mapped[str | None] = mapped_column(String(300))
    dataset_id: Mapped[str | None] = mapped_column(String(80))
    metrics: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class TrainingRun(Base):
    __tablename__ = "training_runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    kind: Mapped[str] = mapped_column(String(30))
    dataset_id: Mapped[str | None] = mapped_column(String(80))
    status: Mapped[str] = mapped_column(String(20))
    parameters: Mapped[dict | None] = mapped_column(JSON)
    summary: Mapped[dict | None] = mapped_column(JSON)
    report_path: Mapped[str | None] = mapped_column(String(300))
    started_by: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    kind: Mapped[str] = mapped_column(String(40), index=True)  # cross_dataset | adversarial | ...
    model_version: Mapped[str | None] = mapped_column(String(300))
    metrics: Mapped[dict | None] = mapped_column(JSON)
    report_path: Mapped[str | None] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ReviewQueueItem(Base):
    __tablename__ = "review_queue"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    submission_id: Mapped[str] = mapped_column(ForeignKey("job_submissions.id", ondelete="CASCADE"),
                                               unique=True, index=True)
    prediction_id: Mapped[str | None] = mapped_column(ForeignKey("prediction_results.id", ondelete="SET NULL"))
    priority: Mapped[float] = mapped_column(Float, default=0.0)
    reason: Mapped[str | None] = mapped_column(String(300))
    status: Mapped[str] = mapped_column(String(20), default="pending", index=True)  # pending|reviewed|disputed
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ReviewDecision(Base):
    __tablename__ = "review_decisions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    submission_id: Mapped[str] = mapped_column(ForeignKey("job_submissions.id", ondelete="CASCADE"), index=True)
    prediction_id: Mapped[str | None] = mapped_column(String(32))
    decision: Mapped[str] = mapped_column(String(20))  # Fraudulent | Genuine | Inconclusive
    reviewer: Mapped[str] = mapped_column(String(100))
    notes: Mapped[str | None] = mapped_column(Text)
    is_adjudication: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)


class FraudReport(Base):
    __tablename__ = "fraud_reports"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    listing_id: Mapped[str] = mapped_column(String(64), index=True)
    submission_id: Mapped[str | None] = mapped_column(ForeignKey("job_submissions.id", ondelete="SET NULL"))
    reporter: Mapped[str | None] = mapped_column(String(100))
    report_type: Mapped[str] = mapped_column(String(40))
    description_redacted: Mapped[str] = mapped_column(Text)
    external_reference: Mapped[str | None] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class TimelineEvent(Base):
    __tablename__ = "timeline_events"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    listing_id: Mapped[str] = mapped_column(String(64), index=True)
    submission_id: Mapped[str | None] = mapped_column(String(32), index=True)
    event_type: Mapped[str] = mapped_column(String(40))
    evidence_class: Mapped[str] = mapped_column(String(30))  # user_allegation|automated_finding|verified_evidence|system
    actor: Mapped[str | None] = mapped_column(String(100))
    summary: Mapped[str] = mapped_column(String(500))
    payload: Mapped[dict | None] = mapped_column(JSON)
    content_hash: Mapped[str | None] = mapped_column(String(64))
    model_version: Mapped[str | None] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)


class CaseFingerprint(Base):
    __tablename__ = "case_fingerprints"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    submission_id: Mapped[str] = mapped_column(ForeignKey("job_submissions.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(20))  # company | domain | email | phone | url
    keyed_hash: Mapped[str] = mapped_column(String(64), index=True)
    masked_value: Mapped[str | None] = mapped_column(String(120))


class RelatedCaseMatch(Base):
    __tablename__ = "related_case_matches"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    submission_id: Mapped[str] = mapped_column(ForeignKey("job_submissions.id", ondelete="CASCADE"), index=True)
    matched_submission_id: Mapped[str] = mapped_column(ForeignKey("job_submissions.id", ondelete="CASCADE"))
    method: Mapped[str] = mapped_column(String(40))
    score: Mapped[float] = mapped_column(Float)
    reasons: Mapped[list | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AuditEvent(Base):
    __tablename__ = "audit_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    action: Mapped[str] = mapped_column(String(60), index=True)
    actor: Mapped[str | None] = mapped_column(String(100))
    target: Mapped[str | None] = mapped_column(String(120))
    details: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
