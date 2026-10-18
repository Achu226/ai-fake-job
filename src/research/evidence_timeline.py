"""Recruitment Fraud Evidence Timeline.

Every event is appended (never overwritten) with a UTC timestamp, the actor/process that
created it and an evidence class:
  * ``automated_finding``  - produced by models/rules (submission analysis, risk changes)
  * ``user_allegation``    - reports or evidence files submitted by users (unverified)
  * ``human_review``       - a reviewer's label decision (a judgement, not independent proof)
  * ``verified_evidence``  - results recorded by a reviewer after independent verification
  * ``system``             - bookkeeping (retraining, exports)
Appearing in the timeline does NOT make a document or claim authentic; uploaded files are
only fingerprinted (SHA-256) so later copies can be compared with what was received.
"""
from __future__ import annotations

from pathlib import Path

import config
from src.database import repository as repo
from src.security.file_validation import validate_upload
from src.security.privacy import mask_identifiers, redact_for_storage
from src.utils.metrics_helpers import sha256_bytes
from src.utils.paths import safe_join, sanitize_filename

EVIDENCE_CLASSES = {
    "automated_finding": "Automated finding (model / rules)",
    "user_allegation": "User-submitted allegation (unverified)",
    "human_review": "Human reviewer judgement",
    "verified_evidence": "Independently verified evidence",
    "system": "System event",
}
VERIFICATION_RESULTS = ("Confirmed fraudulent", "Confirmed genuine", "Could not verify")


def record_event(listing_id: str, event_type: str, evidence_class: str, summary: str, actor: str | None = None,
                 payload: dict | None = None, submission_id: str | None = None, content_hash: str | None = None,
                 model_version: str | None = None) -> str:
    if evidence_class not in EVIDENCE_CLASSES:
        raise ValueError(f"Unknown evidence class '{evidence_class}'")
    return repo.add_timeline_event(listing_id=listing_id, event_type=event_type, evidence_class=evidence_class,
                                   summary=mask_identifiers(summary), actor=actor or "unknown", payload=payload or {},
                                   submission_id=submission_id, content_hash=content_hash,
                                   model_version=model_version)


def record_analysis(listing_id: str, submission_id: str, content_hash: str, decision: dict, actor: str,
                    previous: dict | None) -> None:
    """Submission + prediction events, plus listing-change and risk-change events if applicable."""
    if previous is None:
        record_event(listing_id, "submission", "automated_finding", "Listing first submitted for analysis.",
                     actor, {"source": "analysis"}, submission_id, content_hash)
    elif previous.get("content_hash") != content_hash:
        record_event(listing_id, "listing_changed", "automated_finding",
                     "Listing content changed since the previous submission (different content hash).", actor,
                     {"previous_submission": previous["id"], "previous_hash": previous["content_hash"],
                      "new_hash": content_hash}, submission_id, content_hash)
    else:
        record_event(listing_id, "resubmission", "automated_finding", "Identical listing content re-submitted.",
                     actor, {"previous_submission": previous["id"]}, submission_id, content_hash)
    record_event(listing_id, "prediction", "automated_finding",
                 f"{decision['prediction']} - risk {decision['risk_score']:.0f}/100 ({decision['risk_category']}).",
                 "detection_service", {"risk_score": decision["risk_score"], "prediction": decision["prediction"],
                                       "risk_category": decision["risk_category"],
                                       "model_score": decision["model_score"], "calibrated": decision["calibrated"]},
                 submission_id, content_hash, decision["model_version"])
    if previous is not None:
        prev_preds = repo.predictions_for_submission(previous["id"])
        if prev_preds:
            delta = decision["risk_score"] - prev_preds[-1]["risk_score"]
            if abs(delta) >= 1:
                record_event(listing_id, "risk_change", "automated_finding",
                             f"Risk score changed by {delta:+.0f} points (from {prev_preds[-1]['risk_score']:.0f}).",
                             "detection_service", {"from": prev_preds[-1]["risk_score"], "to": decision["risk_score"],
                                                   "from_model": prev_preds[-1]["model_version"],
                                                   "to_model": decision["model_version"]},
                             submission_id, content_hash, decision["model_version"])


def add_report(listing_id: str, reporter: str, report_type: str, description: str,
               external_reference: str | None = None, submission_id: str | None = None) -> str:
    report_id = repo.add_fraud_report(listing_id=listing_id, submission_id=submission_id, reporter=reporter,
                                      report_type=report_type, description_redacted=redact_for_storage(description),
                                      external_reference=(external_reference or "")[:300] or None)
    record_event(listing_id, "fraud_report", "user_allegation", f"{report_type} report submitted (unverified).",
                 reporter, {"report_id": report_id, "external_reference": external_reference}, submission_id)
    return report_id


def add_evidence_file(listing_id: str, data: bytes, filename: str, actor: str, description: str = "") -> dict:
    """Validate, fingerprint and store an uploaded evidence file."""
    check = validate_upload(data, filename)
    if not check.ok:
        raise ValueError(check.error)
    digest = sha256_bytes(data)
    folder = safe_join(config.EVIDENCE_DIR, sanitize_filename(listing_id))
    folder.mkdir(parents=True, exist_ok=True)
    target = safe_join(folder, f"{digest[:24]}{check.extension}")
    target.write_bytes(data)
    payload = {"sha256": digest, "bytes": len(data), "file_type": check.kind,
               "original_name": sanitize_filename(filename), "stored_as": target.name,
               "description": mask_identifiers(description)[:500]}
    record_event(listing_id, "evidence_upload", "user_allegation",
                 f"Evidence file uploaded ({check.kind}, {len(data):,} bytes). Authenticity not verified.",
                 actor, payload)
    return payload


def add_verification(listing_id: str, result: str, verifier: str, method: str, notes: str = "") -> str:
    if result not in VERIFICATION_RESULTS:
        raise ValueError("Invalid verification result")
    if not verifier.strip() or not method.strip():
        raise ValueError("Verifier name and verification method are required")
    return record_event(listing_id, "verification", "verified_evidence", f"Verification: {result} (via {method}).",
                        verifier, {"result": result, "method": method, "notes": mask_identifiers(notes)[:1000]})


def get_timeline(listing_id: str) -> list[dict]:
    events = repo.timeline_for_listing(listing_id)
    for ev in events:
        ev["evidence_class_label"] = EVIDENCE_CLASSES.get(ev["evidence_class"], ev["evidence_class"])
    return events


def verify_evidence_file(listing_id: str, data: bytes) -> list[dict]:
    """Return earlier evidence events whose SHA-256 matches the provided bytes."""
    digest = sha256_bytes(data)
    return [e for e in get_timeline(listing_id)
            if e["event_type"] == "evidence_upload" and (e.get("payload") or {}).get("sha256") == digest]


def evidence_path(listing_id: str, stored_as: str) -> Path:
    return safe_join(config.EVIDENCE_DIR, sanitize_filename(listing_id), sanitize_filename(stored_as))
