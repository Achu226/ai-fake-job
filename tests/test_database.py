from datetime import timedelta

import pytest

from src.database import repository as repo
from src.database.connection import database_status
from src.research import active_learning, evidence_timeline
from src.utils.metrics_helpers import utc_now


def _submission(listing="LST-TEST1", text="Pay the fee on WhatsApp", content_hash="h1", **kw):
    return repo.create_submission(listing_id=listing, source_type="job_form", title="Test job", content_hash=content_hash,
                                  redacted_text=text, **kw)


def test_database_created():
    status = database_status()
    assert status["ok"] and "job_submissions" in status["tables"] and "audit_events" in status["tables"]


def test_submission_and_prediction_roundtrip():
    sid = _submission()
    pid = repo.add_prediction(submission_id=sid, model_version="m@1", mode="ml", model_score=0.9, risk_score=80,
                              risk_category="Critical", prediction="Fake")
    assert repo.get_submission(sid)["listing_id"] == "LST-TEST1"
    preds = repo.predictions_for_submission(sid)
    assert preds[0]["id"] == pid and preds[0]["model_version"] == "m@1"


def test_review_consensus_dispute_and_adjudication():
    sid = _submission(listing="LST-REV")
    assert active_learning.record_decision(sid, "Fraudulent", "alice")["status"] == "reviewed"
    out = active_learning.record_decision(sid, "Genuine", "bob")
    assert out["status"] == "disputed" and out["label"] is None
    assert sid not in set(active_learning.verified_labels().get("submission_id", []))
    out = active_learning.record_decision(sid, "Fraudulent", "carol", "called HR", is_adjudication=True)
    assert out == {"status": "reviewed", "label": "Fraudulent"}
    assert sid in set(active_learning.verified_labels()["submission_id"])


def test_inconclusive_not_exported():
    sid = _submission(listing="LST-INC")
    active_learning.record_decision(sid, "Inconclusive", "alice")
    labels = active_learning.verified_labels()
    assert labels.empty or sid not in set(labels["submission_id"])


def test_invalid_review_inputs():
    sid = _submission(listing="LST-BAD")
    with pytest.raises(ValueError):
        active_learning.record_decision(sid, "Maybe", "alice")
    with pytest.raises(ValueError):
        active_learning.record_decision(sid, "Genuine", "  ")


def test_timeline_append_only_and_listing_change():
    first = _submission(listing="LST-TL", content_hash="aaa")
    decision = {"prediction": "Fake", "risk_score": 80.0, "risk_category": "Critical", "model_score": 0.9,
                "calibrated": True, "model_version": "m@1"}
    repo.add_prediction(submission_id=first, model_version="m@1", mode="ml", risk_score=80, risk_category="Critical",
                        prediction="Fake")
    evidence_timeline.record_analysis("LST-TL", first, "aaa", decision, "tester", None)
    prev = repo.get_submission(first)
    second = _submission(listing="LST-TL", content_hash="bbb")
    evidence_timeline.record_analysis("LST-TL", second, "bbb", {**decision, "risk_score": 50.0}, "tester", prev)
    events = evidence_timeline.get_timeline("LST-TL")
    types = [e["event_type"] for e in events]
    assert types[:2] == ["submission", "prediction"]
    assert "listing_changed" in types and "risk_change" in types
    assert all(e["created_at"].endswith("Z") for e in events)


def test_evidence_classes_distinguished():
    evidence_timeline.add_report("LST-EV", "user1", "Payment demanded", "They asked me to pay 500 to me@x.com")
    evidence_timeline.add_verification("LST-EV", "Confirmed fraudulent", "rev", "called official HR number")
    classes = {e["evidence_class"] for e in evidence_timeline.get_timeline("LST-EV")}
    assert {"user_allegation", "verified_evidence"} <= classes
    rep = repo.reports_for_listing("LST-EV")[0]
    assert "me@x.com" not in rep["description_redacted"]
    with pytest.raises(ValueError):
        evidence_timeline.add_verification("LST-EV", "Confirmed fraudulent", "rev", "")


def test_evidence_file_fingerprinting():
    data = b"offer letter text"
    info = evidence_timeline.add_evidence_file("LST-FILE", data, "../../offer.txt", "user1", "fake offer")
    assert info["original_name"] == "offer.txt" and len(info["sha256"]) == 64
    assert evidence_timeline.verify_evidence_file("LST-FILE", data)
    assert not evidence_timeline.verify_evidence_file("LST-FILE", b"different")
    with pytest.raises(ValueError):
        evidence_timeline.add_evidence_file("LST-FILE", b"MZ\x90\x00", "virus.exe", "user1")


def test_retention_purge():
    old = _submission(listing="LST-OLD", retention_until=utc_now() - timedelta(days=1))
    keep = _submission(listing="LST-KEEP", retention_until=utc_now() + timedelta(days=30))
    assert repo.purge_expired() >= 1
    assert repo.get_submission(old) is None and repo.get_submission(keep) is not None


def test_audit_log():
    repo.add_audit("unit_test", "tester", "x", {"a": 1})
    assert any(a["action"] == "unit_test" for a in repo.list_audit(50))


def test_review_queue_priority():
    sid = _submission(listing="LST-Q")
    repo.upsert_queue_item(sid, None, 0.7, "near threshold")
    items = repo.queue_items("pending")
    assert any(i["submission_id"] == sid for i in items)
    priority, reason = active_learning.uncertainty_priority(
        {"model_score": 0.5, "threshold": 0.5, "uncertainty": 1.0, "review_reasons": ["x"]})
    assert 0.79 <= priority <= 1.0 and reason == "x"
