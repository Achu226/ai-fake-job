import logging

from src.database import repository as repo
from src.research.case_matching import find_related, similar_texts
from src.security import privacy
from src.utils.logging_config import RedactingFilter


def test_masking():
    text = "Mail john.doe@gmail.com or call +91 98765 43210. Aadhaar 1234 5678 9012, PAN ABCDE1234F."
    masked = privacy.mask_identifiers(text)
    assert "john.doe" not in masked and "j***@gmail.com" in masked
    assert "98765" not in masked and "[AADHAAR]" in masked and "[PAN]" in masked


def test_redaction_for_storage_keeps_domain_only():
    out = privacy.redact_for_storage("Write to hr@fakejobs.xyz, phone 555-123-4567")
    assert out.startswith("Write to [EMAIL@fakejobs.xyz]") and "[PHONE]" in out and "555" not in out


def test_keyed_hash_is_deterministic_and_keyed(monkeypatch):
    a = privacy.keyed_hash("x@y.com", "email")
    assert a == privacy.keyed_hash("x@y.com", "email") and a != privacy.keyed_hash("x@y.com", "phone")
    monkeypatch.setenv("PRIVACY_HASH_KEY", "another-key")
    assert privacy.keyed_hash("x@y.com", "email") != a


def test_normalisation():
    assert privacy.normalize_email("J.O.H.N+jobs@GoogleMail.com") == "john@gmail.com"
    assert privacy.normalize_phone("+91 (987) 654-3210") == "9876543210"
    assert privacy.normalize_domain("https://WWW.Example.co.in/careers") == "example.co.in"
    assert privacy.normalize_company("Acme Technologies Pvt. Ltd.") == "acme"


def test_extract_identifiers_no_raw_values():
    items = privacy.extract_identifiers("Contact hr.team@gmail.com, +1 555 123 4567, see https://bit.ly/x", "Acme Inc")
    kinds = {i["kind"] for i in items}
    assert {"email", "phone", "domain", "company"} <= kinds
    for i in items:
        assert len(i["keyed_hash"]) == 64
        assert "hr.team" not in (i["masked_value"] or "")


def test_case_matching_exact_and_similarity():
    text = "Earn 500 per day typing at home. Pay a registration fee via WhatsApp to hr.scam@gmail.com"
    fps = privacy.extract_identifiers(text, "Scam Corp")
    a = repo.create_submission(listing_id="LST-CM1", source_type="message", title="A", content_hash="c1",
                               redacted_text=privacy.redact_for_storage(text))
    repo.add_fingerprints(a, fps)
    b = repo.create_submission(listing_id="LST-CM2", source_type="message", title="B", content_hash="c2",
                               redacted_text=privacy.redact_for_storage(text + " Limited slots."))
    repo.add_fingerprints(b, fps)
    matches = find_related(b, privacy.redact_for_storage(text), fps, persist=True)
    top = next(m for m in matches if m["matched_submission_id"] == a)
    assert "keyed_hash" in top["methods"] and "text_similarity" in top["methods"]
    assert top["confidence"] == "High"
    assert any("keyed-hash" in r for r in top["reasons"])
    assert repo.related_matches(b)


def test_similarity_ignores_unrelated():
    corpus = [{"id": "1", "redacted_text": "Senior accountant needed for audit and tax work in London."}]
    assert similar_texts("Remote crypto trading assistant, earn bitcoin daily", corpus) == []


def test_log_redaction():
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "user mail a.b@c.com phone +1 555 123 4567", (), None)
    RedactingFilter().filter(record)
    assert "a.b@c.com" not in record.getMessage() and "[EMAIL]" in record.getMessage()
