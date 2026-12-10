"""Community reports: a contact reported as a scam warns the next person who checks it."""
from src.models.predict import ModelManager
from src.research.evidence_timeline import add_report
from src.security.privacy import UPI_RE, mask_identifiers
from src.services.detection_service import analyze


def _ids(out):
    return {i["rule_id"] for i in out["decision"]["indicators"]}


def test_reported_upi_and_phone_warn_next_check(trained):
    first = analyze({"description": "Part time job, earn daily. Pay fee to UPI jobhelp.desk@ybl or call 9123456780."},
                    "message", "ml", ModelManager(), actor="pytest")
    assert "community_report" not in _ids(first)
    add_report(first["listing_id"], "pytest", "user_scam_report", "They asked me to pay", submission_id=first["submission_id"])

    other = analyze({"description": "New data entry work from home. WhatsApp 91234 56780 for details."},
                    "message", "ml", ModelManager(), actor="pytest")
    ind = next(i for i in other["decision"]["indicators"] if i["rule_id"] == "community_report")
    assert ind["severity"] == "high" and "phone number" in ind["description"]
    assert "9123456780" not in " ".join(ind["evidence"])  # masked, never echoed in full

    unrelated = analyze({"description": "Data entry work from home. WhatsApp 9000011111 for details."},
                        "message", "ml", ModelManager(), actor="pytest")
    assert "community_report" not in _ids(unrelated)


def test_upi_ids_are_found_and_masked():
    text = "Pay to priya.hr@ybl, mail hr@gmail.com, or a.b@okhdfcbank."
    assert UPI_RE.findall(text) == ["priya.hr@ybl", "a.b@okhdfcbank"]
    assert "priya.hr@ybl" not in mask_identifiers(text)
