"""Scam route map and shareable receipt shown above a suspicious result."""
import io
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.features.risk_indicators import EVIDENCE_RULES, RULES, match_rules
from src.services.scam_route import RECEIPT_ROWS, STOP_RULES, build_route, receipt_png, receipt_rows

ROOT = Path(__file__).resolve().parents[1]
SCAM = ("You are selected for data entry work. Salary Rs 45,000 per month. No interview needed. Pay registration fee "
        "of Rs 1999 today. Send Aadhaar card on WhatsApp.")


def decision(text, prediction="Fake"):
    return {"prediction": prediction, "risk_score": 88.0, "risk_category": "Critical",
            "indicators": [i.to_dict() for i in match_rules(text)]}


def test_route_stops_at_the_ask_and_later_stops_are_only_next():
    route = build_route(decision("Earn Rs 3000 per day. " + SCAM))
    assert route["current"] == 3
    assert [s["state"] for s in route["stops"]] == ["seen", "seen", "here", "next", "next"]
    assert any("1999" in quote for _, quote in route["stops"][2]["items"])


def test_missing_earlier_stop_is_marked_unseen():
    route = build_route(decision("Pay registration fee of Rs 1999 today."))
    assert [s["state"] for s in route["stops"]][:3] == ["unseen", "unseen", "here"]


def test_no_route_for_genuine_or_weak_only():
    assert build_route(decision(SCAM, "Genuine")) is None
    assert build_route(decision("Data entry job, no experience needed.", "Needs Review")) is None


def test_every_mapped_rule_exists():
    known = {r.rule_id for r in RULES + EVIDENCE_RULES} | {
        "brand_free_email", "brand_domain_mismatch", "email_domain_mismatch", "free_email_contact", "community_report"}
    assert set(STOP_RULES) <= known and {r for ids, *_ in RECEIPT_ROWS for r in ids} <= known


@pytest.mark.parametrize("text, value", [
    (SCAM, "Rs 1999"),
    ("Earn ₹3000 daily. Pay ₹499 registration fee.", "₹499"),
    ("Registration fees 499 bharo", "asked for"),  # no currency: do not guess
    ("Salary Rs 45,000. Registration fee required.", "asked for"),  # the salary is not the fee
    ("Pay a fee and earn $500 per day", "asked for"),
])
def test_receipt_fee_is_never_the_salary(text, value):
    assert dict(receipt_rows(decision(text)))["Fee before joining"] == value


@pytest.mark.parametrize("prediction", ["Fake", "Needs Review"])
def test_receipt_is_a_png(prediction):
    image = Image.open(io.BytesIO(receipt_png(decision(SCAM, prediction))))
    assert image.format == "PNG" and image.width >= 600


def test_only_a_fake_verdict_says_get_off_and_text_is_escaped():
    from src.ui.components import route_html

    html = {p: route_html(d, build_route(d)) for p in ("Fake", "Needs Review")
            for d in [decision("<script>x</script> Pay registration fee now", p)]}
    assert "Get off here" in html["Fake"] and "Get off here" not in html["Needs Review"]
    assert "Not confirmed" in html["Needs Review"] and "<script>" not in html["Fake"]


def test_get_off_needs_an_actual_ask():
    from src.ui.components import route_html

    d = decision("Your interview is on Monday. Please confirm on WhatsApp.", "Fake")
    assert "Get off here" not in route_html(d, build_route(d)) and "Likely scam: stop 2" in route_html(d, build_route(d))


def test_home_shows_route_and_receipt(trained):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    at.text_area[0].set_value(SCAM)
    next(b for b in at.button if b.label == "Check message").click().run()
    assert not at.exception
    assert any("aria-current='step'" in m.value for m in at.markdown)
