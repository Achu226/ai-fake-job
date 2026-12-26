"""Marked scam words, ready-made messages and the My checks page."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.features.risk_indicators import match_rules, rule_spans
from src.services.ready_messages import friend_warning, recruiter_questions
from src.services.scam_route import build_route
from src.ui.components import marked_html

ROOT = Path(__file__).resolve().parents[1]
SCAM = ("No interview needed. Pay registration fee of Rs 1999 to HR Priya on WhatsApp +91 98765 43210. "
        "Send Aadhaar card today.")


def decision(text, prediction):
    return {"prediction": prediction, "indicators": [i.to_dict() for i in match_rules(text)]}


def test_spans_mark_the_exact_words():
    marked = {SCAM[a:b]: severity for a, b, severity in rule_spans(SCAM)}
    assert marked["No interview"] == "medium" and marked["registration fee"] == "high"
    assert rule_spans("We are hiring a backend developer in Pune.") == []
    assert rule_spans("Data entry job, no experience needed") == []  # weak signs are not marked


def test_spans_never_overlap():
    spans = rule_spans("Pay a registration fee now. Send bank account number")
    assert spans and all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def test_marked_text_is_escaped_and_has_no_line_breaks():
    html = marked_html("<b>x</b>\n\nPay registration fee")
    assert "<b>x" not in html and "\n" not in html and "<mark class='high'>registration fee</mark>" in html


def test_odd_line_breaks_cannot_end_the_html_block():
    """A blank line would hand the rest to the Markdown parser, which could load an image from the message."""
    for gap in ("\r\r", "\r\n\r\n", "\n\n", "\u2028\u2028"):
        text = f"Pay registration fee{gap}![x](https://example.com/a.png)"
        assert len(marked_html(text).splitlines()) == 1
        assert all(len(e.splitlines()) == 1 for i in match_rules(text) for e in i.evidence)


def test_friend_warning_has_no_personal_data():
    d = decision(SCAM, "Fake")
    text = friend_warning(d, build_route(d))
    assert "looks like a scam" in text and "pay a fee first" in text
    assert not any(s in text for s in ("Priya", "98765", "43210", "1999"))
    d = decision(SCAM, "Needs Review")
    assert "not confirmed" in friend_warning(d, build_route(d))


def test_questions_follow_the_signs_and_never_for_a_fake():
    assert recruiter_questions(decision(SCAM, "Fake")) is None
    text = recruiter_questions(decision(SCAM, "Needs Review"))
    assert "interview" in text and "fee" in text and "official e-mail" in text
    plain = recruiter_questions(decision("We are hiring a developer.", "Genuine"))
    assert "official e-mail" in plain and "fee" not in plain


def test_my_checks_lists_searches_and_hides_contacts(trained):
    from src.services.detection_service import analyze

    analyze({"description": SCAM + " zebracorp", "display_title": "Quick check"}, "message", "ml", actor="pytest")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    at.switch_page("pages/17_My_Checks.py").run()
    at.text_input(key="checks_search").set_value("zebracorp").run()
    assert not at.exception and len(at.dataframe[0].value) == 1
    page = " ".join(m.value for m in at.markdown)
    assert "zebracorp" in page and "98765" not in page
    at.text_input(key="checks_search").set_value("nothing-like-this").run()
    assert not at.exception and not at.dataframe
