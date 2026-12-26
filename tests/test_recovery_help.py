"""'I already paid' help shown under a suspicious result."""
import pytest
from streamlit.testing.v1 import AppTest

from src.services.recovery_help import help_steps


def titles(**kw):
    return [t for t, _ in help_steps(**kw)]


def test_nothing_ticked_shows_no_steps():
    assert help_steps() == []


def test_most_urgent_step_comes_first():
    assert titles(paid=True)[0] == "Call 1930 now"
    assert titles(paid=True, access=True)[:2] == ["Cut off their access", "Call 1930 now"]
    assert "Call 1930 now" not in titles(shared=True)


def test_every_case_calls_the_bank_once_and_warns_about_second_scam():
    for kw in ({"paid": True}, {"shared": True}, {"access": True}, {"paid": True, "shared": True, "access": True}):
        assert titles(**kw).count("Call your bank") == 1
        assert {"Keep the proof", "Pay nothing more"} <= set(titles(**kw))


def test_aadhaar_step_only_when_details_were_shared():
    assert any("1947" in text for _, text in help_steps(shared=True))
    assert not any("1947" in text for _, text in help_steps(paid=True))


def _page(prediction):
    from src.services.detection_service import analyze
    from src.ui.components import render_result

    result = analyze({"description": "Pay registration fee of Rs 1999 today to get the data entry job"}, "message",
                     "ml", persist=False)
    result["decision"]["prediction"] = prediction
    render_result(result)


@pytest.mark.parametrize("prediction, shown", [("Fake", True), ("Needs Review", True), ("Genuine", False)])
def test_help_is_shown_only_on_suspicious_results(trained, prediction, shown):
    at = AppTest.from_function(_page, args=(prediction,), default_timeout=120).run()
    assert not at.exception
    paid = [c for c in at.checkbox if c.label == "I paid money"]
    assert bool(paid) == shown
    if shown:
        assert not any("Call 1930 now" in m.value for m in at.markdown)
        paid[0].check().run()
        assert not at.exception and any("Call 1930 now" in m.value for m in at.markdown)
