"""Routing to the Indian scam-message model: chats and Hindi/Hinglish text, never English job adverts."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.models import message_model
from src.models.predict import ModelManager
from src.services import detection_service

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def fake_msg_model(monkeypatch):
    calls = []

    def score(text):
        calls.append(text)
        return {"raw": 0.9, "threshold": 0.5, "name": "tfidf_logreg", "version": "message-test",
                "test": {"recall": 0.87, "false_alarm_rate": 0.27}}

    monkeypatch.setattr(detection_service, "message_score", score)
    return calls


def test_message_and_hinglish_use_message_model(trained, fake_msg_model):
    out = detection_service.analyze({"description": "Hello, part time job available, reply to know more details"},
                                    "message", "ml", ModelManager(), persist=False)
    assert "msg" in out["components"] and out["decision"]["model_version"] == "message-test"
    hinglish = detection_service.analyze(
        {"description": "Ghar baithe kaam karo, roz paisa milega, abhi apply karo aur jaldi join karo"},
        "job_form", "ml", ModelManager(), persist=False)
    assert "msg" in hinglish["components"]
    assert not any("not validated" in r for r in hinglish["decision"]["review_reasons"])


def test_english_job_ad_and_tamil_keep_job_models(trained, fake_msg_model):
    detection_service.analyze({"description": "We are hiring a Python developer in Pune. Apply on our careers page."},
                              "job_form", "ml", ModelManager(), persist=False)
    detection_service.analyze({"description": "வேலை வாய்ப்பு உள்ளது, உடனே பதிவு செய்யுங்கள் நன்றி"},
                              "message", "ml", ModelManager(), persist=False)
    assert fake_msg_model == []


@pytest.mark.parametrize("button, uses_message_model", [("Check job advert", False), ("Check message", True)])
def test_home_page_routes_by_kind(trained, fake_msg_model, button, uses_message_model):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    at.text_area[0].set_value("We are hiring a Python developer in Pune with three years of experience. "
                              "Apply on our careers page before Friday.")
    next(b for b in at.button if b.label == button).click().run()
    assert not at.exception
    assert ("msg" in at.session_state["home_result"]["components"]) == uses_message_model


def test_covers():
    assert message_model.covers({"Latin": 0.7, "Devanagari (Hindi/Marathi)": 0.3})
    assert not message_model.covers({"Latin": 0.5, "Tamil": 0.5})
