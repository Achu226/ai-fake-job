"""REST API: request validation, auth, and end-to-end checks against the trained test models."""
import io

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(trained, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    import api

    return TestClient(api.app)


SCAM = ("Urgent hiring! Earn $500 per day from home. Pay a registration fee on WhatsApp now. "
        "No interview needed, send bank account details for salary processing today.")


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and "models" in body


def test_job_check_and_pdf(client):
    r = client.post("/v1/job", json={"description": SCAM, "title": "Data entry"})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in ("Fake", "Needs Review", "Genuine") and 0 <= body["risk_score"] <= 100
    assert any(s["rule_id"] == "upfront_payment" for s in body["warning_signs"])
    pdf = client.get(f"/v1/report/{body['submission_id']}.pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")


def test_message_without_saving(client):
    body = client.post("/v1/message?save=false", json={"text": SCAM, "channel": "WhatsApp"}).json()
    assert body["submission_id"] is None


def test_validation_rejects_empty_text(client):
    assert client.post("/v1/job", json={"description": ""}).status_code == 422


def test_poster_rejects_non_image(client):
    files = {"image": ("x.png", io.BytesIO(b"not an image"), "image/png")}
    assert client.post("/v1/poster", files=files).status_code == 400


def test_profile(client):
    body = client.post("/v1/profile", json={"username": "hr.jobs2024", "bio": "DM for job details. Earn daily",
                                            "followers": 120, "following": 1500}).json()
    assert body["verdict"] in ("Fake", "Needs Review", "Genuine") and body["flags"]


def test_api_key_enforced(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret-test-key")
    assert client.post("/v1/message", json={"text": SCAM}).status_code == 401
    ok = client.post("/v1/message?save=false", json={"text": SCAM}, headers={"X-API-Key": "secret-test-key"})
    assert ok.status_code == 200


def test_link_endpoint_for_browser_extension(client):
    page = "\n".join(["Sign in", "Data Entry Executive", "About the job", SCAM, "Similar jobs", "Pay fee job"])
    body = client.post("/v1/link?save=false", json={"url": "https://www.linkedln.com/jobs/view/123456789",
                                                    "page_text": page}).json()
    assert body["link"]["status"] == "lookalike"
    assert any(s["rule_id"] == "upfront_payment" for s in body["warning_signs"])
    short = client.post("/v1/link?save=false", json={"url": "", "page_text": "Sign in Easy Apply Save"})
    assert short.status_code == 422
