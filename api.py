"""FraudShield REST API (FastAPI). Same models and rules as the Streamlit app.

Run:   .venv\\Scripts\\python -m uvicorn api:app --host 127.0.0.1 --port 8000
Docs:  http://127.0.0.1:8000/docs   (try every endpoint in the browser, or import into Postman
       from http://127.0.0.1:8000/openapi.json)
Auth:  if API_KEY is set in .env, send it as the X-API-Key header.
"""
from __future__ import annotations

import hmac
import threading
from typing import Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

import config
from src.database.connection import init_db
from src.documents.ocr import run_ocr, tesseract_status
from src.features.job_link import check_job_link, clean_page_text
from src.features.poster import find_qr_codes, poster_flags
from src.llm import ollama
from src.models.predict import ModelManager
from src.security.file_validation import validate_upload
from src.services.detection_service import analyze
from src.services.report_service import complaint_pdf
from src.social.profile import assess_profile

config.ensure_directories()
init_db()
app = FastAPI(title="FraudShield API", version=config.APP_VERSION,
              description="Recruitment-fraud checks for job adverts, recruiter messages, poster images and "
                          "recruiter social profiles. Results are risk assessments, not proof.")
_lock = threading.Lock()  # one model run at a time: the GPU and the SQLite database are shared
_manager: ModelManager | None = None
_results: dict[str, dict] = {}  # recent full results, so their PDF can be downloaded (memory only)
Mode = Literal["hybrid", "ml", "dl"]


def manager() -> ModelManager:
    global _manager
    if _manager is None:
        _manager = ModelManager()
    return _manager


def api_key(x_api_key: str | None = Header(default=None)) -> None:
    key = config.get_secret("API_KEY")
    if key and not hmac.compare_digest((x_api_key or "").encode(), key.encode()):
        raise HTTPException(401, "Missing or wrong X-API-Key")


class JobIn(BaseModel):
    description: str = Field(min_length=3, max_length=30_000)
    title: str = Field("", max_length=300)
    company_name: str = Field("", max_length=200)
    company_profile: str = Field("", max_length=10_000)
    requirements: str = Field("", max_length=10_000)
    benefits: str = Field("", max_length=10_000)
    contact_details: str = Field("", max_length=1_000)
    company_website: str = Field("", max_length=500)


class MessageIn(BaseModel):
    text: str = Field(min_length=3, max_length=30_000)
    sender: str = Field("", max_length=200)
    channel: str = Field("Other", max_length=40)


class LinkIn(BaseModel):
    url: str = Field("", max_length=2_000)
    page_text: str = Field(min_length=3, max_length=60_000)


class ProfileIn(BaseModel):
    username: str = Field("", max_length=100)
    full_name: str = Field("", max_length=200)
    bio: str = Field("", max_length=2_000)
    link: str = Field("", max_length=500)
    has_profile_pic: bool = True
    private: bool = False
    posts: int = Field(0, ge=0)
    followers: int = Field(0, ge=0)
    following: int = Field(0, ge=0)
    verified: bool = False
    claimed_company: str = Field("", max_length=200)
    account_age_days: int | None = Field(None, ge=0)


def _summary(result: dict) -> dict:
    d = result["decision"]
    if result.get("submission_id"):
        _results[result["submission_id"]] = result
        while len(_results) > 500:
            _results.pop(next(iter(_results)))
    return {"prediction": d["prediction"], "risk_score": d["risk_score"], "risk_category": d["risk_category"],
            "recommended_action": d["recommended_action"], "model_score": d["model_score"],
            "threshold": d["threshold"], "uncertainty": d["uncertainty_status"],
            "review_reasons": d["review_reasons"], "warning_signs": d["indicators"],
            "verification_steps": d["verification_steps"], "website": result.get("domain"),
            "listing_id": result.get("listing_id"), "submission_id": result.get("submission_id"),
            "model_version": d["model_version"], "disclaimer": d["disclaimer"]}


def _run(fields: dict, source: str, mode: str, save: bool) -> dict:
    with _lock:
        return _summary(analyze(fields, source, mode, manager(), actor="api", persist=save))


@app.get("/health")
def health():
    status = manager().status()
    return {"status": "ok", "version": config.APP_VERSION, "models": status,
            "ocr": tesseract_status().get("available", False), "local_llm": ollama.status()["available"]}


@app.post("/v1/job", dependencies=[Depends(api_key)])
def check_job(job: JobIn, mode: Mode = "hybrid", save: bool = True):
    """Check a job advert. `save=false` scores without storing anything."""
    return _run(job.model_dump(), "job_form", mode, save)


@app.post("/v1/message", dependencies=[Depends(api_key)])
def check_message(msg: MessageIn, mode: Mode = "hybrid", save: bool = True):
    """Check a recruiter e-mail / WhatsApp / Telegram / SMS message."""
    return _run({"description": msg.text, "company_name": msg.sender,
                 "display_title": f"{msg.channel} recruitment message"}, "message", mode, save)


@app.post("/v1/link", dependencies=[Depends(api_key)])
def check_link(page: LinkIn, mode: Mode = "hybrid", save: bool = True):
    """Check a job page (used by the browser extension): is the link a real portal, then the job text itself.
    The page text is what the user's own browser shows; nothing is fetched by the server."""
    link = check_job_link(page.url) if page.url.strip() else None
    text = clean_page_text(page.page_text)
    if len(text.split()) < 15:
        raise HTTPException(422, "Too little job text on this page (open the job's own page and try again)")
    body = text + (f"\nJob link: {link['url']}" if link and link["valid"] else "")
    title = f"{link['portal']} job" if link and link["portal"] else "Job from a link"
    return _run({"description": body, "display_title": title}, "job_form", mode, save) | {"link": link}


@app.post("/v1/poster", dependencies=[Depends(api_key)])
def check_poster(image: UploadFile = File(...), mode: Mode = "hybrid", save: bool = True,
                 use_llm: bool = Query(False, description="Also ask the local vision LLM (slow)")):
    """Check a job-poster image: OCR (and optionally the local vision LLM), QR codes, poster rules, models."""
    data = image.file.read(config.load_settings()["uploads"]["max_file_mb"] * 1024 * 1024 + 1)
    check = validate_upload(data, image.filename or "poster.png", allowed_kinds={"image"})
    if not check.ok:
        raise HTTPException(400, check.error)
    text, llm = "", None
    if tesseract_status()["available"]:
        ocr = run_ocr(data, "eng")
        text = ocr.text if ocr.success else ""
    if use_llm and ollama.status()["available"]:
        llm = ollama.read_poster(data)
        if len(llm.get("transcription", "")) > len(text):
            text = llm["transcription"]
    if len(text.split()) < 3:
        raise HTTPException(422, "Could not read text from the image (install Tesseract or use use_llm=true)")
    qrs = find_qr_codes(data)
    body = text + "".join(f"\nQR link: {q}" for q in qrs)
    out = _run({"description": body, "display_title": "Job poster"}, "screenshot", mode, save)
    return out | {"text_read": text, "qr_codes": qrs, "poster_warning_signs": poster_flags(body), "llm_opinion": llm}


@app.post("/v1/profile", dependencies=[Depends(api_key)])
def check_profile(p: ProfileIn):
    """Check a recruiter's social-media profile (fields as shown on the profile; nothing is scraped)."""
    return assess_profile(p.username, p.full_name, p.bio, p.link, p.has_profile_pic, p.private, p.posts, p.followers,
                          p.following, p.verified, p.claimed_company, p.account_age_days)


@app.get("/v1/report/{submission_id}.pdf", dependencies=[Depends(api_key)])
def report_pdf(submission_id: str):
    """Complaint report PDF for a check made through this API since it started."""
    result = _results.get(submission_id)
    if result is None:
        raise HTTPException(404, "Unknown submission (reports are kept in memory for checks made via the API)")
    return Response(complaint_pdf(result), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="fraud-check-{submission_id}.pdf"'})
