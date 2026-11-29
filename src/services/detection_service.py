"""Detection service: orchestrates preprocessing, models, indicators, decision and persistence.

All submitted content (job ads, documents, OCR text, messages) is treated as untrusted
*data*: it is only tokenised, scored and pattern-matched; nothing in it is ever executed
or interpreted as an instruction.
"""
from __future__ import annotations

import re

import numpy as np

import config
from src.data.preprocessing import single_record_frame
from src.database import repository as repo
from src.features.language import analyze_language
from src.features.risk_indicators import Indicator, match_rules, structured_indicators
from src.features.url_features import analyze_domain, extract_urls
from src.models.predict import ModelManager, ModelNotAvailableError
from src.research import case_matching, evidence_timeline
from src.research.active_learning import uncertainty_priority
from src.security.audit import audit
from src.security.privacy import (extract_identifiers, keyed_hash, mask_identifiers, normalize_company,
                                  normalize_domain, redact_for_storage)
from src.services.decision_engine import decide
from src.utils.logging_config import get_logger
from src.utils.metrics_helpers import sha256_text

log = get_logger("detection")

SOURCE_TYPES = ("job_form", "document", "screenshot", "message")
MAX_INPUT_CHARS = 30_000
TEXT_KEYS = ("title", "company_profile", "description", "requirements", "benefits", "contact_details")


def make_listing_id(record: dict) -> str:
    basis = f"{normalize_company(record.get('company_name', ''))}|{(record.get('title') or '').strip().lower()}"
    if basis == "|":
        basis = (record.get("description") or "")[:500].strip().lower()
    return "LST-" + sha256_text(basis)[:12].upper()


def _domain_indicators(report) -> list[Indicator]:
    out = []
    for f in report.findings:
        if f["severity"] in ("low", "medium"):
            out.append(Indicator(f"domain_{sha256_text(f['finding'])[:8]}", "Website / domain", f["severity"],
                                 f["finding"], [report.hostname], weak=f["severity"] == "low", source="domain"))
    return out


def build_record(fields: dict, source_type: str) -> dict:
    record = {k: (str(v)[:MAX_INPUT_CHARS] if isinstance(v, str) else v) for k, v in fields.items()}
    record["source_type"] = source_type
    if record.get("contact_details"):
        record["description"] = f"{record.get('description') or ''}\nContact: {record['contact_details']}"
    if record.get("company_website"):
        record["company_domain"] = normalize_domain(record["company_website"])
    for key in ("has_company_logo", "has_questions", "telecommuting"):
        value = record.get(key)
        record[key] = None if value in (None, "", "Unknown") else int(value in (1, True, "Yes", "1"))
    return record


def analyze(fields: dict, source_type: str = "job_form", mode: str | None = None, manager: ModelManager | None = None,
            actor: str = "anonymous", listing_id: str | None = None, persist: bool = True) -> dict:
    if source_type not in SOURCE_TYPES:
        raise ValueError("Unknown source type")
    settings = config.load_settings()
    mode = mode or settings["hybrid"]["default_mode"]
    manager = manager or ModelManager()
    record = build_record(fields, source_type)
    frame = single_record_frame(record)
    full_text = "\n".join(str(record.get(k) or "") for k in TEXT_KEYS if k != "contact_details")
    n_words = len(full_text.split())
    structured_known = source_type == "job_form" and all(
        record.get(k) is not None for k in ("has_company_logo", "has_questions", "telecommuting"))

    notes, components, score_info = [], {}, None
    try:
        res = manager.score(frame, mode, structured_known)
        score_info = res
        notes.extend(res.notes)
        for key, comp in res.components.items():
            meta = manager.metas[comp["role"]]
            components[key] = {"raw": float(np.asarray(comp["raw"])[0]), "threshold": float(meta.get("threshold", 0.5)),
                               "version": comp["version"], "name": comp["name"], "role": comp["role"],
                               "feature_set": meta.get("feature_set")}
    except ModelNotAvailableError as exc:
        notes.append(str(exc))

    indicators = match_rules(full_text) + structured_indicators(record)
    domain_report = None
    if record.get("company_website"):
        domain_report = analyze_domain(record["company_website"], record.get("company_name"),
                                       lookup=settings.get("domain", {}).get("rdap_lookup", False))
        indicators += _domain_indicators(domain_report)
    url_reports = [analyze_domain(u).to_dict() for u in extract_urls(full_text)[:5]]
    language = analyze_language(full_text)

    decision = decide(
        None if score_info is None else float(score_info.scores[0]),
        None if score_info is None else score_info.threshold,
        bool(score_info and score_info.calibrated), components, indicators, n_words=n_words,
        language_validated=language.validated_for_model,
        model_version=score_info.model_version if score_info else "none",
        profile_id=score_info.profile_id if score_info else None, mode=mode, notes=notes, settings=settings,
    ).to_dict()
    for ind in decision["indicators"]:  # never echo raw e-mails / phone numbers / ID numbers back
        ind["evidence"] = [mask_identifiers(e) for e in ind["evidence"]]
    if language.note:
        decision["notes"].append(language.note)
    result = {"decision": decision, "components": components, "language": language.to_dict(),
              "domain": domain_report.to_dict() if domain_report else None, "urls": url_reports,
              "weights": score_info.weights if score_info else {}, "structured_known": structured_known,
              "source_type": source_type, "n_words": n_words}
    if persist:
        result.update(_persist(record, frame, full_text, decision, components, actor, listing_id, settings))
    return result


def _persist(record, frame, full_text, decision, components, actor, listing_id, settings) -> dict:
    listing_id = listing_id or make_listing_id(record)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", listing_id):
        listing_id = make_listing_id(record)
    content_hash = frame["content_hash"].iloc[0]
    previous = repo.latest_submission_for_listing(listing_id)
    privacy = settings["privacy"]
    company = (record.get("company_name") or "").strip()
    sub_id = repo.create_submission(
        listing_id=listing_id, source_type=record["source_type"],
        title=(record.get("title") or record.get("display_title") or "")[:300] or None,
        company_name_masked=company[:200] or None,
        company_key=keyed_hash(normalize_company(company), "company") if company else None,
        domain_key=keyed_hash(record["company_domain"], "domain") if record.get("company_domain") else None,
        content_hash=content_hash, redacted_text=redact_for_storage(full_text),
        raw_text=full_text if privacy.get("store_raw_text") else None,
        structured={k: record.get(k) for k in ("employment_type", "required_experience", "required_education",
                                               "industry", "function", "has_company_logo", "has_questions",
                                               "telecommuting", "location", "salary_range", "company_domain")},
        submitted_by=actor, retention_until=repo.retention_deadline(privacy["retention_days"]))
    pred_id = repo.add_prediction(
        submission_id=sub_id, profile_id=decision["profile_id"], model_version=decision["model_version"],
        mode=decision["mode"], ml_score=components.get("ml", {}).get("raw"), dl_score=components.get("dl", {}).get("raw"),
        model_score=decision["model_score"], calibrated=decision["calibrated"],
        indicator_score=decision["indicator_score"], risk_score=decision["risk_score"],
        risk_category=decision["risk_category"], prediction=decision["prediction"],
        uncertainty=decision["uncertainty"], review_reasons=decision["review_reasons"],
        indicators=[{k: i[k] for k in ("rule_id", "category", "severity", "weak")} for i in decision["indicators"]],
        details={"threshold": decision["threshold"], "notes": decision["notes"], "components": components,
                 "model_agreement": decision["model_agreement"]})
    evidence_timeline.record_analysis(listing_id, sub_id, content_hash, decision, actor, previous)
    fingerprints = extract_identifiers(full_text, company or None, record.get("company_domain"))
    repo.add_fingerprints(sub_id, fingerprints)
    related = []
    try:
        related = case_matching.find_related(sub_id, redact_for_storage(full_text), fingerprints)
    except Exception as exc:  # matching must never block an analysis
        log.warning("Case matching failed: %s", exc.__class__.__name__)
    priority, reason = uncertainty_priority(decision, components)
    if decision["prediction"] == "Needs Review":
        repo.upsert_queue_item(sub_id, pred_id, priority, reason or "; ".join(decision["review_reasons"]))
    audit("analysis", actor, sub_id, {"source": record["source_type"], "prediction": decision["prediction"],
                                      "risk_category": decision["risk_category"]})
    return {"submission_id": sub_id, "prediction_id": pred_id, "listing_id": listing_id, "related_cases": related}
