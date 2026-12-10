"""Decision engine: turns model scores + transparent indicators into an assessment.

Risk score (0-100) definition (documented, not a probability):
    m  = threshold-anchored model score: the validation-tuned decision threshold maps to 0.5,
         0 -> 0 and 1 -> 1 (piecewise linear).
    r  = indicator score = 1 - prod(1 - w_i) over triggered rules (weak rules capped).
    risk = 100 * (w * m + (1 - w) * r),   w = decision.model_weight_in_risk (default 0.75)

Prediction rules:
    * "Fake" only when the model score >= threshold AND no review condition applies.
      Rule indicators alone can never produce "Fake".
    * "Needs Review" when the score is within ``uncertainty_margin`` of the threshold, the ML and
      DL models disagree, the text is too short, the language is not validated, or strong
      indicators contradict a "genuine" model output.
    * otherwise "Genuine" - which never means guaranteed safe.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

import config
from src.features.risk_indicators import Indicator, indicator_score
from src.utils.metrics_helpers import utc_iso

DISCLAIMER = ("This is an automated risk assessment, not proof of fraud or of legitimacy. Models can be wrong, "
              "especially for content unlike their training data. Verify the employer through official "
              "channels before sharing personal data or paying anything. A low risk score does not "
              "guarantee that an offer is safe.")

ACTIONS = ("Proceed Carefully", "Verify Independently", "Avoid Payment and Verify", "Submit for Review")
PAYMENT_RULES = {"upfront_payment", "crypto_giftcard", "money_mule", "codemixed_payment", "hinglish_payment",
                 "task_scam"}
SENSITIVE_RULES = {"sensitive_info_request", "remote_access", "hinglish_documents"}

VERIFICATION_STEPS = {
    "upfront_payment": "Never pay registration, training or equipment fees to get a job; legitimate employers do not charge candidates.",
    "crypto_giftcard": "Refuse any request to pay or receive money via crypto or gift cards.",
    "money_mule": "Do not cash cheques, forward packages or move money for an employer - this can make you liable.",
    "sensitive_info_request": "Do not share bank, Aadhaar/PAN/SSN or card details before a verified written offer.",
    "remote_access": "Never install remote-access apps or share OTPs at a recruiter's request.",
    "off_platform_contact": "Contact the company through the phone number / e-mail listed on its official website.",
    "free_email_contact": "Check whether the recruiter's e-mail domain matches the company's official domain.",
    "email_domain_mismatch": "Confirm the recruiter's identity with the company's HR department directly.",
    "no_interview": "Be cautious of offers made without any interview or skills assessment.",
    "urgency_pressure": "Take time to verify; pressure to act immediately is a common scam tactic.",
    "unrealistic_pay": "Compare the pay with typical salaries for the role on reputable job portals.",
    "url_shortener": "Expand shortened links with a link-preview tool before opening them.",
    "brand_free_email": "Find the job on the company's own careers site (type the address yourself, don't use the "
                        "link you were sent). If it isn't listed there, it isn't real.",
    "brand_domain_mismatch": "Type the company's official website yourself and check the job and the recruiter's "
                             "e-mail domain there; never log in or upload documents on a look-alike site.",
    "community_report": "Do not pay or share documents. Others already reported this contact as a scam; you can "
                        "also report it at cybercrime.gov.in or by calling 1930.",
    "placeholder_contact": "Ask for the employer's real name, website and official e-mail; a poster with template "
                           "contact details cannot be verified and should not receive your CV or documents.",
}
GENERAL_STEPS = ["Search the company's registration (e.g. MCA / Companies House) and official website.",
                 "Look up the job on the company's own careers page.",
                 "Report suspected scams to the job portal and to cybercrime.gov.in (India) or local authorities."]


@dataclass
class DecisionResult:
    prediction: str
    risk_score: float
    risk_category: str
    recommended_action: str
    model_score: float | None
    calibrated: bool
    threshold: float | None
    indicator_score: float
    uncertainty: float | None
    uncertainty_status: str
    model_agreement: dict
    review_reasons: list[str]
    indicators: list[dict]
    verification_steps: list[str]
    model_version: str
    profile_id: str | None
    mode: str
    notes: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=utc_iso)
    disclaimer: str = DISCLAIMER
    score_label: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def anchor(score: float, threshold: float) -> float:
    threshold = min(max(threshold, 1e-6), 1 - 1e-6)
    if score < threshold:
        return 0.5 * score / threshold
    return 0.5 + 0.5 * (score - threshold) / (1 - threshold)


def risk_category(risk: float, bands: dict) -> str:
    if risk < bands["low"]:
        return "Low"
    if risk < bands["medium"]:
        return "Medium"
    if risk < bands["high"]:
        return "High"
    return "Critical"


def decide(model_score: float | None, threshold: float | None, calibrated: bool, components: dict,
           indicators: list[Indicator], *, n_words: int, language_validated: bool = True,
           model_version: str = "none", profile_id: str | None = None, mode: str = "hybrid",
           notes: list[str] | None = None, settings: dict | None = None) -> DecisionResult:
    settings = settings or config.load_settings()
    dcfg, bands = settings["decision"], settings["risk_bands"]
    notes = list(notes or [])
    r = indicator_score(indicators)
    reasons: list[str] = []
    agreement: dict = {}

    if model_score is None:
        m, uncertainty = None, None
        reasons.append("No trained model available - indicators only.")
        risk = 100 * r
    else:
        t = float(threshold if threshold is not None else dcfg["fallback_threshold"])
        m = anchor(model_score, t)
        risk = 100 * (dcfg["model_weight_in_risk"] * m + (1 - dcfg["model_weight_in_risk"]) * r)
        distance = abs(model_score - t)
        span = t if model_score < t else 1 - t
        uncertainty = float(1 - min(1.0, distance / max(span, 1e-6)))
        if distance < dcfg["uncertainty_margin"]:
            reasons.append(f"Model score {model_score:.2f} is within {dcfg['uncertainty_margin']:.2f} of the "
                           f"decision threshold {t:.2f}.")
        if "ml" in components and "dl" in components:
            ml_c, dl_c = components["ml"], components["dl"]
            ml_side, dl_side = ml_c["raw"] >= ml_c["threshold"], dl_c["raw"] >= dl_c["threshold"]
            gap = abs(anchor(ml_c["raw"], ml_c["threshold"]) - anchor(dl_c["raw"], dl_c["threshold"]))
            agreement = {"ml_score": ml_c["raw"], "dl_score": dl_c["raw"], "agree": bool(ml_side == dl_side),
                         "gap": round(float(gap), 3)}
            if ml_side != dl_side and gap > dcfg["disagreement_threshold"] / 2:
                reasons.append(f"ML and DL models disagree (ML says {'fraud' if ml_side else 'genuine'}, DL says "
                               f"{'fraud' if dl_side else 'genuine'}).")
        strong_high = [i for i in indicators if i.severity == "high" and not i.weak]
        if model_score < t and strong_high:
            reasons.append("High-severity fraud indicators found although the model score is below the threshold: "
                           + ", ".join(sorted({i.rule_id for i in strong_high})) + ".")
    if n_words < dcfg["min_words"]:
        reasons.append(f"Only {n_words} words of content - too little evidence for a reliable assessment.")
    if not language_validated:
        reasons.append("Non-English or code-mixed text: the models are not validated for this language.")

    risk = float(np.clip(risk, 0, 100))
    category = risk_category(risk, bands)
    if reasons:
        prediction = "Needs Review"
    elif model_score is not None and model_score >= float(threshold):
        prediction = "Fake"
    else:
        prediction = "Genuine"

    rule_ids = {i.rule_id for i in indicators}
    # A request for money or ID documents always gets "don't pay" advice, even while a reviewer decides.
    if rule_ids & (PAYMENT_RULES | SENSITIVE_RULES):
        action = "Avoid Payment and Verify"
    elif prediction == "Needs Review":
        action = "Submit for Review"
    elif category in ("High", "Critical"):
        action = "Avoid Payment and Verify"
    elif category == "Medium" or prediction == "Fake":
        action = "Verify Independently"
    else:
        action = "Proceed Carefully"
    steps = [VERIFICATION_STEPS[i] for i in rule_ids if i in VERIFICATION_STEPS] + GENERAL_STEPS

    if uncertainty is None:
        status = "Unknown (no model)"
    elif reasons:
        status = "High"
    elif uncertainty > 0.5:
        status = "Moderate"
    else:
        status = "Low"
    ordered = sorted(indicators, key=lambda i: (i.weak, -i.weight))
    return DecisionResult(
        prediction=prediction, risk_score=round(risk, 1), risk_category=category, recommended_action=action,
        model_score=None if model_score is None else round(float(model_score), 4), calibrated=calibrated,
        threshold=None if threshold is None else round(float(threshold), 4), indicator_score=r,
        uncertainty=None if uncertainty is None else round(uncertainty, 3), uncertainty_status=status,
        model_agreement=agreement, review_reasons=reasons, indicators=[i.to_dict() for i in ordered],
        verification_steps=steps, model_version=model_version, profile_id=profile_id, mode=mode, notes=notes,
        score_label=("Calibrated fraud probability (validated on held-out data)" if calibrated
                     else "Uncalibrated model risk score (not a probability)"))
