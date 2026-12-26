"""Ready-made texts built from a decision: a warning for friends and safe questions for the recruiter.

Only fixed wording is used, never the checked text, so neither message can leak a name, contact or amount.
"""
from __future__ import annotations

QUESTIONS = (  # (rules, question)
    (("no_interview",), "When is the interview, and can it be a video call with the hiring manager?"),
    (("upfront_payment", "hinglish_payment", "codemixed_payment", "crypto_giftcard", "task_scam"),
     "I do not pay a fee or deposit for a job. Can we continue without any payment?"),
    (("sensitive_info_request", "hinglish_documents"),
     "I share ID and bank details only after a signed offer letter. Can you send that first?"),
    (("unrealistic_pay", "hinglish_easy_money", "mlm_recruitment"),
     "What exactly is the daily work, and how is the pay worked out?"),
    (("urgency_pressure", "hinglish_urgency"), "I need two days to check the offer. Is that fine?"),
)


def friend_warning(decision: dict, route: dict) -> str:
    """Short text for WhatsApp, most serious signs first."""
    signs = [label[0].lower() + label[1:] for stop in reversed(route["stops"]) for label, _ in stop["items"]]
    verdict = "looks like a scam" if decision["prediction"] == "Fake" else "may be a scam (not confirmed)"
    return (f"Careful: I checked a job offer and it {verdict}.\nWarning signs: {', '.join(signs[:5])}.\n"
            "Never pay to get a job, and do not send ID or bank details to a stranger. Lost money in India? Call 1930.\n"
            "(Automated check by FraudShield, not proof.)")


def recruiter_questions(decision: dict) -> str | None:
    """Polite reply that a real recruiter can answer easily. None for a Fake result: better not to reply at all."""
    if decision["prediction"] == "Fake":
        return None
    found = {i["rule_id"] for i in decision["indicators"]}
    asks = ["Please send the offer from your company's official e-mail address.",
            "Where is this job listed on the company's own careers page?"]
    asks += [question for rules, question in QUESTIONS if found & set(rules)]
    return ("Hello, thank you for the offer. Before I go ahead, please help me with a few details:\n"
            + "\n".join(f"{n}. {ask}" for n, ask in enumerate(asks, 1)) + "\nThank you.")
