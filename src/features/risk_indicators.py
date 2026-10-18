"""Transparent, rule-based recruitment-fraud risk indicators.

Each rule is a documented regular-expression or structured check with a severity.
Rules provide *evidence* (matched phrases) for explanations; they are heuristics,
not proof. Rules flagged ``weak`` (missing logo, unfamiliar domain, formatting,
grammar-like signals) can never by themselves push a case to "Fake" or "Needs Review".
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

SEVERITY_WEIGHTS = {"high": 0.35, "medium": 0.18, "low": 0.07}

FREE_EMAIL_DOMAINS = {"gmail.com", "yahoo.com", "yahoo.co.in", "hotmail.com", "outlook.com",
                      "live.com", "aol.com", "rediffmail.com", "ymail.com", "protonmail.com",
                      "icloud.com", "mail.com", "gmx.com", "zoho.com"}


@dataclass(frozen=True)
class Rule:
    rule_id: str
    category: str
    severity: str
    description: str
    patterns: tuple[str, ...]
    weak: bool = False
    experimental: bool = False


RULES: tuple[Rule, ...] = (
    Rule("upfront_payment", "Payment request", "high",
         "Asks the candidate to pay a fee or deposit (registration, training, kit, visa, etc.).",
         (r"\b(registration|training|processing|application|security|joining|onboarding|interview|"
          r"verification|kit|uniform|visa|refundable|placement|certificate)\s+(fee|fees|charge|charges|"
          r"deposit|amount)\b",
          r"\bpay\s+(a\s+|the\s+)?(small\s+|one[- ]time\s+|nominal\s+)?(fee|deposit|amount|charge)",
          r"\b(deposit|send|transfer|remit)\s+(rs\.?|inr|usd|\$|₹|money|the\s+amount)",
          r"\bfee\s+(is\s+)?(refundable|required|payable)\b")),
    Rule("sensitive_info_request", "Personal data request", "high",
         "Requests bank, identity or card details that legitimate employers collect only after a "
         "verified hiring process.",
         (r"\b(bank\s+(account|details|login)|account\s+number|routing\s+number|ifsc)\b",
          r"\b(social\s+security(\s+number)?|ssn|aadhaa?r(\s+card)?|pan\s+card|passport\s+(copy|number))\b",
          r"\b(credit|debit)\s+card\b", r"\b(otp|one[- ]time\s+password|cvv|pin\s+number)\b")),
    Rule("money_mule", "Money handling", "high",
         "Describes cashing cheques, forwarding packages or receiving money for others (common mule "
         "or reshipping scams).",
         (r"\b(cash|deposit)\s+(a\s+|the\s+)?(check|cheque)s?\b", r"\breship(ping|ment)?\b",
          r"\bpackage\s+(forwarding|handling|inspector)\b",
          r"\b(receive|process)\s+(payments?|funds|money)\s+(on\s+behalf|for\s+(our|the)\s+(company|clients?))",
          r"\b(payment|financial)\s+(processing\s+)?agent\b", r"\bmoney\s+transfer\s+agent\b")),
    Rule("crypto_giftcard", "Payment request", "high",
         "Mentions crypto wallets or gift cards as a payment channel.",
         (r"\b(bitcoin|btc|usdt|crypto(currency)?\s+wallet|gift\s*cards?|itunes\s+cards?|google\s+play\s+cards?)\b",)),
    Rule("remote_access", "Device / account takeover", "high",
         "Asks to install remote-access software or share a screen/OTP.",
         (r"\b(anydesk|teamviewer|quick\s*support|rustdesk)\b",)),
    Rule("off_platform_contact", "Contact channel", "medium",
         "Moves the conversation to personal messaging apps instead of company channels.",
         (r"\b(whats\s?app|telegram|signal\s+app|wechat|google\s+hangouts?|hangouts|kik)\b",
          r"\b(text|message|msg|ping)\s+(me|us)\s+(on|at|via)\b")),
    Rule("unrealistic_pay", "Compensation", "medium",
         "Promises high or guaranteed earnings for little effort or experience.",
         (r"\bearn\s+(up\s+to\s+)?(\$|₹|rs\.?|usd|inr)?\s?\d[\d,]*(k)?\s*(\+\s*)?(per|a|/|every)\s*"
          r"(day|week|hour|daily|weekly)\b",
          r"\b(easy|quick|fast)\s+(money|cash|income)\b", r"\bguaranteed\s+(income|earnings|salary|pay)\b",
          r"\b(make|earn)\s+money\s+(from|at)\s+home\b", r"\bunlimited\s+(earning|income)s?\b",
          r"\bweekly\s+pay(out)?\s+of\b")),
    Rule("no_experience_high_pay", "Compensation", "low",
         "States no experience or qualification is required (weak on its own).",
         (r"\bno\s+(prior\s+)?(experience|qualification|skills?)\s+(needed|required|necessary)\b",),
         weak=True),
    Rule("urgency_pressure", "Pressure tactics", "medium",
         "Creates urgency or scarcity to rush the candidate.",
         (r"\b(urgent(ly)?\s+(hiring|required|requirement|need)|immediate\s+(joining|start|hiring))\b",
          r"\blimited\s+(slots?|seats?|positions?|vacancies)\b", r"\b(act|apply|reply)\s+(now|immediately|today)\b",
          r"\bwithin\s+(24|48)\s+hours\b", r"\boffer\s+(expires|valid\s+only)\b")),
    Rule("no_interview", "Hiring process", "medium",
         "Offers a job without an interview or with instant selection.",
         (r"\bno\s+interview\b", r"\b(hired|selected)\s+(immediately|instantly|on\s+the\s+spot)\b",
          r"\binstant\s+(hiring|selection|offer|joining)\b", r"\b100\s?%\s+(job\s+)?(guarantee|placement)\b",
          r"\bjob\s+guarantee(d)?\b")),
    Rule("mlm_recruitment", "Business model", "medium",
         "Pyramid / multi-level marketing language (recruit others, downline, commission only).",
         (r"\b(recruit|refer)\s+(others|friends|people)\s+(to\s+)?(earn|and\s+earn)\b", r"\bdownline\b",
          r"\bcommission[- ]only\b", r"\bbe\s+your\s+own\s+boss\b", r"\bbuild\s+your\s+(own\s+)?team\b")),
    Rule("home_typing_job", "Job type", "low",
         "Generic data-entry / typing / form-filling work-from-home offer (weak on its own).",
         (r"\b(data\s+entry|typing|form\s+filling|copy\s+paste|captcha\s+(entry|typing)|sms\s+sending)\s+"
          r"(job|work)s?\b", r"\bwork\s+from\s+home\b.{0,40}\b(earn|income|pay)\b"), weak=True),
    Rule("url_shortener", "Links", "medium",
         "Uses URL shorteners that hide the real destination.",
         (r"\b(bit\.ly|tinyurl\.com|goo\.gl|t\.co|ow\.ly|is\.gd|cutt\.ly|rb\.gy|shorturl\.at)/\S+",)),
    Rule("excessive_formatting", "Writing style", "low",
         "Excessive exclamation marks or capitalised shouting (weak on its own).",
         (r"!{3,}", r"(?-i:\b[A-Z]{5,}(?:\s+[A-Z]{4,}){2,}\b)"), weak=True),
    # Experimental code-mixed indicators (romanised Tamil / Hindi and native script). These are
    # NOT validated on labeled data and are marked experimental in the UI.
    Rule("codemixed_payment", "Payment request (code-mixed, experimental)", "medium",
         "Romanised Tamil/Hindi or native-script phrases about paying fees or advances.",
         (r"\b(fees?|panam|paisa|paise|amount|advance)\s+(kattanum|kattunga|anuppunga|anupunga|bhejo|"
          r"bhejiye|jama\s+kar(o|e|ein)|dena\s+hoga|pay\s+pannunga)\b",
          r"(பதிவு\s*கட்டணம்|முன்பணம்|கட்டணம்\s*செலுத்த|பணம்\s*அனுப்ப)",
          r"(पंजीकरण\s*शुल्क|शुल्क\s*जमा|पैसे\s*भेज|एडवांस\s*भुगतान)"), experimental=True),
)

def _compile(pattern: str) -> tuple[re.Pattern, bool]:
    """Patterns are matched against lower-cased text (much faster than re.IGNORECASE);
    patterns wrapped in ``(?-i:...)`` are case-sensitive and run on the original text."""
    if pattern.startswith("(?-i:"):
        return re.compile(pattern[5:-1]), True
    return re.compile(pattern), False


_COMPILED = {rule.rule_id: [_compile(p) for p in rule.patterns] for rule in RULES}
_EMAIL = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")


@dataclass
class Indicator:
    rule_id: str
    category: str
    severity: str
    description: str
    evidence: list[str] = field(default_factory=list)
    weak: bool = False
    experimental: bool = False
    source: str = "rule"

    @property
    def weight(self) -> float:
        return SEVERITY_WEIGHTS[self.severity]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["weight"] = self.weight
        return data


def _snippet(text: str, start: int, end: int, width: int = 45) -> str:
    lo, hi = max(0, start - width), min(len(text), end + width)
    snippet = text[lo:hi].replace("\n", " ")
    return ("…" if lo > 0 else "") + snippet.strip() + ("…" if hi < len(text) else "")


def match_rules(text: str, max_evidence: int = 3) -> list[Indicator]:
    """Apply all text rules; returns indicators with up to ``max_evidence`` snippets each."""
    text = text or ""
    lowered = text.lower()
    display = text if len(lowered) == len(text) else lowered
    found: list[Indicator] = []
    for rule in RULES:
        evidence: list[str] = []
        for pattern, case_sensitive in _COMPILED[rule.rule_id]:
            for m in pattern.finditer(text if case_sensitive else lowered):
                evidence.append(_snippet(text if case_sensitive else display, m.start(), m.end()))
                if len(evidence) >= max_evidence:
                    break
            if len(evidence) >= max_evidence:
                break
        if evidence:
            found.append(Indicator(rule.rule_id, rule.category, rule.severity, rule.description,
                                   evidence, rule.weak, rule.experimental))
    return found


def rule_counts(text: str) -> dict[str, int]:
    """Count of pattern hits per rule (used as engineered features by tree models)."""
    text = text or ""
    lowered = text.lower()
    return {rule.rule_id: sum(sum(1 for _ in p.finditer(text if cs else lowered)) for p, cs in _COMPILED[rule.rule_id])
            for rule in RULES}


def email_domains(text: str) -> list[str]:
    return sorted({m.group(1).lower() for m in _EMAIL.finditer(text or "")})


def structured_indicators(record: dict) -> list[Indicator]:
    """Indicators about missing or inconsistent information in structured fields."""
    out: list[Indicator] = []

    def _blank(key: str) -> bool:
        value = record.get(key)
        return value is None or str(value).strip() in ("", "nan", "None")

    description = str(record.get("description") or "")
    n_words = len(description.split())
    if 0 < n_words < 40 and not _blank("description"):
        out.append(Indicator("short_description", "Missing information", "low",
                             "Job description is very short and vague.", [f"{n_words} words"], weak=True))
    if _blank("company_profile") and record.get("source_type", "job_form") == "job_form":
        out.append(Indicator("missing_company_profile", "Missing information", "low",
                             "No company profile was provided.", [], weak=True))
    if record.get("has_company_logo") == 0:
        out.append(Indicator("missing_logo", "Missing information", "low",
                             "Listing reported as having no company logo (weak signal only).", [], weak=True))
    text_blob = " ".join(str(record.get(k) or "") for k in
                         ("description", "company_profile", "requirements", "benefits", "contact_details"))
    domains = email_domains(text_blob)
    free = [d for d in domains if d in FREE_EMAIL_DOMAINS]
    if free:
        out.append(Indicator("free_email_contact", "Contact channel", "low",
                             "Recruiter uses a free personal e-mail provider rather than a company domain.",
                             [f"domain: {d}" for d in free]))
    website_domain = str(record.get("company_domain") or "").lower().removeprefix("www.")
    corporate = [d for d in domains if d not in FREE_EMAIL_DOMAINS]
    if website_domain and corporate and all(not d.endswith(website_domain) for d in corporate):
        out.append(Indicator("email_domain_mismatch", "Inconsistent information", "medium",
                             "Contact e-mail domain differs from the stated company website domain.",
                             [f"website: {website_domain}", *[f"e-mail domain: {d}" for d in corporate]]))
    return out


def indicator_score(indicators: list[Indicator]) -> float:
    """Combine indicator weights as 1 - prod(1 - w). Weak indicators are capped at 0.15 total."""
    strong = [i.weight for i in indicators if not i.weak]
    weak_total = min(0.15, sum(i.weight for i in indicators if i.weak))
    remaining = 1.0
    for w in strong:
        remaining *= 1 - w
    remaining *= 1 - weak_total
    return round(1 - remaining, 4)


def describe_rules() -> list[dict]:
    return [{"rule_id": r.rule_id, "category": r.category, "severity": r.severity,
             "description": r.description, "weak": r.weak, "experimental": r.experimental,
             "patterns": len(r.patterns)} for r in RULES]
