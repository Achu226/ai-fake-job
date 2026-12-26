"""Transparent, rule-based recruitment-fraud risk indicators.

Each rule is a documented regular-expression or structured check with a severity.
Rules provide *evidence* (matched phrases) for explanations; they are heuristics,
not proof. Rules flagged ``weak`` (missing logo, unfamiliar domain, formatting,
grammar-like signals) can never by themselves push a case to "Fake" or "Needs Review".
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from itertools import groupby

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

# Evidence-only rules: shown and used by the decision engine, but NOT model features (RULES feeds
# structured_features, so adding there would change the trained RF/XGBoost input shape).
EVIDENCE_RULES: tuple[Rule, ...] = (
    Rule("placeholder_contact", "Unverifiable contact", "high",
         "Contact details are design-template placeholders (e.g. +123-456-7890, reallygreatsite.com): there is "
         "no real phone, e-mail or website to reach or verify this employer.",
         (r"\+?\(?\b123\)?[\s.-]*456[\s.-]*7890\b", r"\b000[\s.-]*000[\s.-]*0000\b",
          r"\breallygreatsite\b", r"\b(your|my)(company|website|site|domain|business)\.(com|in|net|org)\b",
          r"\b[\w.]+@(example|yourcompany|yourdomain|yourwebsite)\.(com|in|net|org)\b",
          r"\b123\s+anywhere\s+st\b", r"\blorem\s+ipsum\b", r"\b(your\s+)?company\s+name\s+here\b")),
    Rule("task_scam", "Task / commission scam", "high",
         "Paid 'tasks' such as liking videos, rating hotels or reviewing products: the classic Telegram task scam "
         "that pays small amounts first, then asks you to 'invest' in prepaid tasks.",
         (r"\b(prepaid|merchant|vip|premium|combo)\s+tasks?\b", r"\btelegram\s+tasks?\b",
          r"\b(like|subscribe(\s+to)?|rate|review|follow)\s+(youtube\s+|google\s+|instagram\s+)?(videos?|channels?|"
          r"hotels?|products?|restaurants?|posts?|pages?|maps?)\b.{0,80}?\b(earn|paid|commission|kamaye|kamao|"
          r"kamaiye|income|₹|rs\.?|inr)",
          r"\b(videos?|hotels?|products?|posts?|channels?|reels?)\s+(like|rate|review|subscribe|follow)\s+"
          r"(kar\w*|do|dena)\b",  # Hinglish word order: "videos like karne hai"
          r"\b(har|per|each)\s+task\s+(pe|par|ke|ka|par\s+)?\s*(commission|paise|payment|₹|rs)",
          r"(वीडियो|होटल)\s*(लाइक|रेटिंग|रिव्यू).{0,60}?(कमाएं|कमाइए|कमाओ)")),
    # Hindi (Devanagari) and romanised Hinglish versions of the strongest English rules. No \b around Devanagari:
    # its vowel signs are not word characters in Python's re, so \b would fire inside words.
    Rule("hinglish_payment", "Payment request (Hindi / Hinglish)", "high",
         "Asks you to pay a registration, joining or security fee before the job starts (Hindi / Hinglish).",
         (r"\b(registration|joining|security|training|processing|form|kit|id\s+card|verification)\s+"
          r"(fees?|charges?|amount|deposit|money)\s+(?:(?:₹|rs\.?|inr)?\s*[\d,]+\s*(?:rupaye|rupees|rs)?\s+)?(bharo|bharna|bhariye|bharein|jama\s+kar\w*|de\s*do|dijiye|"
          r"dena\s+(hoga|padega|hai)|pay\s+kar\w*|bhej\w*)\b",
          r"\b(pehle|phele|advance\s+me)\s+(paise|payment|fees?|amount)\s+(bhej\w*|de\w*|jama\w*|pay\s+kar\w*)",
          r"\b(fees?|amount|paise)\b.{0,40}\b(wapas|refund)\s+(mil|ho)\s+(jayega|jaega|jayegi|jaenge)\b",
          # an amount, then an order to send it ("299 rupaye ... pe bhej dijiye"); imperatives only, so
          # "salary bhej di jayegi" (salary will be sent) does not match
          r"(₹\s*\d[\d,]*|\b\d[\d,]*\s*(rupaye|rupees|rs\.?|inr))\b.{0,40}?\b(bhej(o|iye|ein|en|\s+do|\s+dijiye|na\s+"
          r"(hoga|padega))|jama\s+kar(o|ein|iye|na\s+(hoga|padega))|pay\s+kar(o|ein|iye|na\s+(hoga|padega)))\b",
          r"(रजिस्ट्रेशन|पंजीकरण|जॉइनिंग|ज्वाइनिंग|सिक्योरिटी|प्रोसेसिंग)\s*(फीस|शुल्क|चार्ज|राशि|डिपॉजिट)",
          r"(फीस|शुल्क|पैसे)\s*(जमा|भेज|दे)", r"पहले\s*(पैसे|भुगतान|फीस)")),
    Rule("hinglish_documents", "Personal data request (Hindi / Hinglish)", "high",
         "Asks for Aadhaar, PAN, bank details or an OTP over chat (Hindi / Hinglish).",
         (r"\b(aadhaa?r|pan|atm|debit)\s*(card)?\s*(ki\s+)?(photo\s+)?(bhej\w*|send\s+kar\w*|share\s+kar\w*|de\s*do|"
          r"dijiye)\b",
          r"\botp\s+(batao|bataiye|bataye\w*|bhej\w*|share\s+kar\w*|de\s*do|dijiye)\b",
          r"\b(bank|account|khata)\s+(details?|number|no\.?)\s+(bhej\w*|de\s*do|dijiye|share\s+kar\w*)\b",
          r"(आधार|पैन|एटीएम)\s*(कार्ड)?\s*(की\s*)?(फोटो\s*)?(भेज|दें|दीजिए|शेयर)",
          r"(ओटीपी|OTP)\s*(बताएं|बताइए|बताओ|भेज|शेयर)", r"(बैंक|खाता)\s*(डिटेल|विवरण|नंबर)")),
    Rule("hinglish_easy_money", "Compensation (Hindi / Hinglish)", "medium",
         "Promises easy money from home with no skills or interview (Hindi / Hinglish).",
         (r"\bghar\s+(baithe|se)\s+(kamaye\w*|kamao|kamaiye|paise|income|earning|job|naukri|kaam)\b",
          r"\b(roz|rozana|daily|har\s+din|per\s+day)\s+(₹|rs\.?\s*)?\d[\d,]*\s*(rupaye|rupees|rs)?\s*(kamaye\w*|kamao|"
          r"kamaiye|kama\s+sakte)",
          r"\bbina\s+(interview|experience|anubhav|degree)\b",
          r"घर\s*(बैठे|से)\s*(कमाएं|कमाइए|कमाओ|पैसे|कमाई|नौकरी|काम)", r"(रोज़?|रोजाना|प्रतिदिन).{0,20}?(कमाएं|कमाइए|कमाई)",
          r"बिना\s*(इंटरव्यू|अनुभव)")),
    Rule("hinglish_urgency", "Pressure tactics (Hindi / Hinglish)", "medium",
         "Pushes you to decide or pay immediately (Hindi / Hinglish).",
         (r"\b(jaldi|turant|abhi)\s+(karo|kijiye|kare\w*|join\s+kar\w*|register\s+kar\w*|apply\s+kar\w*|pay\s+kar\w*)\b",
          r"\b(sirf|keval)\s+(aaj|aj)\b", r"\b(seats?|slots?)\s+(limited|kam)\s+(hai|hain|bachi)\b",
          r"(जल्दी|तुरंत|अभी)\s*(करें|करो|कीजिए|जॉइन|रजिस्टर)", r"(सिर्फ|केवल)\s*आज")),
)

def _compile(pattern: str) -> tuple[re.Pattern, bool]:
    """Patterns are matched against lower-cased text (much faster than re.IGNORECASE);
    patterns wrapped in ``(?-i:...)`` are case-sensitive and run on the original text."""
    if pattern.startswith("(?-i:"):
        return re.compile(pattern[5:-1]), True
    return re.compile(pattern), False


_COMPILED = {rule.rule_id: [_compile(p) for p in rule.patterns] for rule in RULES + EVIDENCE_RULES}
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
    snippet = " ".join(text[lo:hi].splitlines())
    return ("…" if lo > 0 else "") + snippet.strip() + ("…" if hi < len(text) else "")


def match_rules(text: str, max_evidence: int = 3) -> list[Indicator]:
    """Apply all text rules; returns indicators with up to ``max_evidence`` snippets each."""
    text = text or ""
    lowered = text.lower()
    display = text if len(lowered) == len(text) else lowered
    found: list[Indicator] = []
    for rule in RULES + EVIDENCE_RULES:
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


def rule_spans(text: str) -> list[tuple[int, int, str]]:
    """Non-overlapping (start, end, severity) of the words that triggered a non-weak rule, strongest severity wins."""
    lowered = text.lower()
    if len(lowered) != len(text):  # rare letters change length in lower case; the offsets would not line up
        return []
    order = ("", "low", "medium", "high")
    level = [0] * len(text)
    for rule in RULES + EVIDENCE_RULES:
        if rule.weak:
            continue
        for pattern, case_sensitive in _COMPILED[rule.rule_id]:
            for m in pattern.finditer(text if case_sensitive else lowered):
                for i in range(*m.span()):
                    level[i] = max(level[i], order.index(rule.severity))
    spans, start = [], 0
    for value, run in groupby(level):
        end = start + sum(1 for _ in run)
        if value:
            spans.append((start, end, order[value]))
        start = end
    return spans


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
             "patterns": len(r.patterns)} for r in RULES + EVIDENCE_RULES]
