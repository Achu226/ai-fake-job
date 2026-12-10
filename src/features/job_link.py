"""Job-link check: is a pasted link really from a job portal, and what is the job text?

Nothing is fetched. LinkedIn and Naukri block or forbid automated reading of their pages, so the
user copies the page they already have open (Ctrl+A, Ctrl+C) and we clean that text.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from urllib.parse import parse_qs, urlsplit

from src.features.url_features import analyze_domain

JOB_PORTALS = {"linkedin.com": "LinkedIn", "naukri.com": "Naukri", "indeed.com": "Indeed", "foundit.in": "foundit",
               "monsterindia.com": "foundit (Monster)", "glassdoor.com": "Glassdoor", "glassdoor.co.in": "Glassdoor",
               "internshala.com": "Internshala", "shine.com": "Shine", "apna.co": "apna", "timesjobs.com": "TimesJobs",
               "instahyre.com": "Instahyre", "wellfound.com": "Wellfound", "cutshort.io": "Cutshort",
               "naukrigulf.com": "Naukri Gulf", "lnkd.in": "LinkedIn (short link)"}
# Short portal names (apna, shine) collide with ordinary words, so only longer ones are used for look-alikes.
_BRANDS = {d.split(".")[0] for d in JOB_PORTALS if len(d.split(".")[0]) >= 6}

# Whole-page copies carry site navigation and the portal's own anti-fraud banner; the banner mentions
# fees and would otherwise trigger the payment rule on every page.
_CHROME_LINES = {
    "skip to main content", "home", "jobs", "my network", "messaging", "notifications", "me", "for business",
    "sign in", "join now", "apply", "easy apply", "save", "saved", "share", "show more", "show less", "see more",
    "see less", "report this job", "follow", "message", "premium", "try premium for free", "post a job",
    "people also viewed", "similar jobs", "more jobs", "login", "register", "apply on company site",
    "send me jobs like this", "about us", "careers", "help", "privacy policy", "terms", "terms & conditions",
    "cookie policy", "user agreement", "accessibility", "employers home", "job seekers", "linkedin", "naukri",
}
_CUT_AFTER = re.compile(r"^(people also viewed|similar jobs|jobs you may be interested in|more jobs from|"
                        r"similar searches|explore collaborative articles|recommended jobs|other jobs you may like)\b",
                        re.I)
_PORTAL_BANNER = re.compile(r"(beware of imposters|does not promise a job|never ask for any fee|fraudsters|"
                            r"report (it|fraud) to|we do not charge)", re.I)


def check_job_link(url: str) -> dict:
    """Offline check of a pasted job link. Returns portal, job id, verdict and findings."""
    report = analyze_domain(url)
    out = {"url": url.strip(), "valid": report.valid, "domain": report.registered_domain, "portal": None,
           "job_id": None, "status": "unknown", "findings": [f for f in report.findings if f["severity"] != "info"]}
    if not report.valid:
        out["status"] = "invalid"
        return out
    out["portal"] = JOB_PORTALS.get(report.registered_domain)
    name = report.registered_domain.split(".")[0]
    if out["portal"]:
        out["status"] = "portal"
        out["job_id"] = _job_id(out["url"], report.registered_domain)
    else:
        near = next((b for b in _BRANDS if b in report.hostname or SequenceMatcher(None, name, b).ratio() >= 0.8),
                    None)
        if near:
            out["status"] = "lookalike"
            out["findings"] = [f for f in out["findings"] if "brand" not in f["finding"]]  # replaced by this one
            out["findings"].insert(0, {"severity": "high", "finding": f"'{report.registered_domain}' looks like "
                                       f"{near} but is not the real site. Do not log in or apply here."})
        elif any(f["severity"] in ("medium", "high") for f in out["findings"]):
            out["status"] = "suspicious"
        else:
            out["status"] = "other"
    return out


def _job_id(url: str, domain: str) -> str | None:
    parts = urlsplit(url if "://" in url else "https://" + url)
    if domain == "linkedin.com":
        m = re.search(r"/jobs/view/(?:[^/]*?-)?(\d{6,})", parts.path)
        return m.group(1) if m else (parse_qs(parts.query).get("currentJobId") or [None])[0]
    if domain == "naukri.com":
        m = re.search(r"job-listings-.*?-(\d{9,})", parts.path)
        return m.group(1) if m else None
    m = re.search(r"(\d{6,})", parts.path + "?" + parts.query)
    return m.group(1) if m else None


def clean_page_text(text: str) -> str:
    """Strip navigation, buttons, portal anti-fraud banners and 'similar jobs' tails from a page copy."""
    kept, previous = [], None
    for line in (text or "").splitlines():
        line = line.strip()
        if _CUT_AFTER.match(line):
            break
        low = line.lower().rstrip(":")
        if (not line or low in _CHROME_LINES or _PORTAL_BANNER.search(line) or line == previous
                or re.fullmatch(r"\d+\s*(notifications?|applicants?|connections?)?|·|•", low)):
            continue
        kept.append(line)
        previous = line
    return "\n".join(kept)
