"""Company vs contact check: does the company the job claims match the e-mails and links it gives?

Big employers recruit from their own domain (or a hiring platform). "Infosys HR" on a Gmail address, or a link
to infosys-careers.in, is a classic impersonation scam. For unknown companies only the existing weak
free-e-mail signal applies, because many small genuine Indian firms do use Gmail.
"""
from __future__ import annotations

import re

from src.features.risk_indicators import FREE_EMAIL_DOMAINS, Indicator, email_domains
from src.features.url_features import URL_SHORTENERS, extract_urls, registered_domain
from src.security.privacy import normalize_domain

# brand -> (regex for the name, official registered domains). shortcut: hand-kept list of top Indian recruiters
# and big tech; extend when a new impersonated brand shows up in reports.
BRANDS: dict[str, tuple[str, set[str]]] = {
    "TCS": (r"tcs|tata\s+consultancy(\s+services)?", {"tcs.com", "tata.com"}),
    "Infosys": (r"infosys", {"infosys.com"}),
    "Wipro": (r"wipro", {"wipro.com"}),
    "HCLTech": (r"hcl(\s*tech(nologies)?)?", {"hcltech.com", "hcl.com"}),
    "Tech Mahindra": (r"tech\s*mahindra", {"techmahindra.com"}),
    "Accenture": (r"accenture", {"accenture.com"}),
    "Cognizant": (r"cognizant", {"cognizant.com"}),
    "Capgemini": (r"capgemini", {"capgemini.com"}),
    "Deloitte": (r"deloitte", {"deloitte.com"}),
    "IBM": (r"ibm", {"ibm.com"}),
    "Oracle": (r"oracle", {"oracle.com"}),
    "Amazon": (r"amazon", {"amazon.com", "amazon.in", "amazon.jobs", "amazon.science"}),
    "Flipkart": (r"flipkart", {"flipkart.com"}),
    "Google": (r"google", {"google.com"}),
    "Microsoft": (r"microsoft", {"microsoft.com"}),
    "Reliance": (r"reliance(\s+(industries|jio|retail))?|jio", {"ril.com", "jio.com", "relianceretail.com"}),
    "Airtel": (r"(bharti\s+)?airtel", {"airtel.com", "airtel.in"}),
    "HDFC Bank": (r"hdfc(\s+bank)?", {"hdfcbank.com", "hdfc.com"}),
    "ICICI Bank": (r"icici(\s+bank)?", {"icicibank.com", "icici.com"}),
    "Zoho": (r"zoho", {"zohocorp.com", "zoho.com"}),
    "Swiggy": (r"swiggy", {"swiggy.in", "swiggy.com"}),
    "Zomato": (r"zomato", {"zomato.com"}),
    "Meesho": (r"meesho", {"meesho.com"}),
    "Paytm": (r"paytm", {"paytm.com"}),
}
# Hiring platforms that legitimately send mail / host applications for big brands.
HIRING_PLATFORMS = {"myworkdayjobs.com", "workday.com", "greenhouse.io", "lever.co", "successfactors.com",
                    "successfactors.eu", "taleo.net", "icims.com", "smartrecruiters.com", "naukri.com",
                    "linkedin.com", "indeed.com", "foundit.in", "hirist.tech", "instahyre.com", "darwinbox.in",
                    "keka.com", "freshteam.com", "zohorecruit.com", "zohorecruit.in", "apna.co", "lnkd.in"}
_CONTEXT = r"(?:hr|recruit\w*|careers?|hiring|talent|team|pvt|private|ltd|limited|india|is\s+hiring|jobs?)"
_CLAIM = {name: re.compile(rf"(?:\b(?:from|at|join(?:ing)?)\s+(?:{pat})\b|\b(?:{pat})\s+{_CONTEXT}\b)", re.I)
          for name, (pat, _) in BRANDS.items()}


def claimed_brand(company: str | None, text: str) -> str | None:
    """The big brand the job claims to be from: the company field first, else a hiring phrase in the text."""
    if company:
        for name, (pat, _) in BRANDS.items():
            if re.fullmatch(rf"\s*(?:{pat})\b.*", company, re.I):
                return name
    for name, rx in _CLAIM.items():
        if rx.search(text or ""):
            return name
    return None


def company_indicators(company: str | None, text: str, website: str | None = None) -> list[Indicator]:
    brand = claimed_brand(company, text)
    if not brand:
        return []
    official = BRANDS[brand][1]
    trusted = official | HIRING_PLATFORMS
    out: list[Indicator] = []
    mails = email_domains(text)
    free = [d for d in mails if d in FREE_EMAIL_DOMAINS]
    if free:
        out.append(Indicator("brand_free_email", "Company impersonation", "high",
                             f"Claims to be {brand}, but the contact e-mail is a personal {free[0]} address. "
                             f"{brand} recruits only from {' / '.join(sorted(official))}.",
                             [f"e-mail domain: {d}" for d in free]))
    odd = [d for d in mails if d not in FREE_EMAIL_DOMAINS and registered_domain(d) not in trusted]
    hosts = {normalize_domain(u) for u in extract_urls(text) + ([website] if website else [])} - {""}
    odd_links = [h for h in hosts if registered_domain(h) not in trusted | URL_SHORTENERS]
    if odd or odd_links:
        out.append(Indicator("brand_domain_mismatch", "Company impersonation", "high",
                             f"Claims to be {brand}, but its e-mail or website is not {brand}'s official domain "
                             f"({' / '.join(sorted(official))}). Look-alike domains are how fake offers are sent.",
                             [f"e-mail domain: {d}" for d in odd] + [f"link: {h}" for h in sorted(odd_links)]))
    return out
