"""Checks of company website URLs and domains.

Structural checks use the URL string only (offline). Domain age comes from RDAP, the
public successor of WHOIS (rdap.org forwards to the registry), and only when the caller
asks for it (``lookup=True``, switchable in Settings). Reputation/blocklists and DNS/TLS are
not queried, and the report says so instead of inventing results.
"""
from __future__ import annotations

import functools
import ipaddress
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlsplit

URL_SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "cutt.ly", "rb.gy",
                  "shorturl.at", "tiny.cc", "buff.ly"}
# Heuristic list of TLDs frequently abused in phishing reports. Weak signal only.
FREQUENTLY_ABUSED_TLDS = {"xyz", "top", "club", "online", "site", "icu", "buzz", "work", "click",
                          "loan", "gq", "tk", "ml", "cf", "ga"}
MULTI_PART_SUFFIXES = {"co.in", "co.uk", "com.au", "co.jp", "com.sg", "org.in", "net.in", "ac.in",
                       "gov.in", "com.br", "co.za", "org.uk"}
WELL_KNOWN_BRANDS = {"amazon", "google", "microsoft", "apple", "meta", "facebook", "infosys", "tcs",
                     "wipro", "accenture", "deloitte", "flipkart", "hcl", "cognizant", "ibm", "oracle",
                     "linkedin", "naukri", "indeed", "netflix", "paypal", "zoho", "capgemini"}
_LABEL = re.compile(r"^(?!-)[a-z0-9-]{1,63}(?<!-)$")


@dataclass
class DomainReport:
    input_value: str
    valid: bool
    normalized_url: str = ""
    hostname: str = ""
    registered_domain: str = ""
    tld: str = ""
    findings: list[dict] = field(default_factory=list)
    unavailable_checks: list[str] = field(default_factory=lambda: [
        "Domain age / WHOIS: not checked (no authorized data source configured)",
        "Domain reputation / blocklists: not checked (no authorized data source configured)",
        "DNS / TLS certificate: not checked (offline analysis only)"])

    def to_dict(self) -> dict:
        return asdict(self)


def registered_domain(hostname: str) -> str:
    labels = hostname.lower().strip(".").split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in MULTI_PART_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:]) if len(labels) >= 2 else hostname


RDAP_URL = "https://rdap.org/domain/"


@functools.lru_cache(maxsize=512)
def rdap_lookup(domain: str, timeout: float = 5.0) -> dict:
    """Registration date and registrar of a registered domain, from public RDAP. Never raises."""
    if os.getenv("FRAUDAPP_OFFLINE") or not all(_LABEL.match(lbl) for lbl in domain.split(".")):
        return {"ok": False, "error": "lookup disabled"}
    req = urllib.request.Request(RDAP_URL + domain, headers={"Accept": "application/rdap+json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https host
            data = json.loads(resp.read(200_000).decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {"ok": False, "error": "no registration record - the domain may not exist, or its registry "
                                          "has no RDAP service"}
        return {"ok": False, "error": f"HTTP {exc.code}"}
    except Exception as exc:  # offline, timeouts, rate limits
        return {"ok": False, "error": exc.__class__.__name__}
    try:  # registry replies vary; any surprise in the shape is "unavailable", not a crash
        created = next((e.get("eventDate") for e in data.get("events", [])
                        if e.get("eventAction") == "registration"), None)
        registrar = ""
        for ent in data.get("entities", []):
            if "registrar" in ent.get("roles", []):
                registrar = next((str(v[3]) for v in (ent.get("vcardArray") or [None, []])[1]
                                  if len(v) > 3 and v[0] == "fn"), "")
        if not created:
            return {"ok": False, "error": "no registration date published"}
        when = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
    except (AttributeError, TypeError, ValueError, IndexError) as exc:
        return {"ok": False, "error": exc.__class__.__name__}
    return {"ok": True, "created": when.date().isoformat(), "registrar": registrar,
            "age_days": (datetime.now(timezone.utc) - when).days}


def _age_finding(age: dict) -> dict:
    days, by = age["age_days"], f" via {age['registrar']}" if age.get("registrar") else ""
    if days < 180:
        return {"severity": "medium", "finding": f"Domain registered only {days} days ago ({age['created']}{by}). "
                                                 "Scam sites are usually days or weeks old."}
    years = days / 365.25
    return {"severity": "info", "finding": f"Domain registered {age['created']} ({years:.1f} years ago{by})."}


def analyze_domain(value: str, claimed_company: str | None = None, lookup: bool = False) -> DomainReport:
    raw = (value or "").strip()
    report = DomainReport(input_value=raw, valid=False)
    if not raw:
        report.findings.append({"severity": "info", "finding": "No website provided."})
        return report
    candidate = raw if re.match(r"^[a-z][a-z0-9+.-]*://", raw, re.I) else "http://" + raw
    try:
        parts = urlsplit(candidate)
        host = (parts.hostname or "").lower()
    except ValueError:
        report.findings.append({"severity": "medium", "finding": "URL could not be parsed."})
        return report
    if not host:
        report.findings.append({"severity": "medium", "finding": "URL has no hostname."})
        return report
    report.hostname = host
    report.normalized_url = f"{parts.scheme}://{host}{parts.path or ''}"
    try:
        ipaddress.ip_address(host)
        report.valid = True
        report.findings.append({"severity": "medium",
                                "finding": "Website is a raw IP address rather than a domain name."})
        return report
    except ValueError:
        pass
    labels = host.split(".")
    if len(labels) < 2 or not all(_LABEL.match(lbl) for lbl in labels):
        report.findings.append({"severity": "medium", "finding": "Hostname is not a valid domain name."})
        return report
    report.valid = True
    report.registered_domain = registered_domain(host)
    report.tld = labels[-1]
    if parts.scheme not in ("http", "https"):
        report.findings.append({"severity": "medium", "finding": f"Unusual URL scheme '{parts.scheme}'."})
    elif parts.scheme == "http" and "://" in raw:
        report.findings.append({"severity": "low", "finding": "Link uses unencrypted http (weak signal)."})
    if any(lbl.startswith("xn--") for lbl in labels):
        report.findings.append({"severity": "medium",
                                "finding": "Internationalised (punycode) domain; check for look-alike characters."})
    if report.registered_domain in URL_SHORTENERS:
        report.findings.append({"severity": "medium", "finding": "URL shortener hides the real destination."})
    if len(labels) - len(report.registered_domain.split(".")) >= 3:
        report.findings.append({"severity": "low", "finding": "Many nested subdomains."})
    if report.tld in FREQUENTLY_ABUSED_TLDS:
        report.findings.append({"severity": "low",
                                "finding": f"TLD '.{report.tld}' appears often in abuse reports (weak "
                                           "heuristic; many legitimate sites use it)."})
    if host.count("-") >= 3:
        report.findings.append({"severity": "low", "finding": "Hostname contains many hyphens."})
    reg_name = report.registered_domain.split(".")[0]
    for brand in WELL_KNOWN_BRANDS:
        if brand in host and reg_name != brand:
            report.findings.append({"severity": "medium",
                                    "finding": f"Contains the brand '{brand}' but the registered domain is "
                                               f"'{report.registered_domain}' (possible look-alike)."})
            break
    if claimed_company:
        token = re.sub(r"[^a-z0-9]", "", claimed_company.lower())
        simple = re.sub(r"[^a-z0-9]", "", reg_name)
        if token and len(token) >= 3 and token[:5] not in simple and simple not in token:
            report.findings.append({"severity": "info",
                                    "finding": "Domain name does not obviously contain the company name "
                                               "(common for legitimate firms too; verify independently)."})
    if lookup and report.registered_domain not in URL_SHORTENERS:
        age = rdap_lookup(report.registered_domain)
        if age["ok"]:
            report.findings.append(_age_finding(age))
            report.unavailable_checks = [c for c in report.unavailable_checks if not c.startswith("Domain age")]
        else:
            report.unavailable_checks[0] = f"Domain age / WHOIS: lookup failed ({age['error']})"
    if not report.findings:
        report.findings.append({"severity": "info", "finding": "No structural URL issues detected."})
    return report


def extract_urls(text: str) -> list[str]:
    return re.findall(r"(https?://[^\s<>\"]+|www\.[^\s<>\"]+)", text or "", flags=re.I)
