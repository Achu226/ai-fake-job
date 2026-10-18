"""Local, offline checks of company website URLs and domains.

Only facts derivable from the URL string are reported. Domain age, WHOIS, DNS and
reputation are NOT queried: no authorized data source is configured, and the module
says so explicitly instead of inventing results.
"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import asdict, dataclass, field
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


def analyze_domain(value: str, claimed_company: str | None = None) -> DomainReport:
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
    if not report.findings:
        report.findings.append({"severity": "info", "finding": "No structural URL issues detected."})
    return report


def extract_urls(text: str) -> list[str]:
    return re.findall(r"(https?://[^\s<>\"]+|www\.[^\s<>\"]+)", text or "", flags=re.I)
