"""Privacy utilities: identifier masking, redaction and keyed hashing.

Keyed hashes (HMAC-SHA256 with a secret key) let the system detect *exact* repeats of a
normalised identifier (e-mail, phone, domain, company) without storing the raw value.
This is pseudonymisation, NOT anonymisation: identifiers are predictable, so anyone who
holds the key can confirm a guess by hashing candidate values. Protect the key
(``PRIVACY_HASH_KEY`` env var, or the auto-generated ``artifacts/.privacy_key`` file).
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets

import config

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"(?<![\w@])\+?\d[\d\s().-]{7,}\d(?!\w)")
# UPI VPA: handle@bank with no dot after the bank part (that would be an e-mail)
UPI_RE = re.compile(r"(?<![\w.-])[\w.-]{2,64}@[a-zA-Z][a-zA-Z0-9]{1,31}(?![@\w-]|\.\w)")
URL_RE = re.compile(r"(https?://[^\s<>\"]+|www\.[^\s<>\"]+)", re.IGNORECASE)
ID_PATTERNS = {
    "AADHAAR": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "CARD": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
}
_COMPANY_SUFFIXES = re.compile(r"\b(pvt|private|ltd|limited|llc|inc|incorporated|corp|corporation|co|company|"
                               r"technologies|technology|solutions|services|group)\b\.?")


def _hash_key() -> bytes:
    env_key = config.get_secret("PRIVACY_HASH_KEY")
    if env_key:
        return env_key.encode("utf-8")
    key_file = config.ARTIFACTS_DIR / ".privacy_key"
    if key_file.exists():
        return key_file.read_bytes()
    key_file.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_hex(32).encode()
    key_file.write_bytes(key)
    return key


def keyed_hash(value: str, kind: str = "") -> str:
    """HMAC-SHA256 of a normalised identifier (kind-prefixed to separate namespaces)."""
    msg = f"{kind}:{value}".encode("utf-8")
    return hmac.new(_hash_key(), msg, hashlib.sha256).hexdigest()


def normalize_email(email: str) -> str:
    email = email.strip().lower()
    local, _, domain = email.partition("@")
    if domain in {"gmail.com", "googlemail.com"}:
        local = local.split("+")[0].replace(".", "")
        domain = "gmail.com"
    return f"{local}@{domain}"


def normalize_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone)
    return digits[-10:] if len(digits) >= 10 else digits


def normalize_domain(value: str) -> str:
    value = (value or "").strip().lower()
    value = re.sub(r"^[a-z]+://", "", value).split("/")[0].split(":")[0]
    return value.removeprefix("www.")


def normalize_company(name: str) -> str:
    name = (name or "").lower()
    name = re.sub(r"[^a-z0-9 ]", " ", name)
    name = _COMPANY_SUFFIXES.sub(" ", name)
    return re.sub(r"\s+", " ", name).strip()


def mask_email(email: str) -> str:
    local, _, domain = email.partition("@")
    if not domain:
        return "***"
    keep = local[:1] if len(local) > 1 else ""
    return f"{keep}***@{domain}"


def mask_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone)
    return f"***{digits[-2:]}" if len(digits) >= 4 else "***"


def mask_upi(upi: str) -> str:
    handle, _, bank = upi.partition("@")
    return f"{handle[:2]}***@{bank.lower()}"


def mask_identifiers(text: str) -> str:
    """Masked view for the UI: keeps the domain of e-mails, last 2 digits of phones."""
    text = UPI_RE.sub(lambda m: mask_upi(m.group(0)), text or "")
    text = EMAIL_RE.sub(lambda m: mask_email(m.group(0)), text)
    for name, pattern in ID_PATTERNS.items():
        text = pattern.sub(f"[{name}]", text)
    return PHONE_RE.sub(lambda m: mask_phone(m.group(0)), text)


def redact_for_storage(text: str) -> str:
    """Stronger redaction used before storing text: replaces identifiers with type tokens."""
    text = UPI_RE.sub(lambda m: f"[UPI@{m.group(0).split('@')[-1].lower()}]", text or "")
    text = EMAIL_RE.sub(lambda m: f"[EMAIL@{m.group(0).split('@')[-1].lower()}]", text)
    for name, pattern in ID_PATTERNS.items():
        text = pattern.sub(f"[{name}]", text)
    return PHONE_RE.sub("[PHONE]", text)


def extract_identifiers(text: str, company: str | None = None, domain: str | None = None) -> list[dict]:
    """Return fingerprint rows: {kind, keyed_hash, masked_value} for exact-match lookup."""
    items: dict[tuple, dict] = {}
    for email in EMAIL_RE.findall(text or ""):
        norm = normalize_email(email)
        items[("email", norm)] = {"kind": "email", "keyed_hash": keyed_hash(norm, "email"),
                                  "masked_value": mask_email(norm)}
    for upi in UPI_RE.findall(text or ""):
        norm = upi.lower()
        items[("upi", norm)] = {"kind": "upi", "keyed_hash": keyed_hash(norm, "upi"), "masked_value": mask_upi(norm)}
    for phone in PHONE_RE.findall(text or ""):
        norm = normalize_phone(phone)
        if len(norm) >= 8:
            items[("phone", norm)] = {"kind": "phone", "keyed_hash": keyed_hash(norm, "phone"),
                                      "masked_value": mask_phone(norm)}
    for url in URL_RE.findall(text or ""):
        norm = normalize_domain(url)
        if norm:
            items[("domain", norm)] = {"kind": "domain", "keyed_hash": keyed_hash(norm, "domain"),
                                       "masked_value": norm}
    if domain:
        norm = normalize_domain(domain)
        if norm:
            items[("domain", norm)] = {"kind": "domain", "keyed_hash": keyed_hash(norm, "domain"),
                                       "masked_value": norm}
    if company:
        norm = normalize_company(company)
        if norm:
            items[("company", norm)] = {"kind": "company", "keyed_hash": keyed_hash(norm, "company"),
                                        "masked_value": company.strip()[:120]}
    return list(items.values())
