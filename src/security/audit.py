"""Audit logging of security-relevant actions (never stores raw submitted content)."""
from __future__ import annotations

from src.utils.logging_config import get_logger

log = get_logger("audit")


def audit(action: str, actor: str | None = "system", target: str | None = None,
          details: dict | None = None) -> None:
    """Record an audit event; failures are logged but never break the user action."""
    try:
        from src.database.repository import add_audit

        add_audit(action, actor or "anonymous", target, details or {})
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("Audit write failed for %s: %s", action, exc.__class__.__name__)
