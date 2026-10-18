"""Logging setup with a filter that redacts personal identifiers from log records."""
from __future__ import annotations

import logging
import re
from logging.handlers import RotatingFileHandler

import config

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")


class RedactingFilter(logging.Filter):
    """Masks e-mail addresses and phone numbers so logs never hold raw identifiers."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = _PHONE.sub("[PHONE]", _EMAIL.sub("[EMAIL]", message))
        if redacted != message:
            record.msg, record.args = redacted, ()
        return True


_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        root = logging.getLogger("fraudapp")
        root.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        file_handler = RotatingFileHandler(config.LOGS_DIR / "app.log", maxBytes=2_000_000,
                                           backupCount=3, encoding="utf-8")
        file_handler.setFormatter(fmt)
        file_handler.addFilter(RedactingFilter())
        stream = logging.StreamHandler()
        stream.setFormatter(fmt)
        stream.addFilter(RedactingFilter())
        root.addHandler(file_handler)
        root.addHandler(stream)
        root.propagate = False
        _CONFIGURED = True
    return logging.getLogger(f"fraudapp.{name}")
