"""Central configuration for the Fake Job and Recruitment Fraud Detection Platform.

Static paths live here. Tunable values (thresholds, weights, limits) have defaults
in ``DEFAULT_SETTINGS`` and can be overridden at runtime through
``artifacts/runtime_settings.json`` (written by the Settings page) or environment
variables. Secrets are only read from the environment / Streamlit secrets.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

try:  # optional .env support
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except Exception:  # pragma: no cover - dotenv is optional
    pass

# transformers 5 downloads and runs optional "kernels" code from the Hub on every model load; this app is offline.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

APP_NAME = "Hybrid ML-DL Fake Job and Recruitment Fraud Detection Platform"
APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
UPLOADS_DIR = RAW_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_TEST_DIR = DATA_DIR / "external_test"
REVIEWED_LABELS_DIR = DATA_DIR / "reviewed_labels"
REFERENCE_LOGOS_DIR = DATA_DIR / "reference_logos"
IMAGE_DATASET_DIR = DATA_DIR / "images"
EVIDENCE_DIR = DATA_DIR / "evidence"

ARTIFACTS_DIR = BASE_DIR / "artifacts"
ML_ARTIFACTS_DIR = ARTIFACTS_DIR / "ml"
DL_ARTIFACTS_DIR = ARTIFACTS_DIR / "dl"
HYBRID_ARTIFACTS_DIR = ARTIFACTS_DIR / "hybrid"
REGISTRY_PATH = ARTIFACTS_DIR / "registry.json"
RUNTIME_SETTINGS_PATH = ARTIFACTS_DIR / "runtime_settings.json"

REPORTS_DIR = BASE_DIR / "reports"
EVALUATION_REPORTS_DIR = REPORTS_DIR / "evaluations"
EXPERIMENT_REPORTS_DIR = REPORTS_DIR / "experiments"
EXPORT_REPORTS_DIR = REPORTS_DIR / "exports"

LOGS_DIR = BASE_DIR / "logs"

DEFAULT_DATASET_PATH = RAW_DIR / "fake_job_postings.csv"
DEFAULT_DATASET_ID = "emscad"

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(DATA_DIR / 'app.db').as_posix()}")

ALL_DIRS = [
    RAW_DIR, UPLOADS_DIR, PROCESSED_DIR, EXTERNAL_TEST_DIR, REVIEWED_LABELS_DIR,
    REFERENCE_LOGOS_DIR, EVIDENCE_DIR, ML_ARTIFACTS_DIR, DL_ARTIFACTS_DIR,
    HYBRID_ARTIFACTS_DIR, EVALUATION_REPORTS_DIR, EXPERIMENT_REPORTS_DIR,
    EXPORT_REPORTS_DIR, LOGS_DIR,
]

DEFAULT_SETTINGS: dict[str, Any] = {
    "random_seed": 42,
    "split": {"val_fraction": 0.15, "test_fraction": 0.15, "group_aware": True,
              "near_duplicate_threshold": 0.9},
    # Decision engine. Model-score thresholds come from validation-tuned scoring
    # profiles; these values are fallbacks and margins.
    "decision": {
        "fallback_threshold": 0.5,
        "uncertainty_margin": 0.10,        # |score - threshold| below this => Needs Review
        "disagreement_threshold": 0.35,    # |ml - dl| above this (on opposite sides) => Needs Review
        "min_words": 15,                   # shorter inputs lack evidence => Needs Review
        "model_weight_in_risk": 0.75,      # risk = w*model + (1-w)*indicators
        "non_english_review_ratio": 0.30,  # share of non-Latin script that forces review
        "threshold_overrides": {},         # {profile_id: threshold} set from the cost-sensitive analysis
    },
    "risk_bands": {"low": 25, "medium": 50, "high": 75},  # upper bounds; >= high => Critical
    "hybrid": {"default_mode": "hybrid", "ml_weight": 0.5, "dl_weight": 0.5, "lstm_weight": 0.0,
               "use_tuned_weights": True,
               # platt (default, rank-preserving) | isotonic | auto (isotonic only if CV Brier >=10% lower)
               "calibration_method": "platt"},
    "cost": {"false_negative_cost": 10.0, "false_positive_cost": 1.0},
    "uploads": {"max_file_mb": 10, "max_image_pixels": 40_000_000, "max_pdf_pages": 30},
    "privacy": {"retention_days": 180, "store_raw_text": False},
    "transformer": {"model_name": "distilbert-base-uncased", "max_length": 256, "batch_size": 16,
                    "eval_batch_size": 64, "epochs": 3, "learning_rate": 2e-5, "weight_decay": 0.01,
                    "warmup_ratio": 0.06, "grad_accum_steps": 1, "patience": 2},
    # Optional local LLM (Ollama). Gives a second opinion and reads posters; never decides on its own.
    "llm": {"enabled": True, "model": "qwen3.5:4b", "timeout_seconds": 180},
    # Online lookup of the company website's registration date (RDAP/WHOIS). Sends only the domain name.
    "domain": {"rdap_lookup": True},
}

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
SOCIAL_ARTIFACTS_DIR = ARTIFACTS_DIR / "social"
SOCIAL_DATASET_PATH = RAW_DIR / "social" / "instagram_fake_profiles.csv"


def _deep_update(base: dict, override: dict, defaults: dict | None = None) -> dict:
    """Recursive merge. Free-form maps (empty dict in the defaults) are replaced, not merged."""
    for key, value in override.items():
        default = (defaults or {}).get(key) if isinstance(defaults, dict) else None
        free_form = isinstance(default, dict) and not default
        if isinstance(value, dict) and isinstance(base.get(key), dict) and not free_form:
            _deep_update(base[key], value, default)
        else:
            base[key] = value
    return base


def load_settings() -> dict[str, Any]:
    """Return defaults merged with saved runtime overrides (never raises)."""
    settings = copy.deepcopy(DEFAULT_SETTINGS)
    if RUNTIME_SETTINGS_PATH.exists():
        try:
            _deep_update(settings, json.loads(RUNTIME_SETTINGS_PATH.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return settings


def save_settings(overrides: dict[str, Any]) -> None:
    """Persist runtime overrides (only keys that exist in the defaults)."""
    def _filter(defaults: dict, values: dict) -> dict:
        out = {}
        for k, v in values.items():
            if k not in defaults:
                continue
            nested = isinstance(defaults[k], dict) and defaults[k] and isinstance(v, dict)
            out[k] = _filter(defaults[k], v) if nested else v
        return out

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    current = {}
    if RUNTIME_SETTINGS_PATH.exists():
        try:
            current = json.loads(RUNTIME_SETTINGS_PATH.read_text(encoding="utf-8"))
        except ValueError:
            current = {}
    _deep_update(current, _filter(DEFAULT_SETTINGS, overrides), DEFAULT_SETTINGS)
    RUNTIME_SETTINGS_PATH.write_text(json.dumps(current, indent=2), encoding="utf-8")


def get_secret(name: str, default: str | None = None) -> str | None:
    """Read a secret from the environment, then Streamlit secrets. Never logged."""
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st

        return st.secrets.get(name, default)  # type: ignore[no-any-return]
    except Exception:
        return default


def ensure_directories() -> None:
    for directory in ALL_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
