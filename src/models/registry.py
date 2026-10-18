"""On-disk model registry (``artifacts/registry.json``) - the source of truth for which
trained models exist and which are used for inference."""
from __future__ import annotations

import threading
from pathlib import Path

import config
from src.utils.metrics_helpers import read_json, utc_iso, write_json

_LOCK = threading.Lock()
ROLES = ("ml_text", "ml_full", "dl", "lstm", "cnn")


def load_registry(path: Path | None = None) -> dict:
    data = read_json(path or config.REGISTRY_PATH, default=None) or {}
    data.setdefault("models", {})
    data.setdefault("production", {})
    return data


def save_registry(data: dict, path: Path | None = None) -> None:
    write_json(path or config.REGISTRY_PATH, data)


def register_model(meta: dict, path: Path | None = None) -> None:
    with _LOCK:
        reg = load_registry(path)
        meta = dict(meta)
        meta.setdefault("registered_at", utc_iso())
        reg["models"][meta["version"]] = meta
        save_registry(reg, path)


def set_production(role: str, version: str, path: Path | None = None) -> None:
    if role not in ROLES:
        raise ValueError(f"Unknown role {role}")
    with _LOCK:
        reg = load_registry(path)
        if version not in reg["models"]:
            raise KeyError(f"Model version {version} is not registered")
        reg["production"][role] = version
        save_registry(reg, path)


def get_model_meta(version: str, path: Path | None = None) -> dict | None:
    return load_registry(path)["models"].get(version)


def production_meta(role: str, path: Path | None = None) -> dict | None:
    reg = load_registry(path)
    version = reg["production"].get(role)
    meta = reg["models"].get(version) if version else None
    if meta and not (config.BASE_DIR / meta["path"]).exists():
        return None
    return meta


def models_of_kind(kind: str, path: Path | None = None) -> list[dict]:
    return sorted((m for m in load_registry(path)["models"].values() if m.get("kind") == kind),
                  key=lambda m: m.get("registered_at", ""), reverse=True)
