"""Model loading and scoring for inference.

Only artefacts produced by this project's own training code (``artifacts/``) are loaded.
joblib/pickle files can execute code when loaded, so user-uploaded model files are never
accepted. If a model is missing, a ``ModelNotAvailableError`` is raised - the system never
substitutes random or placeholder predictions.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

import config
from src.models import registry
from src.models.hybrid_model import combine_scores, load_calibrator, load_profiles
from src.utils.logging_config import get_logger

log = get_logger("predict")


class ModelNotAvailableError(RuntimeError):
    pass


class SklearnScorer:
    def __init__(self, meta: dict):
        self.meta = meta
        path = config.BASE_DIR / meta["path"]
        if not path.exists():
            raise ModelNotAvailableError(f"Model file for {meta['version']} is missing")
        try:
            self.pipeline = joblib.load(path)
        except Exception as exc:
            raise ModelNotAvailableError(f"Could not load {meta['version']}: {exc.__class__.__name__}") from exc

    def score_frame(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(frame)[:, 1]


class TransformerScorer:
    def __init__(self, meta: dict):
        from src.models.train_transformer import DependencyError, load_transformer

        self.meta = meta
        try:
            self.model, self.tokenizer, self.device = load_transformer(config.BASE_DIR / meta["path"])
        except (DependencyError, FileNotFoundError, OSError) as exc:
            raise ModelNotAvailableError(f"Transformer unavailable: {exc}") from exc
        self.max_length = int(meta.get("config", {}).get("max_length", 256))

    def score_frame(self, frame: pd.DataFrame) -> np.ndarray:
        from src.models.train_transformer import predict_texts

        return predict_texts(self.model, self.tokenizer, frame["dl_text"].tolist(), self.device, self.max_length)


class LSTMScorer:
    def __init__(self, meta: dict):
        from src.models.train_lstm import load_lstm

        self.meta = meta
        try:
            self.model, self.vocab, self.device, self.max_len = load_lstm(meta)
        except Exception as exc:
            raise ModelNotAvailableError(f"LSTM unavailable: {exc.__class__.__name__}") from exc

    def score_frame(self, frame: pd.DataFrame) -> np.ndarray:
        from src.models.train_lstm import encode, predict_lstm

        return predict_lstm(self.model, encode(frame["text"], self.vocab, self.max_len), self.device)


_SCORER_TYPES = {"ml": SklearnScorer, "dl": TransformerScorer, "lstm": LSTMScorer}


@dataclass
class ScoreResult:
    scores: np.ndarray
    calibrated: bool
    threshold: float
    profile_id: str | None
    mode: str
    components: dict = field(default_factory=dict)  # key -> {version, name, role, raw: array}
    weights: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def model_version(self) -> str:
        return " + ".join(f"{c['name']}@{c['version']}" for c in self.components.values())


class ModelManager:
    """Caches loaded models; safe to share across Streamlit reruns via st.cache_resource."""

    def __init__(self):
        self._scorers: dict[str, object] = {}
        self._lock = threading.Lock()
        self.reload_metadata()

    def reload_metadata(self) -> None:
        self.profiles = load_profiles()
        self.metas = {role: registry.production_meta(role) for role in registry.ROLES}

    def status(self) -> dict:
        return {role: (meta["version"] if meta else None) for role, meta in self.metas.items()}

    def scorer(self, role: str):
        meta = self.metas.get(role)
        if not meta:
            raise ModelNotAvailableError(f"No trained model for role '{role}'")
        key = meta["version"]
        with self._lock:
            if key not in self._scorers:
                self._scorers[key] = _SCORER_TYPES[meta["kind"]](meta)
            return self._scorers[key]

    def _try(self, role: str, frame: pd.DataFrame, notes: list[str]):
        try:
            return self.scorer(role).score_frame(frame)
        except ModelNotAvailableError as exc:
            notes.append(str(exc))
            return None

    def score(self, frame: pd.DataFrame, mode: str = "hybrid", structured_known: bool = False) -> ScoreResult:
        if mode not in ("hybrid", "ml", "dl", "lstm"):
            raise ValueError("mode must be hybrid, ml, dl or lstm")
        notes: list[str] = []
        ml_role = "ml_text"
        if structured_known and self.metas.get("ml_full") and (
                not self.metas.get("ml_text") or self.metas["ml_full"]["version"] != self.metas["ml_text"]["version"]):
            ml_role = "ml_full"
        elif not structured_known and self.metas.get("ml_full") and not self.metas.get("ml_text"):
            notes.append("Only a structured-feature model exists; unknown structured fields reduce reliability.")
            ml_role = "ml_full"
        raw: dict[str, np.ndarray | None] = {}
        if mode in ("hybrid", "ml"):
            raw["ml"] = self._try(ml_role, frame, notes)
        if mode in ("hybrid", "dl"):
            raw["dl"] = self._try("dl", frame, notes)
        if mode == "lstm":
            raw["lstm"] = self._try("lstm", frame, notes)
        valid = {k: v for k, v in raw.items() if v is not None}
        if not valid:
            raise ModelNotAvailableError("No trained model is available for mode "
                                         f"'{mode}'. Train a model on the Model Training page. " + " ".join(notes))
        if mode == "hybrid" and len(valid) == 1:
            notes.append(f"Hybrid requested but only the {list(valid)[0].upper()} model is available; "
                         "falling back to single-model scoring.")
        if "ml" in valid and "dl" in valid:
            pid = "hybrid_full" if ml_role == "ml_full" else "hybrid_text"
        elif "ml" in valid:
            pid = ml_role
        else:
            pid = list(valid)[0]
        roles = {"ml": ml_role, "dl": "dl", "lstm": "lstm"}
        components = {k: {"version": self.metas[roles[k]]["version"], "name": self.metas[roles[k]]["name"],
                          "role": roles[k], "raw": valid[k]} for k in valid}
        profile = self.profiles.get(pid)
        if profile and all(profile["components"].get(k) == components[k]["version"] for k in valid):
            combined, weights = combine_scores(valid, profile["weights"])
            calibrator = load_calibrator(profile)
            if calibrator is not None:
                overrides = config.load_settings()["decision"].get("threshold_overrides") or {}
                threshold = float(overrides.get(pid, profile["threshold"]))
                if pid in overrides:
                    notes.append(f"Operating threshold {threshold:.3f} set from cost-sensitive analysis "
                                 f"(validation-tuned default {profile['threshold']:.3f}).")
                return ScoreResult(np.clip(calibrator.transform(combined), 0, 1), True, threshold, pid,
                                   mode, components, weights, notes)
            notes.append("Calibrator file missing; using uncalibrated scores.")
        else:
            notes.append("No validation-tuned scoring profile matches the current models; scores are "
                         "uncalibrated and configured weights / thresholds are used.")
        hcfg = config.load_settings()["hybrid"]
        combined, weights = combine_scores(valid, {"ml": hcfg["ml_weight"], "dl": hcfg["dl_weight"],
                                                   "lstm": max(hcfg["lstm_weight"], 1e-9)})
        if len(valid) == 1:
            threshold = float(self.metas[roles[list(valid)[0]]].get("threshold", 0.5))
        else:
            threshold = float(config.load_settings()["decision"]["fallback_threshold"])
        return ScoreResult(combined, False, threshold, None, mode, components, weights, notes)


def score_function(manager: ModelManager, mode: str = "ml", structured_known: bool = False):
    """Return f(frame) -> calibrated scores for batch experiments."""
    def _fn(frame: pd.DataFrame) -> np.ndarray:
        return manager.score(frame, mode, structured_known).scores

    return _fn
