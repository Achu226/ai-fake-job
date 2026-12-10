"""Runtime for the Indian scam-message model (trained by src/models/train_message.py).

Used for chat / SMS / e-mail messages and for any Hindi or Hinglish text, where the EMSCAD job-ad models were
measured to miss most scams (see artifacts/message/meta.json).
"""
from __future__ import annotations

import json
from functools import lru_cache

import config

# Scripts the model was tested on (IndiaScam-Bench: English, Devanagari Hindi, romanised Hinglish).
COVERED_SCRIPTS = {"Latin", "Devanagari (Hindi/Marathi)"}


@lru_cache(maxsize=1)
def _load():
    folder = config.ARTIFACTS_DIR / "message"
    if not (folder / "meta.json").exists():
        return None
    import joblib

    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    art = meta["artifact"]
    pipe = joblib.load(folder / "tfidf.joblib") if art.get("tfidf") else None
    dl = None
    if art.get("dl"):
        from src.models.train_transformer import load_transformer

        dl = load_transformer(folder / "muril")  # (model, tokenizer, device)
    return meta, pipe, dl


def available() -> bool:
    return _load() is not None


def covers(script_shares: dict[str, float]) -> bool:
    return all(s in COVERED_SCRIPTS for s, share in script_shares.items() if share >= 0.05)


def message_score(text: str) -> dict | None:
    """{raw, threshold, name, version, test} or None when the model is not trained."""
    loaded = _load()
    if loaded is None:
        return None
    meta, pipe, dl = loaded
    scores = []
    if pipe is not None:
        scores.append(float(pipe.predict_proba([text])[0, 1]))
    if dl is not None:
        from src.models.train_transformer import predict_texts

        model, tok, device = dl
        scores.append(float(predict_texts(model, tok, [text], device, 128)[0]))
    best = meta["best"]
    return {"raw": sum(scores) / len(scores), "threshold": float(meta["artifact"]["threshold"]), "name": best,
            "version": f"message-{best}-{meta['created'][:10]}", "test": meta["models"][best]["test"]}
