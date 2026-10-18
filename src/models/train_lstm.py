"""Experimental BiLSTM text classifier (PyTorch).

Trained on the same prepared split as the other models, using the normalised ``text``
column. Note: no labeled *recruitment-conversation* dataset is available, so this model is
trained on job-advertisement text; its use on chat/message sequences is unvalidated. It is
registered as role ``lstm`` and is NOT part of the hybrid score unless ``lstm_weight`` > 0
is configured and evaluated.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

import config
from src.data.store import get_split, load_prepared
from src.evaluation.metrics import best_f1_threshold, compute_metrics, curve_points
from src.models import registry
from src.utils.metrics_helpers import timestamp_slug, utc_iso, write_json
from src.utils.paths import relative_to_base

_TOKEN = re.compile(r"[a-z0-9]+")
PAD, UNK = 0, 1


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def build_vocab(texts, min_freq: int = 2, max_size: int = 30000) -> dict[str, int]:
    counts = Counter(tok for t in texts for tok in tokenize(t))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for tok, n in counts.most_common(max_size):
        if n < min_freq:
            break
        vocab[tok] = len(vocab)
    return vocab


def encode(texts, vocab: dict[str, int], max_len: int) -> np.ndarray:
    out = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, t in enumerate(texts):
        ids = [vocab.get(tok, UNK) for tok in tokenize(t)][:max_len]
        out[i, : len(ids)] = ids
    return out


def _model_class():
    import torch
    from torch import nn

    class BiLSTMClassifier(nn.Module):
        def __init__(self, vocab_size: int, embed_dim: int = 128, hidden: int = 128, dropout: float = 0.3):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
            self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True, bidirectional=True)
            self.dropout = nn.Dropout(dropout)
            self.out = nn.Linear(hidden * 4, 1)

        def forward(self, ids):
            mask = (ids != PAD).unsqueeze(-1).float()
            h, _ = self.lstm(self.embedding(ids))
            mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            mx = (h + (mask - 1) * 1e4).max(1).values
            return self.out(self.dropout(torch.cat([mean, mx], dim=1))).squeeze(-1)

    return BiLSTMClassifier


def predict_lstm(model, ids: np.ndarray, device, batch_size: int = 256) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), batch_size):
            batch = torch.from_numpy(ids[i:i + batch_size]).to(device)
            out.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_lstm(dataset_id: str = config.DEFAULT_DATASET_ID, epochs: int = 6, max_len: int = 300,
               batch_size: int = 64, lr: float = 2e-3, seed: int = 42, force_cpu: bool = False,
               set_production: bool = True, frames: tuple | None = None,
               progress: Callable[[str], None] | None = None) -> dict:
    import torch

    progress = progress or (lambda m: None)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if frames is None:
        df = load_prepared(dataset_id)
        frames = (get_split(df, "train"), get_split(df, "val"), get_split(df, "test"))
    train, val, test = frames
    device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
    vocab = build_vocab(train["text"])  # vocabulary from training split only
    x_tr, x_va, x_te = (encode(f["text"], vocab, max_len) for f in (train, val, test))
    y_tr = train["label"].to_numpy().astype(np.float32)
    model = _model_class()(len(vocab)).to(device)
    pos = max(1.0, y_tr.sum())
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.sqrt((len(y_tr) - pos) / pos), device=device))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    best_ap, best_state, history, t0 = -1.0, None, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(x_tr))
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            xb = torch.from_numpy(x_tr[idx]).to(device)
            yb = torch.from_numpy(y_tr[idx]).to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        val_scores = predict_lstm(model, x_va, device)
        ap = compute_metrics(val["label"], val_scores)["average_precision"] or 0
        history.append({"epoch": epoch, "train_loss": total / len(x_tr), "val_average_precision": ap})
        progress(f"LSTM epoch {epoch}: loss {total / len(x_tr):.4f} val AP {ap:.4f}")
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    val_scores, test_scores = predict_lstm(model, x_va, device), predict_lstm(model, x_te, device)
    thr = best_f1_threshold(val["label"], val_scores)
    version = f"bilstm-{timestamp_slug()}"
    out_dir = config.DL_ARTIFACTS_DIR / version
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_dir / "model_state.pt")
    (out_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    meta = {"version": version, "name": "bilstm", "kind": "lstm", "feature_set": "text", "required_inputs": [],
            "dataset_id": dataset_id, "seed": seed, "trained_at": utc_iso(), "train_seconds": round(time.time() - t0, 1),
            "train_rows": int(len(train)), "config": {"epochs": epochs, "max_len": max_len, "batch_size": batch_size,
                                                    "lr": lr, "vocab_size": len(vocab)},
            "history": history, "threshold": thr, "experimental": True,
            "val_metrics": compute_metrics(val["label"], val_scores, thr),
            "test_metrics": compute_metrics(test["label"], test_scores, thr),
            "score_type": "uncalibrated sigmoid score",
            "path": relative_to_base(out_dir / "model_state.pt"), "dir": relative_to_base(out_dir)}
    pd.DataFrame({"row_id": val["row_id"], "y_true": val["label"], "score": val_scores}).to_csv(out_dir / "val_scores.csv", index=False)
    pd.DataFrame({"row_id": test["row_id"], "y_true": test["label"], "score": test_scores}).to_csv(out_dir / "test_scores.csv", index=False)
    write_json(out_dir / "metrics.json", {**meta, "test_curves": curve_points(test["label"], test_scores)})
    registry.register_model(meta)
    if set_production:
        registry.set_production("lstm", version)
    return meta


def load_lstm(meta: dict, force_cpu: bool = False):
    import torch

    folder = config.BASE_DIR / meta["dir"]
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
    model = _model_class()(len(vocab)).to(device)
    model.load_state_dict(torch.load(folder / "model_state.pt", map_location=device, weights_only=True))
    model.eval()
    return model, vocab, device, int(meta["config"]["max_len"])
