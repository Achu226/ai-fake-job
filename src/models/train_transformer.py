"""DistilBERT/BERT fine-tuning for binary fake-job classification (PyTorch + Transformers).

* Uses the same prepared train/val/test split as the ML models (``data/processed/<id>``).
* GPU (CUDA, mixed precision) when available, CPU fallback.
* Class-weighted cross-entropy for the imbalanced labels.
* Validation each epoch; best checkpoint (validation AP) saved with ``save_pretrained``
  in safetensors format; early stopping with ``patience``.
* Reproducible seeds; JSONL training log.

Model weights are downloaded from the Hugging Face Hub only when this training is
explicitly started (never at application start-up).
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

import config
from src.data.store import get_split, load_prepared
from src.evaluation.metrics import best_f1_threshold, compute_metrics, curve_points
from src.models import registry
from src.utils.logging_config import get_logger
from src.utils.metrics_helpers import timestamp_slug, utc_iso, write_json
from src.utils.paths import relative_to_base

log = get_logger("train_transformer")


class DependencyError(RuntimeError):
    pass


@dataclass
class TransformerConfig:
    model_name: str = "distilbert-base-uncased"
    max_length: int = 256
    batch_size: int = 16
    eval_batch_size: int = 64
    epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    grad_accum_steps: int = 1
    patience: int = 2
    seed: int = 42
    max_train_samples: int | None = None  # for quick experiments; None = full training split
    force_cpu: bool = False
    fp16: bool = True

    @classmethod
    def from_settings(cls, **overrides) -> "TransformerConfig":
        settings = config.load_settings()
        base = {**settings["transformer"], "seed": settings["random_seed"]}
        base.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**{k: v for k, v in base.items() if k in cls.__dataclass_fields__})


def _require():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        raise DependencyError("PyTorch and transformers are required: pip install torch transformers") from exc


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_info(force_cpu: bool = False) -> dict:
    try:
        import torch
    except ImportError:
        return {"device": "cpu", "cuda_available": False, "torch": None}
    cuda = torch.cuda.is_available() and not force_cpu
    info = {"device": "cuda" if cuda else "cpu", "cuda_available": torch.cuda.is_available(),
            "torch": torch.__version__}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({"gpu_name": props.name, "gpu_memory_gb": round(props.total_memory / 1024 ** 3, 1)})
    return info


class _Encoded:
    def __init__(self, encodings: dict, labels: np.ndarray | None):
        self.encodings, self.labels = encodings, labels

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[i])
        return item


def predict_texts(model, tokenizer, texts: list[str], device, max_length: int = 256,
                  batch_size: int = 64) -> np.ndarray:
    """Fraud-class probabilities from a fine-tuned sequence classifier (batched, no grad)."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tokenizer(texts[i:i + batch_size], truncation=True, max_length=max_length,
                              padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch).logits
            out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_transformer(dataset_id: str = config.DEFAULT_DATASET_ID, cfg: TransformerConfig | None = None,
                      set_production: bool = True, progress: Callable[[str], None] | None = None) -> dict:
    _require()
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              get_linear_schedule_with_warmup)

    progress = progress or (lambda m: None)
    cfg = cfg or TransformerConfig.from_settings()
    set_seed(cfg.seed)
    dev = device_info(cfg.force_cpu)
    device = torch.device(dev["device"])
    use_amp = cfg.fp16 and device.type == "cuda"
    progress(f"Device: {dev}")

    df = load_prepared(dataset_id)
    train, val, test = get_split(df, "train"), get_split(df, "val"), get_split(df, "test")
    if cfg.max_train_samples and cfg.max_train_samples < len(train):
        from sklearn.model_selection import train_test_split

        train, _ = train_test_split(train, train_size=cfg.max_train_samples, stratify=train["label"],
                                    random_state=cfg.seed)
        train = train.reset_index(drop=True)
    progress(f"Train {len(train):,} / val {len(val):,} / test {len(test):,} rows")

    version = f"{cfg.model_name.split('/')[-1]}-{timestamp_slug()}"
    out_dir = config.DL_ARTIFACTS_DIR / version
    ckpt_dir = out_dir / "checkpoint"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "training_log.jsonl"

    progress(f"Loading tokenizer and model '{cfg.model_name}' (downloads on first use)")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=2).to(device)

    def encode(frame):
        return tokenizer(frame["dl_text"].tolist(), truncation=True, max_length=cfg.max_length)

    collator = DataCollatorWithPadding(tokenizer)
    gen = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(_Encoded(encode(train), train["label"].to_numpy()), batch_size=cfg.batch_size,
                              shuffle=True, collate_fn=collator, generator=gen)
    pos = max(1, int(train["label"].sum()))
    neg = len(train) - pos
    class_weights = torch.tensor([1.0, math.sqrt(neg / pos)], dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    params = [{"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
               "weight_decay": cfg.weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
               "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate)
    total_steps = math.ceil(len(train_loader) / cfg.grad_accum_steps) * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_ap, best_epoch, bad_epochs, history = -1.0, -1, 0, []
    t_start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running, steps = 0.0, 0
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader, 1):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels) / cfg.grad_accum_steps
            scaler.scale(loss).backward()
            if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
            running += loss.item() * cfg.grad_accum_steps
            steps += 1
            if step % 100 == 0:
                progress(f"epoch {epoch} step {step}/{len(train_loader)} loss {running / steps:.4f}")
        val_scores = predict_texts(model, tokenizer, val["dl_text"].tolist(), device, cfg.max_length,
                                   cfg.eval_batch_size)
        val_m = compute_metrics(val["label"], val_scores, 0.5)
        entry = {"epoch": epoch, "train_loss": running / max(1, steps), "val_average_precision":
                 val_m["average_precision"], "val_f1_at_0_5": val_m["f1"], "elapsed_s": round(time.time() - t_start, 1),
                 "time": utc_iso()}
        history.append(entry)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        progress(f"epoch {epoch}: loss {entry['train_loss']:.4f} val AP {entry['val_average_precision']:.4f}")
        if (val_m["average_precision"] or 0) > best_ap:
            best_ap, best_epoch, bad_epochs = val_m["average_precision"], epoch, 0
            model.save_pretrained(ckpt_dir, safe_serialization=True)
            tokenizer.save_pretrained(ckpt_dir)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                progress("Early stopping")
                break

    progress(f"Reloading best checkpoint (epoch {best_epoch}) for final scoring")
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    val_scores = predict_texts(model, tokenizer, val["dl_text"].tolist(), device, cfg.max_length, cfg.eval_batch_size)
    test_scores = predict_texts(model, tokenizer, test["dl_text"].tolist(), device, cfg.max_length, cfg.eval_batch_size)
    thr = best_f1_threshold(val["label"], val_scores)
    meta = {
        "version": version, "name": cfg.model_name, "kind": "dl", "feature_set": "text",
        "required_inputs": [], "dataset_id": dataset_id, "seed": cfg.seed, "trained_at": utc_iso(),
        "train_seconds": round(time.time() - t_start, 1), "train_rows": int(len(train)), "config": asdict(cfg),
        "device": dev, "best_epoch": best_epoch, "history": history, "threshold": thr,
        "val_metrics": compute_metrics(val["label"], val_scores, thr),
        "test_metrics": compute_metrics(test["label"], test_scores, thr),
        "test_metrics_at_0_5": compute_metrics(test["label"], test_scores, 0.5),
        "score_type": "uncalibrated softmax score",
        "path": relative_to_base(ckpt_dir), "dir": relative_to_base(out_dir),
    }
    pd.DataFrame({"row_id": val["row_id"], "y_true": val["label"], "score": val_scores}).to_csv(
        out_dir / "val_scores.csv", index=False)
    pd.DataFrame({"row_id": test["row_id"], "y_true": test["label"], "score": test_scores}).to_csv(
        out_dir / "test_scores.csv", index=False)
    write_json(out_dir / "metrics.json", {**meta, "test_curves": curve_points(test["label"], test_scores)})
    registry.register_model(meta)
    if set_production:
        registry.set_production("dl", version)
    progress(f"Done: test AP {meta['test_metrics']['average_precision']:.4f}")
    return meta


def load_transformer(path: Path, force_cpu: bool = False):
    """Load a saved checkpoint for inference. Raises DependencyError / FileNotFoundError."""
    _require()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = Path(path)
    if not (path / "config.json").exists():
        raise FileNotFoundError("Transformer checkpoint not found")
    device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
    model.eval()
    return model, tokenizer, device
