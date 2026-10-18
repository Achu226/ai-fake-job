"""CNN screenshot classifier - pipeline only, NOT operational in this project.

No suitable labeled dataset of fraudulent vs genuine job-advertisement *images* is
available, so no CNN has been trained and the application never uses one for
predictions. This module provides the training pipeline so it can be used once a
dataset exists at ``data/images/fraudulent/*`` and ``data/images/genuine/*``
(at least ``MIN_IMAGES_PER_CLASS`` per class). Screenshot analysis in the app uses OCR
+ the text models instead.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import config
from src.evaluation.metrics import compute_metrics
from src.utils.metrics_helpers import timestamp_slug, utc_iso, write_json

MIN_IMAGES_PER_CLASS = 100
CLASSES = ("genuine", "fraudulent")
EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class InsufficientDataError(RuntimeError):
    pass


def dataset_status(root: Path | None = None) -> dict:
    root = root or config.IMAGE_DATASET_DIR
    counts = {c: len([p for p in (root / c).glob("*") if p.suffix.lower() in EXTS]) if (root / c).exists() else 0
              for c in CLASSES}
    return {"root": str(root), "counts": counts,
            "ready": all(v >= MIN_IMAGES_PER_CLASS for v in counts.values()),
            "min_per_class": MIN_IMAGES_PER_CLASS}


def _small_cnn():
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))


def _load_images(root: Path, size: int):
    from PIL import Image

    xs, ys = [], []
    for label, cls in enumerate(CLASSES):
        for p in sorted((root / cls).glob("*")):
            if p.suffix.lower() in EXTS:
                img = Image.open(p).convert("L").resize((size, size))
                xs.append(np.asarray(img, dtype=np.float32) / 255.0)
                ys.append(label)
    return np.stack(xs)[:, None], np.asarray(ys, dtype=np.float32)


def train_cnn(root: Path | None = None, epochs: int = 10, size: int = 128, seed: int = 42,
              min_per_class: int = MIN_IMAGES_PER_CLASS, output_dir: Path | None = None) -> dict:
    root = root or config.IMAGE_DATASET_DIR
    status = dataset_status(root)
    if any(v < min_per_class for v in status["counts"].values()):
        raise InsufficientDataError(f"Need >= {min_per_class} labeled images per class in {root}; "
                                    f"found {status['counts']}")
    import torch
    from sklearn.model_selection import train_test_split

    torch.manual_seed(seed)
    x, y = _load_images(root, size)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)
    model = _small_cnn()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for i in range(0, len(x_tr), 32):
            xb, yb = torch.from_numpy(x_tr[i:i + 32]), torch.from_numpy(y_tr[i:i + 32])
            opt.zero_grad()
            loss_fn(model(xb).squeeze(-1), yb).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(torch.from_numpy(x_te)).squeeze(-1)).numpy()
    out_dir = output_dir or (config.DL_ARTIFACTS_DIR / f"cnn-{timestamp_slug()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "cnn_state.pt")
    meta = {"kind": "cnn", "trained_at": utc_iso(), "train_seconds": round(time.time() - t0, 1),
            "counts": status["counts"], "test_metrics": compute_metrics(y_te, scores, 0.5),
            "note": "Random stratified 75/25 split of the image folder; not registered for inference."}
    write_json(out_dir / "metrics.json", meta)
    return meta
