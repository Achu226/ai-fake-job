"""CNN job-poster image classifier (experimental).

No public labeled dataset of fake vs real job-poster *images* exists, so the default data is
the synthetic poster set from ``scripts/make_poster_dataset.py``: real EMSCAD text rendered
with label-independent styles. File names ``{train,val,test}_<row_id>.jpg`` carry the EMSCAD
split, so the CNN is tuned on val and scored on postings no model saw in training. Folders of
real posters without a split prefix fall back to a random stratified 70/15/15 split.

The CNN is a research baseline and is not used for verdicts: on synthetic posters whose design
is independent of the label, pixels alone carry almost no signal (see scripts/evaluate_posters.py).
Posters are judged by OCR + the text models instead.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import config
from src.evaluation.metrics import best_f1_threshold, compute_metrics
from src.utils.metrics_helpers import timestamp_slug, utc_iso, write_json

MIN_IMAGES_PER_CLASS = 100
CLASSES = ("genuine", "fraudulent")
EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SPLITS = ("train", "val", "test")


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

    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]

    return nn.Sequential(*block(1, 16), *block(16, 32), *block(32, 64), *block(64, 96),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(96, 1))


def _to_array(img, size: int) -> np.ndarray:
    return np.asarray(img.convert("L").resize((size, size)), dtype=np.uint8)


def _load_images(root: Path, size: int):
    """Images as uint8 (memory: ~2.6k posters x 192^2 = 96 MB) plus labels and split names."""
    from PIL import Image

    xs, ys, splits = [], [], []
    for label, cls in enumerate(CLASSES):
        for p in sorted((root / cls).glob("*")):
            if p.suffix.lower() in EXTS:
                with Image.open(p) as img:
                    xs.append(_to_array(img, size))
                ys.append(label)
                splits.append(p.stem.split("_", 1)[0])
    return np.stack(xs)[:, None], np.asarray(ys, dtype=np.float32), np.asarray(splits)


def _assign_splits(y, file_splits, seed):
    if set(file_splits) <= set(SPLITS) and all(s in set(file_splits) for s in SPLITS):
        return file_splits
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.3, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    out = np.empty(len(y), dtype=object)
    out[tr], out[va], out[te] = "train", "val", "test"
    return out


def _predict(model, x, device, batch=128):
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).to(device).float() / 255.0
            out.append(torch.sigmoid(model(xb).squeeze(-1)).cpu().numpy())
    return np.concatenate(out)


def train_cnn(root: Path | None = None, epochs: int = 15, size: int = 192, seed: int = 42,
              min_per_class: int = MIN_IMAGES_PER_CLASS, output_dir: Path | None = None) -> dict:
    root = root or config.IMAGE_DATASET_DIR
    status = dataset_status(root)
    if any(v < min_per_class for v in status["counts"].values()):
        raise InsufficientDataError(f"Need >= {min_per_class} labeled images per class in {root}; "
                                    f"found {status['counts']}")
    import torch
    from sklearn.metrics import average_precision_score

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y, file_splits = _load_images(root, size)
    split = _assign_splits(y, file_splits, seed)
    tr, va, te = (np.where(split == s)[0] for s in SPLITS)
    model = _small_cnn().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pos_weight = torch.tensor([(y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())], device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best = {"ap": -1.0}
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), 32):
            b = order[i:i + 32]
            if len(b) < 2:  # BatchNorm needs two samples
                continue
            xb = torch.from_numpy(x[b]).to(device).float() / 255.0
            yb = torch.from_numpy(y[b]).to(device)
            opt.zero_grad()
            loss_fn(model(xb).squeeze(-1), yb).backward()
            opt.step()
        val_ap = float(average_precision_score(y[va], _predict(model, x[va], device)))
        if val_ap > best["ap"]:  # keep the epoch that is best on validation, never on test
            best = {"ap": val_ap, "epoch": epoch + 1,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    val_scores, test_scores = _predict(model, x[va], device), _predict(model, x[te], device)
    threshold = best_f1_threshold(y[va], val_scores)
    out_dir = output_dir or (config.DL_ARTIFACTS_DIR / f"cnn-{timestamp_slug()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best["state"], out_dir / "cnn_state.pt")
    meta = {"kind": "cnn", "trained_at": utc_iso(), "train_seconds": round(time.time() - t0, 1), "device": device,
            "size": size, "epochs": epochs, "best_epoch": best["epoch"], "threshold": threshold,
            "counts": status["counts"], "split_sizes": {s: int((split == s).sum()) for s in SPLITS},
            "split_source": "file names (EMSCAD split)" if split is file_splits else "random stratified",
            "val_metrics": compute_metrics(y[va], val_scores, threshold),
            "test_metrics": compute_metrics(y[te], test_scores, threshold)}
    write_json(out_dir / "metrics.json", meta)
    return meta


# ---------------------------------------------------------------- inference
_cache: dict = {}


def latest_cnn_dir() -> Path | None:
    dirs = sorted(p for p in config.DL_ARTIFACTS_DIR.glob("cnn-*") if (p / "cnn_state.pt").exists())
    return dirs[-1] if dirs else None


def load_cnn_meta() -> dict | None:
    import json

    d = latest_cnn_dir()
    return json.loads((d / "metrics.json").read_text(encoding="utf-8")) if d else None


def score_image(image: bytes) -> dict | None:
    """Fraud score of one poster image from the latest trained CNN, or None if none is trained."""
    import io

    import torch
    from PIL import Image

    d = latest_cnn_dir()
    if d is None:
        return None
    if _cache.get("dir") != d:
        meta = load_cnn_meta()
        model = _small_cnn()
        model.load_state_dict(torch.load(d / "cnn_state.pt", map_location="cpu", weights_only=True))
        _cache.update(dir=d, model=model.eval(), meta=meta)
    meta = _cache["meta"]
    with Image.open(io.BytesIO(image)) as img:
        x = _to_array(img, meta["size"])[None, None]
    score = float(_predict(_cache["model"], x, "cpu")[0])
    return {"score": score, "threshold": meta["threshold"], "version": d.name,
            "test_ap": meta["test_metrics"].get("average_precision")}
