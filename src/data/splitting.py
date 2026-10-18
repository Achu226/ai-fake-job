"""Reproducible train/validation/test splitting with optional group awareness.

Group-aware mode puts exact duplicates (same normalised text) and near-duplicates
(TF-IDF cosine similarity >= threshold, e.g. re-posted scam campaigns) into the same
group, so that related advertisements never appear in both training and test data.
The grouping step is label-free.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neighbors import NearestNeighbors

from src.utils.logging_config import get_logger

log = get_logger("splitting")


@dataclass
class SplitConfig:
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    seed: int = 42
    group_aware: bool = True
    near_duplicate_threshold: float | None = 0.9

    def to_dict(self) -> dict:
        return asdict(self)


class _UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return int(i)

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def duplicate_groups(texts: pd.Series, near_threshold: float | None = 0.9) -> np.ndarray:
    """Return a group id per text. Exact duplicates always share a group."""
    texts = texts.fillna("").astype(str).reset_index(drop=True)
    n = len(texts)
    uf = _UnionFind(n)
    first_seen: dict[str, int] = {}
    for i, t in enumerate(texts):
        key = t.strip()
        if key in first_seen:
            uf.union(first_seen[key], i)
        else:
            first_seen[key] = i
    matrix = None
    if near_threshold and n > 1:
        small = n < 50  # document-frequency limits are meaningless for tiny corpora
        vec = TfidfVectorizer(min_df=1 if small else 2, max_df=1.0 if small else 0.5, stop_words="english",
                              sublinear_tf=True, max_features=60000, dtype=np.float32)
        try:
            matrix = vec.fit_transform(texts)
        except ValueError:  # empty vocabulary: only exact-duplicate grouping applies
            matrix = None
    if near_threshold and n > 1 and matrix is not None:
        nn = NearestNeighbors(radius=1.0 - near_threshold, metric="cosine", algorithm="brute")
        nn.fit(matrix)
        _, indices = nn.radius_neighbors(matrix, return_distance=True)
        for i, neigh in enumerate(indices):
            for j in neigh:
                if j != i:
                    uf.union(i, int(j))
    roots = np.array([uf.find(i) for i in range(n)])
    _, group_ids = np.unique(roots, return_inverse=True)
    return group_ids


def split_dataset(df: pd.DataFrame, cfg: SplitConfig, label_col: str = "label",
                  text_col: str = "text") -> pd.DataFrame:
    """Return a frame with columns row_id, split (train/val/test), group_id."""
    if df[label_col].isna().any():
        raise ValueError("Split requires labeled rows only")
    y = df[label_col].astype(int).to_numpy()
    idx = np.arange(len(df))
    if cfg.group_aware:
        groups = duplicate_groups(df[text_col], cfg.near_duplicate_threshold)
        n_test = max(2, round(1 / cfg.test_fraction))
        sgkf = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=cfg.seed)
        trainval_idx, test_idx = next(sgkf.split(idx, y, groups))
        inner_frac = cfg.val_fraction / (1 - len(test_idx) / len(idx))
        n_val = max(2, round(1 / inner_frac))
        sgkf2 = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=cfg.seed + 1)
        tr_rel, val_rel = next(sgkf2.split(trainval_idx, y[trainval_idx], groups[trainval_idx]))
        train_idx, val_idx = trainval_idx[tr_rel], trainval_idx[val_rel]
    else:
        groups = np.arange(len(df))
        trainval_idx, test_idx = train_test_split(idx, test_size=cfg.test_fraction, stratify=y,
                                                  random_state=cfg.seed)
        rel = cfg.val_fraction / (1 - cfg.test_fraction)
        train_idx, val_idx = train_test_split(trainval_idx, test_size=rel, stratify=y[trainval_idx],
                                              random_state=cfg.seed + 1)
    split = np.empty(len(df), dtype=object)
    split[train_idx], split[val_idx], split[test_idx] = "train", "val", "test"
    out = pd.DataFrame({"row_id": df["row_id"].to_numpy(), "split": split, "group_id": groups})
    _check_no_group_leakage(out)
    log.info("Split sizes: %s", out["split"].value_counts().to_dict())
    return out


def _check_no_group_leakage(assign: pd.DataFrame) -> None:
    per_group = assign.groupby("group_id")["split"].nunique()
    if (per_group > 1).any():
        raise AssertionError("Group leakage detected: a duplicate group spans multiple splits")


def summarize_split(df: pd.DataFrame, assign: pd.DataFrame, label_col: str = "label") -> dict:
    merged = df[["row_id", label_col]].merge(assign, on="row_id")
    summary = {}
    for name, part in merged.groupby("split"):
        summary[name] = {"rows": int(len(part)), "fraudulent": int(part[label_col].sum()),
                         "fraud_rate": float(part[label_col].mean())}
    summary["n_groups"] = int(assign["group_id"].nunique())
    return summary
