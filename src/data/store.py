"""Prepared-dataset store: cleaned copy + fixed split assignments per dataset id.

Layout: ``data/processed/<dataset_id>/clean.parquet``, ``splits.csv``, ``meta.json``.
Every model trained on a dataset id uses exactly these splits, so ML, DL and hybrid
results are comparable and the test split never enters training.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.dataset_loader import LABEL_COLUMN, DatasetError, apply_schema_mapping, load_csv
from src.data.preprocessing import prepare_dataset
from src.data.splitting import SplitConfig, split_dataset, summarize_split
from src.data.validation import validate_dataset
from src.utils.logging_config import get_logger
from src.utils.metrics_helpers import file_sha256, read_json, utc_iso, write_json
from src.utils.paths import dataset_dir, relative_to_base

log = get_logger("store")


def prepare_dataset_store(source: Path, dataset_id: str, split_cfg: SplitConfig,
                          label_column: str = LABEL_COLUMN, mapping: dict | None = None,
                          progress=None) -> dict:
    progress = progress or (lambda msg: None)
    progress("Loading dataset")
    raw = apply_schema_mapping(load_csv(source), mapping)
    report = validate_dataset(raw, label_column)
    if not report.is_valid:
        raise DatasetError("; ".join(report.errors))
    progress("Cleaning text and structured fields")
    clean = prepare_dataset(raw, label_column)
    progress("Creating reproducible (group-aware) splits")
    assign = split_dataset(clean, split_cfg)
    out_dir = dataset_dir(dataset_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(out_dir / "clean.parquet", index=False)
    assign.to_csv(out_dir / "splits.csv", index=False)
    meta = {
        "dataset_id": dataset_id, "source_file": relative_to_base(source),
        "source_sha256": file_sha256(source), "created_at": utc_iso(),
        "label_column": label_column, "mapping": mapping or {}, "split_config": split_cfg.to_dict(),
        "split_summary": summarize_split(clean, assign), "validation": report.to_dict(),
        "rows_after_cleaning": int(len(clean)),
    }
    write_json(out_dir / "meta.json", meta)
    log.info("Prepared dataset %s (%d rows)", dataset_id, len(clean))
    return meta


def dataset_meta(dataset_id: str) -> dict | None:
    return read_json(dataset_dir(dataset_id) / "meta.json")


def list_prepared() -> list[dict]:
    from config import PROCESSED_DIR

    metas = []
    for meta_file in sorted(PROCESSED_DIR.glob("*/meta.json")):
        meta = read_json(meta_file)
        if meta:
            metas.append(meta)
    return metas


def load_prepared(dataset_id: str) -> pd.DataFrame:
    """Return the cleaned frame with a ``split`` column (train/val/test)."""
    folder = dataset_dir(dataset_id)
    if not (folder / "clean.parquet").exists() or not (folder / "splits.csv").exists():
        raise DatasetError(f"Dataset '{dataset_id}' has not been prepared. Run training preparation first.")
    clean = pd.read_parquet(folder / "clean.parquet")
    assign = pd.read_csv(folder / "splits.csv")
    return clean.merge(assign, on="row_id", how="inner")


def get_split(df: pd.DataFrame, name: str) -> pd.DataFrame:
    return df[df["split"] == name].reset_index(drop=True)
