"""Path helpers, including traversal-safe joins for user-influenced file names."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import config

_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(name: str, max_length: int = 120) -> str:
    """Reduce a user-supplied file name to a safe basename (no directories)."""
    name = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode()
    name = name.replace("\\", "/").split("/")[-1]
    name = _SAFE_CHARS.sub("_", name).strip("._")
    if not name:
        name = "file"
    stem, dot, ext = name.rpartition(".")
    if dot and len(name) > max_length:
        name = stem[: max_length - len(ext) - 1] + "." + ext
    return name[:max_length]


def safe_join(base: Path, *parts: str) -> Path:
    """Join paths and refuse anything that escapes ``base`` (path traversal)."""
    base = Path(base).resolve()
    target = base.joinpath(*parts).resolve()
    if target != base and base not in target.parents:
        raise ValueError("Path escapes the permitted directory")
    return target


def dataset_dir(dataset_id: str) -> Path:
    return safe_join(config.PROCESSED_DIR, sanitize_filename(dataset_id))


def relative_to_base(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(config.BASE_DIR).as_posix()
    except ValueError:
        return Path(path).name
