"""Glue between training code and persistence (DB records, audit) plus background jobs."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import config
from src.database import repository as repo
from src.models import registry
from src.security.audit import audit
from src.utils.metrics_helpers import read_json, timestamp_slug
from src.utils.paths import relative_to_base

JOBS_DIR = config.LOGS_DIR / "jobs"


def record_training_summary(summary: dict, kind: str = "ml", actor: str = "script") -> None:
    try:
        for row in summary.get("comparison", []):
            meta = registry.get_model_meta(row["version"])
            if meta:
                repo.record_model_version(meta)
        repo.record_training_run(kind=kind, dataset_id=summary.get("dataset_id"), status="completed",
                                 parameters={"seed": summary.get("seed")},
                                 summary={"selected": summary.get("selected"),
                                          "comparison": summary.get("comparison")},
                                 report_path=summary.get("report_path"), started_by=actor)
        audit("training_completed", actor, kind, {"selected": summary.get("selected")})
    except Exception:
        # Training artefacts are already on disk; DB bookkeeping must not fail the run.
        pass


def launch_background_job(script: str, args: list[str], actor: str = "ui") -> dict:
    """Start a long-running script (e.g. transformer training) as a separate process."""
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    allowed = {"train_transformer.py", "train_lstm.py", "evaluate_models.py", "train_baseline.py"}
    if script not in allowed:
        raise ValueError("Script not permitted")
    job_id = f"{Path(script).stem}_{timestamp_slug()}"
    log_path = JOBS_DIR / f"{job_id}.log"
    cmd = [sys.executable, str(config.BASE_DIR / "scripts" / script), *[str(a) for a in args]]
    with open(log_path, "w", encoding="utf-8") as handle:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, cwd=config.BASE_DIR,
                                creationflags=creationflags)
    audit("background_job_started", actor, job_id, {"script": script, "args": args})
    return {"job_id": job_id, "pid": proc.pid, "log": relative_to_base(log_path)}


def list_jobs() -> list[dict]:
    if not JOBS_DIR.exists():
        return []
    jobs = []
    for log in sorted(JOBS_DIR.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True):
        jobs.append({"job_id": log.stem, "log": log, "modified": log.stat().st_mtime})
    return jobs


def tail(path: Path, lines: int = 40) -> str:
    try:
        content = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except OSError:
        return ""


def latest_ml_comparison() -> dict | None:
    reports = sorted(config.EVALUATION_REPORTS_DIR.glob("ml_comparison_*.json"))
    return read_json(reports[-1]) if reports else None
