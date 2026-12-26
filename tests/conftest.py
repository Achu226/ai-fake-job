"""Test configuration: every test runs against an isolated temporary project directory and
database, so the real models, registry and app database are never touched."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="fraudtest_")).resolve()  # like config.BASE_DIR; CI temp is a short 8.3 path
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["PRIVACY_HASH_KEY"] = "unit-test-key"
os.environ.pop("ADMIN_ACCESS_CODE", None)
os.environ["FRAUDAPP_OFFLINE"] = "1"  # no RDAP/network lookups from tests

import config  # noqa: E402

config.BASE_DIR = _TMP
config.DATA_DIR = _TMP / "data"
config.RAW_DIR = config.DATA_DIR / "raw"
config.UPLOADS_DIR = config.RAW_DIR / "uploads"
config.PROCESSED_DIR = config.DATA_DIR / "processed"
config.EXTERNAL_TEST_DIR = config.DATA_DIR / "external_test"
config.REVIEWED_LABELS_DIR = config.DATA_DIR / "reviewed_labels"
config.REFERENCE_LOGOS_DIR = config.DATA_DIR / "reference_logos"
config.IMAGE_DATASET_DIR = config.DATA_DIR / "images"
config.EVIDENCE_DIR = config.DATA_DIR / "evidence"
config.ARTIFACTS_DIR = _TMP / "artifacts"
config.ML_ARTIFACTS_DIR = config.ARTIFACTS_DIR / "ml"
config.DL_ARTIFACTS_DIR = config.ARTIFACTS_DIR / "dl"
config.HYBRID_ARTIFACTS_DIR = config.ARTIFACTS_DIR / "hybrid"
config.REGISTRY_PATH = config.ARTIFACTS_DIR / "registry.json"
config.RUNTIME_SETTINGS_PATH = config.ARTIFACTS_DIR / "runtime_settings.json"
config.REPORTS_DIR = _TMP / "reports"
config.EVALUATION_REPORTS_DIR = config.REPORTS_DIR / "evaluations"
config.EXPERIMENT_REPORTS_DIR = config.REPORTS_DIR / "experiments"
config.EXPORT_REPORTS_DIR = config.REPORTS_DIR / "exports"
config.ALL_DIRS = [config.RAW_DIR, config.UPLOADS_DIR, config.PROCESSED_DIR, config.EXTERNAL_TEST_DIR,
                   config.REVIEWED_LABELS_DIR, config.REFERENCE_LOGOS_DIR, config.EVIDENCE_DIR,
                   config.ML_ARTIFACTS_DIR, config.DL_ARTIFACTS_DIR, config.HYBRID_ARTIFACTS_DIR,
                   config.EVALUATION_REPORTS_DIR, config.EXPERIMENT_REPORTS_DIR, config.EXPORT_REPORTS_DIR]
config.ensure_directories()

from tests.synthetic import make_synthetic  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_df():
    return make_synthetic()


@pytest.fixture(scope="session")
def trained(synthetic_df):
    """Prepare the synthetic dataset and train all ML models once per test session."""
    from src.data.splitting import SplitConfig
    from src.data.store import prepare_dataset_store
    from src.models.hybrid_model import build_profiles
    from src.models.train_ml import available_models, train_ml_models

    path = config.RAW_DIR / "synthetic.csv"
    synthetic_df.to_csv(path, index=False)
    prepare_dataset_store(path, "synthetic", SplitConfig(0.2, 0.2, 7, group_aware=True, near_duplicate_threshold=0.95))
    summary = train_ml_models("synthetic", available_models(), seed=7)
    profiles = build_profiles()
    return {"summary": summary, "profiles": profiles, "dataset_id": "synthetic", "csv": path}
