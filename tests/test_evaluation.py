import numpy as np
import pandas as pd
import pytest

import config
from src.data.store import get_split, load_prepared
from src.evaluation import adversarial, cost_sensitive, cross_dataset, limited_data
from src.evaluation.metrics import best_f1_threshold, compute_metrics
from src.models import registry
from src.models.calibration import ScoreCalibrator, select_and_fit
from src.models.hybrid_model import combine_scores, tune_weights
from src.models.predict import ModelManager
from src.utils.metrics_helpers import file_sha256


def test_compute_metrics_known_values():
    y = [0, 0, 1, 1]
    s = [0.1, 0.6, 0.4, 0.9]
    m = compute_metrics(y, s, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["false_positive_rate"] == 0.5
    assert m["roc_auc"] == pytest.approx(0.75)


def test_metrics_single_class_safe():
    m = compute_metrics([0, 0, 0], [0.1, 0.2, 0.9])
    assert m["average_precision"] is None and m["roc_auc"] is None and "note" in m


def test_platt_calibration_preserves_ranking():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    cal = ScoreCalibrator("platt").fit(s, y)
    out = cal.transform(s)
    assert np.all(np.diff(out[np.argsort(s)]) >= -1e-12)
    _, info = select_and_fit(s, y, method="platt")
    assert info["selected"] == "platt" and set(info["cv_brier"]) == {"platt", "isotonic"}


def test_hybrid_combination_normalises_and_skips_invalid():
    combined, used = combine_scores({"ml": 0.8, "dl": None}, {"ml": 0.5, "dl": 0.5})
    assert combined == pytest.approx(0.8) and used == {"ml": 1.0}
    combined, used = combine_scores({"ml": 0.8, "dl": 0.2}, {"ml": 3, "dl": 1})
    assert combined == pytest.approx(0.65) and sum(used.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        combine_scores({"ml": float("nan")}, {"ml": 1})
    y = np.array([0, 0, 1, 1])
    w, ap = tune_weights({"ml": np.array([0.1, 0.2, 0.8, 0.9]), "dl": np.array([0.9, 0.1, 0.2, 0.3])}, y)
    assert w["ml"] > w["dl"] and ap == pytest.approx(1.0)


def test_threshold_selection_and_costs():
    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.2).astype(int)
    s = np.clip(y * 0.4 + rng.random(400) * 0.6, 0, 1)
    sweep = cost_sensitive.threshold_sweep(y, s, c_fn=10, c_fp=1)
    row = sweep.iloc[100]
    assert row["tp"] + row["fn"] == y.sum() and row["fp"] + row["tn"] == (1 - y).sum()
    assert row["expected_cost"] == 10 * row["fn"] + row["fp"]
    rec = cost_sensitive.recommend_threshold(sweep, "recall_target", recall_target=0.95)
    assert rec["recall"] >= 0.95
    res = cost_sensitive.analyze(y, s, y, s, 10, 1, "min_cost")
    assert {"fn", "fp", "false_positive_rate"} <= set(res["test_at_recommended"])
    assert len(res["objective_comparison"]) == len(cost_sensitive.OBJECTIVES)
    assert 0 < best_f1_threshold(y, s) < 1


def test_cross_dataset_does_not_fit_on_external(trained, synthetic_df):
    from tests.synthetic import make_synthetic

    reg_before = config.REGISTRY_PATH.read_text()
    model_path = config.BASE_DIR / registry.production_meta("ml_text")["path"]
    hash_before = file_sha256(model_path)
    ext = make_synthetic(150, 0.3, seed=99).rename(columns={"description": "job_text", "fraudulent": "label"})
    ext = pd.concat([ext, synthetic_df.head(10).rename(columns={"description": "job_text", "fraudulent": "label"})])
    rep = cross_dataset.evaluate_external(ext, {"description": "job_text", "fraudulent": "label"}, "fraudulent",
                                          ModelManager(), "ml", "synthetic", "unit")
    assert rep["ok"], rep
    assert rep["overlap_with_training_removed"] >= 1
    assert rep["threshold_from"] == "source validation split"
    assert {"precision", "recall", "f1", "average_precision", "roc_auc", "confusion_matrix"} <= set(rep["external_metrics"])
    assert config.REGISTRY_PATH.read_text() == reg_before and file_sha256(model_path) == hash_before
    assert (config.BASE_DIR / rep["report_path"]).exists() and (config.BASE_DIR / rep["scores_csv"]).exists()


def test_cross_dataset_rejects_bad_labels(trained):
    ext = pd.DataFrame({"description": ["a b", "c d"], "fraudulent": ["x", "y"]})
    rep = cross_dataset.evaluate_external(ext, None, "fraudulent", ModelManager(), "ml", "synthetic")
    assert not rep["ok"] and rep["errors"]


def test_domain_shift_experiment(trained):
    rep = cross_dataset.domain_shift_experiment("synthetic", "country", ["US"])
    assert rep["ok"] and "NOT an independent dataset" in rep["protocol"]
    assert rep["sizes"]["test_out"] > 0


def test_perturbations_reproducible_and_label_preserving(trained):
    test = get_split(load_prepared("synthetic"), "test")
    for name in adversarial.PERTURBATIONS:
        a = adversarial.perturb_frame(test, name, seed=5)
        b = adversarial.perturb_frame(test, name, seed=5)
        assert (a["text"] == b["text"]).all()
        assert (a["label"].to_numpy() == test["label"].to_numpy()).all()
    removed = adversarial.keyword_removal("Pay the fee on WhatsApp", np.random.default_rng(0))
    assert "fee" not in removed.lower() and "whatsapp" not in removed.lower()
    assert adversarial.PERTURBATIONS["keyword_removal"][1] == "semantic"


def test_robustness_metrics(trained):
    mm = ModelManager()
    rep = adversarial.run_experiment(mm, "ml", n_genuine=30, perturbations=["case_change", "synonym_replacement"],
                                     seed=1, dataset_id="synthetic")
    assert rep["n_fraud"] > 0 and len(rep["results"]) == 2
    for r in rep["results"]:
        for k in ("original_fraud_recall", "modified_fraud_recall", "prediction_change_rate", "evasion_rate"):
            assert 0 <= r[k] <= 1


def test_limited_data_reproducible(trained):
    kwargs = dict(sizes=(40,), few_shot_k=(5,), seeds=(0,), self_training_sizes=(40,), include_full=False)
    a = limited_data.run_limited_data("synthetic", **kwargs)
    b = limited_data.run_limited_data("synthetic", **kwargs)
    assert [r["average_precision"] for r in a["runs"]] == [r["average_precision"] for r in b["runs"]]
    protocols = {r["protocol"] for r in a["runs"]}
    assert protocols == {"subset", "few_shot", "self_training"}
    st_run = next(r for r in a["runs"] if r["protocol"] == "self_training")
    assert st_run["unlabeled"] > 0


def test_retraining_requires_approval(trained):
    from src.research.active_learning import retrain_with_verified

    with pytest.raises(PermissionError):
        retrain_with_verified("", True, "synthetic")
    with pytest.raises(PermissionError):
        retrain_with_verified("admin", False, "synthetic")
