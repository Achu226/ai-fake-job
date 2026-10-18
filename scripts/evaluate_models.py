"""Rebuild calibrated scoring profiles and write evaluation reports + plots.

    .venv\\Scripts\\python scripts\\evaluate_models.py                # profiles, tables, PNG plots
    .venv\\Scripts\\python scripts\\evaluate_models.py --experiments  # + research experiments (slower)
"""
import argparse
import json

import _bootstrap  # noqa: F401

import config
from src.evaluation import adversarial, cost_sensitive, cross_dataset, limited_data
from src.evaluation.metrics import plot_confusion, plot_curves
from src.models.hybrid_model import build_profiles, profile_scores
from src.models.predict import ModelManager
from src.utils.metrics_helpers import timestamp_slug, write_json


def save(fig, name):
    path = config.EVALUATION_REPORTS_DIR / name
    fig.savefig(path, bbox_inches="tight")
    print("  plot:", path.relative_to(config.BASE_DIR))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiments", action="store_true")
    p.add_argument("--adv-mode", default="hybrid", choices=["ml", "hybrid", "dl"])
    a = p.parse_args()
    config.ensure_directories()
    profiles = {k: v for k, v in build_profiles()["profiles"].items() if v.get("available")}
    if not profiles:
        raise SystemExit("No trained models. Run scripts/train_baseline.py first.")
    print(f"{'profile':<13}{'weights':<28}{'thr':>6}{'P':>7}{'R':>7}{'F1':>7}{'AP':>7}{'AUC':>7}{'FPR':>7}")
    for pid, prof in profiles.items():
        m = prof["test_metrics"]
        print(f"{pid:<13}{json.dumps(prof['weights']):<28}{prof['threshold']:>6.3f}{m['precision']:>7.3f}"
              f"{m['recall']:>7.3f}{m['f1']:>7.3f}{m['average_precision']:>7.3f}{m['roc_auc']:>7.3f}"
              f"{m['false_positive_rate']:>7.3f}")
        save(plot_confusion(m["confusion_matrix"], f"{pid} — test"), f"confusion_{pid}.png")
    curves = {pid: prof["test_curves"] for pid, prof in profiles.items()}
    save(plot_curves(curves, "pr", "Precision-recall (test)"), "pr_curves.png")
    save(plot_curves(curves, "roc", "ROC (test)"), "roc_curves.png")
    save(plot_curves(curves, "rel", "Reliability (test)"), "reliability.png")

    if not a.experiments:
        return
    settings = config.load_settings()
    best = "hybrid_text" if "hybrid_text" in profiles else next(iter(profiles))
    _, yv, sv = profile_scores(profiles[best], "val")
    _, yt, st = profile_scores(profiles[best], "test")
    cost = cost_sensitive.analyze(yv, sv, yt, st, settings["cost"]["false_negative_cost"],
                                  settings["cost"]["false_positive_cost"])
    write_json(config.EXPERIMENT_REPORTS_DIR / f"cost_sensitive_{best}_{timestamp_slug()}.json",
               {**{k: v for k, v in cost.items() if k != "sweep"}, "profile": best, "sweep": cost["sweep"].to_dict("records")})
    print("\nCost-sensitive objective comparison (test):")
    for row in cost["objective_comparison"]:
        print(f"  {row['objective']:<16} thr={row['threshold']:.3f} recall={row['test_recall']:.3f} "
              f"precision={row['test_precision']:.3f} FN={row['test_fn']} FP={row['test_fp']}")
    manager = ModelManager()
    adv = adversarial.run_experiment(manager, a.adv_mode, progress=print)
    print("\nAdversarial robustness:", adv["report_path"])
    for r in adv["results"]:
        print(f"  {r['perturbation']:<20}{r['type']:<12} recall {r['original_fraud_recall']:.3f} -> "
              f"{r['modified_fraud_recall']:.3f}  evasion {r['evasion_rate']:.3f}  change {r['prediction_change_rate']:.3f}")
    shift = cross_dataset.domain_shift_experiment(progress=print)
    if shift.get("ok"):
        print(f"\nDomain shift ({shift['source_values']}): in-domain AP {shift['in_domain_test']['average_precision']:.3f} "
              f"vs out-of-domain AP {shift['out_of_domain_test']['average_precision']:.3f}")
    ld = limited_data.run_limited_data(progress=print)
    fig = limited_data.plot_limited_data(ld)
    save(fig, "limited_data.png")
    print("Limited-data report:", ld["report_path"])


if __name__ == "__main__":
    main()
