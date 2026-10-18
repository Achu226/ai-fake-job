"""Prepare the dataset (clean + group-aware split) and train/compare the ML models.

Usage (PowerShell, from the project root):
    .venv\\Scripts\\python scripts\\train_baseline.py
    .venv\\Scripts\\python scripts\\train_baseline.py --models logreg linear_svm --no-group-split
"""
import argparse

import _bootstrap  # noqa: F401

import config
from src.data.splitting import SplitConfig
from src.data.store import dataset_meta, prepare_dataset_store
from src.models.hybrid_model import build_profiles
from src.models.train_ml import available_models, train_ml_models
from src.services.training_service import record_training_summary


def main() -> None:
    settings = config.load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(config.DEFAULT_DATASET_PATH))
    parser.add_argument("--dataset-id", default=config.DEFAULT_DATASET_ID)
    parser.add_argument("--models", nargs="*", default=None, choices=available_models())
    parser.add_argument("--seed", type=int, default=settings["random_seed"])
    parser.add_argument("--no-group-split", action="store_true")
    parser.add_argument("--reuse-split", action="store_true", help="Reuse an existing prepared split")
    args = parser.parse_args()

    config.ensure_directories()
    if not (args.reuse_split and dataset_meta(args.dataset_id)):
        split = settings["split"]
        cfg = SplitConfig(split["val_fraction"], split["test_fraction"], args.seed,
                          group_aware=not args.no_group_split,
                          near_duplicate_threshold=split["near_duplicate_threshold"])
        meta = prepare_dataset_store(config.Path(args.dataset), args.dataset_id, cfg, progress=print)
        print("Split summary:", meta["split_summary"])
    summary = train_ml_models(args.dataset_id, args.models, args.seed, progress=print)
    record_training_summary(summary)
    print("\nValidation-selected models:", summary["selected"])
    print(f"{'model':<14}{'val AP':>8}{'test AP':>9}{'test P':>8}{'test R':>8}{'test F1':>8}")
    for row in summary["comparison"]:
        print(f"{row['model']:<14}{row['val_average_precision']:>8.3f}{row['test_average_precision']:>9.3f}"
              f"{row['test_precision']:>8.3f}{row['test_recall']:>8.3f}{row['test_f1']:>8.3f}")
    profiles = build_profiles()
    for pid, prof in profiles["profiles"].items():
        if prof.get("available"):
            m = prof["test_metrics"]
            print(f"profile {pid}: threshold={prof['threshold']:.3f} test AP={m['average_precision']:.3f} "
                  f"P={m['precision']:.3f} R={m['recall']:.3f} calib={prof['calibration']['selected']}")
    print("Report:", summary["report_path"])


if __name__ == "__main__":
    main()
