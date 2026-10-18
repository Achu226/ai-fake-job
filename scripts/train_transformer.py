"""Fine-tune DistilBERT (or another Hugging Face encoder) on the prepared split.

Requires the dataset to be prepared first (scripts/train_baseline.py). Examples:
    .venv\\Scripts\\python scripts\\train_transformer.py
    .venv\\Scripts\\python scripts\\train_transformer.py --epochs 2 --batch-size 8 --max-length 192
    .venv\\Scripts\\python scripts\\train_transformer.py --cpu --max-train-samples 2000
"""
import argparse

import _bootstrap  # noqa: F401

import config
from src.models.hybrid_model import build_profiles
from src.models.train_transformer import DependencyError, TransformerConfig, train_transformer
from src.services.training_service import record_training_summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-id", default=config.DEFAULT_DATASET_ID)
    p.add_argument("--model-name")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--max-length", type=int)
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--grad-accum-steps", type=int)
    p.add_argument("--max-train-samples", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-production", action="store_true")
    a = p.parse_args()
    cfg = TransformerConfig.from_settings(model_name=a.model_name, epochs=a.epochs, batch_size=a.batch_size,
                                          max_length=a.max_length, learning_rate=a.learning_rate,
                                          grad_accum_steps=a.grad_accum_steps,
                                          max_train_samples=a.max_train_samples, seed=a.seed,
                                          force_cpu=a.cpu or None)
    try:
        meta = train_transformer(a.dataset_id, cfg, set_production=not a.no_production,
                                 progress=lambda m: print(m, flush=True))
    except DependencyError as exc:
        raise SystemExit(f"ERROR: {exc}")
    record_training_summary({"dataset_id": a.dataset_id, "seed": cfg.seed,
                             "comparison": [{"version": meta["version"]}],
                             "selected": {"dl": meta["version"]}}, kind="dl")
    print("Rebuilding scoring profiles (calibration + hybrid weights on validation)...", flush=True)
    for pid, prof in build_profiles()["profiles"].items():
        if prof.get("available"):
            m = prof["test_metrics"]
            print(f"profile {pid}: weights={prof['weights']} test AP={m['average_precision']:.3f} "
                  f"P={m['precision']:.3f} R={m['recall']:.3f}", flush=True)
    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
