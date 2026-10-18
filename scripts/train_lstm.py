"""Train the experimental BiLSTM text model on the prepared split.

    .venv\\Scripts\\python scripts\\train_lstm.py --epochs 6
"""
import argparse

import _bootstrap  # noqa: F401

import config
from src.models.hybrid_model import build_profiles
from src.models.train_lstm import train_lstm


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-id", default=config.DEFAULT_DATASET_ID)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--seed", type=int, default=config.load_settings()["random_seed"])
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    meta = train_lstm(a.dataset_id, epochs=a.epochs, seed=a.seed, force_cpu=a.cpu, progress=lambda m: print(m, flush=True))
    print(f"BiLSTM test AP {meta['test_metrics']['average_precision']:.4f}", flush=True)
    build_profiles()
    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
