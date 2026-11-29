"""Train the experimental CNN on job-poster images (data/images/{genuine,fraudulent}).

Make the synthetic posters first:  .venv\\Scripts\\python scripts\\make_poster_dataset.py
Then:                              .venv\\Scripts\\python scripts\\train_poster_cnn.py
"""
import argparse

import _bootstrap  # noqa: F401  (adds the project root to sys.path)

from src.models.train_cnn import train_cnn

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--size", type=int, default=192)
args = p.parse_args()
meta = train_cnn(epochs=args.epochs, size=args.size)
t = meta["test_metrics"]
print(f"CNN on {meta['device']} · {meta['split_sizes']} ({meta['split_source']}) · best epoch {meta['best_epoch']}")
print(f"test AP {t['average_precision']:.3f}  ROC-AUC {t['roc_auc']:.3f}  precision {t['precision']:.3f}  "
      f"recall {t['recall']:.3f}  F1 {t['f1']:.3f}  (threshold {meta['threshold']:.3f} from validation)")
