"""Train the fake recruiter-profile models (ML + DL) on the Instagram fake-account dataset.

Download the dataset first (MIT licence, 5,000 labeled profiles):
  https://huggingface.co/datasets/djsuriya19/instagram_bot_detection
into data/raw/social/instagram_fake_profiles.csv, then run:
  .venv\\Scripts\\python scripts\\train_social.py
"""
import _bootstrap  # noqa: F401  (adds the project root to sys.path)

import config
from src.social.profile import train

if not config.SOCIAL_DATASET_PATH.exists():
    raise SystemExit(f"Dataset not found: {config.SOCIAL_DATASET_PATH}")
summary = train()
print(f"{summary['rows']} rows · split {summary['split']} · best on validation: {summary['best']}")
for name, r in summary["models"].items():
    t = r["test"]
    print(f"  {name:14s} test AP {t['average_precision']:.3f}  F1 {t['f1']:.3f}  "
          f"precision {t['precision']:.3f}  recall {t['recall']:.3f}  (thr {r['threshold']:.2f})")
    if "external_instafake" in r:
        e = r["external_instafake"]
        print(f"  {'':14s} InstaFake (external) AP {e['average_precision']:.3f}  AUC {e['roc_auc']:.3f}  F1 {e['f1']:.3f}")
