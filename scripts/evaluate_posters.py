"""Compare the two ways of judging a poster on the held-out *test* posters:
  1. CNN on the image pixels (experimental), and
  2. Tesseract OCR -> the production text models (what the Poster Check page uses).
Writes reports/evaluations/poster_comparison.json.
Run: .venv\\Scripts\\python scripts\\evaluate_posters.py
"""
import json

import _bootstrap  # noqa: F401  (adds the project root to sys.path)
import numpy as np

import config
from src.documents.ocr import run_ocr, tesseract_status
from src.evaluation.metrics import compute_metrics
from src.models.predict import ModelManager
from src.models.train_cnn import CLASSES, load_cnn_meta, score_image
from src.services.detection_service import analyze

if not tesseract_status()["available"]:
    raise SystemExit("Tesseract OCR is required for this comparison.")
files = [(p, label) for label, cls in enumerate(CLASSES)
         for p in sorted((config.IMAGE_DATASET_DIR / cls).glob("test_*.jpg"))]
manager = ModelManager()
y, cnn, text, ocr_conf = [], [], [], []
for i, (path, label) in enumerate(files, 1):
    data = path.read_bytes()
    ocr = run_ocr(data, "eng")
    result = analyze({"description": ocr.text if ocr.success else "", "display_title": "poster"}, "screenshot",
                     "hybrid", manager, persist=False)
    y.append(label)
    text.append(result["decision"]["model_score"] or 0.0)
    cnn.append(score_image(data)["score"])
    ocr_conf.append(ocr.mean_confidence or 0)
    if i % 50 == 0:
        print(f"{i}/{len(files)} posters")
y = np.asarray(y)
meta = load_cnn_meta()
text_threshold = float(result["decision"]["threshold"] or 0.5)  # the hybrid profile's validation threshold
report = {
    "test_posters": int(len(y)), "fraudulent": int(y.sum()),
    "mean_ocr_confidence": round(float(np.mean(ocr_conf)), 1),
    "cnn_image": compute_metrics(y, np.asarray(cnn), meta["threshold"]),
    "ocr_plus_text_models": compute_metrics(y, np.asarray(text), text_threshold),
    "note": "Synthetic posters rendering real EMSCAD test-split text with label-independent styles.",
}
out = config.EVALUATION_REPORTS_DIR / "poster_comparison.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
for name in ("cnn_image", "ocr_plus_text_models"):
    m = report[name]
    print(f"{name:22s} AP {m['average_precision']:.3f}  ROC-AUC {m['roc_auc']:.3f}  precision {m['precision']:.3f}  "
          f"recall {m['recall']:.3f}  F1 {m['f1']:.3f}")
print(f"mean OCR confidence {report['mean_ocr_confidence']}% · saved {out}")
