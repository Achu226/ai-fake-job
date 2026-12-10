"""Indian scam-message model (English, Hindi in Devanagari, romanised Hinglish).

Data (in data/raw/indian_scam/):
  train  IndiaScam-9 train.jsonl (1,829, synthetic, CC-BY-4.0) + tri-fraud-alerts-india (150, MIT)
  bench  IndiaScam-Bench-2026 testset.jsonl (467, real public SMS relabelled + hand-written; different provenance)
The bench is split 50/50 (stratified): one half picks the model and threshold, the other half is the untouched
final test. Candidates: TF-IDF + Logistic Regression, TF-IDF + calibrated linear SVM, fine-tuned MuRIL
(Google's BERT for Indian languages), the ML+DL average, and the existing EMSCAD job-ad hybrid as a baseline.

Run:  python -m src.models.train_message
"""
from __future__ import annotations

import json
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

import config
from src.models.train_transformer import device_info, predict_texts, set_seed
from src.utils.metrics_helpers import utc_iso

DATA = config.RAW_DIR / "indian_scam"
OUT = config.ARTIFACTS_DIR / "message"
LEGIT = {"legit_safe", "legit_promo"}
DL_NAME = "google/muril-base-cased"
SEED = 42
HF = "https://huggingface.co/datasets"
FILES = {"indiascam9_train.jsonl": f"{HF}/ArnabSaha1996/indiascam-9/resolve/main/train.jsonl",
         "indiascam9_testset.jsonl": f"{HF}/ArnabSaha1996/indiascam-9/resolve/main/testset.jsonl",
         "trifraud.csv": f"{HF}/karanverma19/tri-fraud-alerts-india/resolve/main/trilingual_fraud_consumer_protection.csv"}


def download() -> None:
    """Fetch the public datasets (Hugging Face, CC-BY-4.0 / MIT) into data/raw/indian_scam/ if missing."""
    import urllib.request

    DATA.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        if not (DATA / name).exists():
            print(f"  downloading {name}", flush=True)
            urllib.request.urlretrieve(url, DATA / name)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = pd.read_json(DATA / "indiascam9_train.jsonl", lines=True)
    tf = pd.read_csv(DATA / "trifraud.csv")
    te = pd.read_json(DATA / "indiascam9_testset.jsonl", lines=True)
    train = pd.concat([
        pd.DataFrame({"text": tr.prompt, "y": (~tr.label.isin(LEGIT)).astype(int), "register": tr.register,
                      "kind": tr.label}),
        pd.DataFrame({"text": tf.text, "y": (tf.label == "scam").astype(int), "register": tf.language,
                      "kind": tf.sub_type}),
    ], ignore_index=True)
    bench = pd.DataFrame({"text": te.prompt, "y": (~te.label.isin(LEGIT)).astype(int), "register": te.register,
                          "kind": te.label})
    return train.dropna(subset=["text"]), bench


def features() -> FeatureUnion:
    # char n-grams survive Hinglish spelling variation ("paisa/paise/pese") and homoglyph tricks
    return FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                         ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                                  sublinear_tf=True))])


def best_threshold(y, p) -> float:
    grid = np.unique(np.round(p, 4))
    return float(max(grid, key=lambda t: (f1_score(y, p >= t, zero_division=0), -abs(t - 0.5))))


def metrics(y, p, t, registers, kinds) -> dict:
    y, pred = np.asarray(y), np.asarray(p) >= t
    legit = y == 0
    out = {"threshold": round(t, 4), "average_precision": average_precision_score(y, p),
           "roc_auc": roc_auc_score(y, p), "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred), "f1": f1_score(y, pred),
           "false_alarm_rate": float(pred[legit].mean()) if legit.any() else None,
           "accuracy": float((pred == y).mean()), "by_register": {}}
    for reg in sorted(set(registers)):
        m = np.asarray(registers) == reg
        out["by_register"][reg] = {"n": int(m.sum()), "accuracy": float((pred[m] == y[m]).mean())}
    # share of each scam type caught, and share of each genuine type wrongly flagged
    out["flagged_by_type"] = {k: round(float(pred[np.asarray(kinds) == k].mean()), 4) for k in sorted(set(kinds))}
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def train_dl(train: pd.DataFrame, epochs: int = 4, lr: float = 3e-5, bs: int = 16, max_len: int = 128):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(SEED)
    device = torch.device(device_info()["device"])
    tok = AutoTokenizer.from_pretrained(DL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(DL_NAME, num_labels=2).to(device)
    texts, ys = train.text.tolist(), train.y.to_numpy()
    loader = DataLoader(list(range(len(texts))), batch_size=bs, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * epochs * len(loader)), epochs * len(loader))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx in loader:
            idx = idx.tolist()
            batch = tok([texts[i] for i in idx], truncation=True, max_length=max_len, padding=True,
                        return_tensors="pt").to(device)
            labels = torch.tensor(ys[idx], device=device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = model(**batch, labels=labels).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        print(f"  MuRIL epoch {epoch + 1}/{epochs} loss {total / len(loader):.4f}", flush=True)
    return model, tok, device


def emscad_scores(texts: list[str]) -> tuple[np.ndarray, float]:
    from src.data.preprocessing import single_record_frame
    from src.models.predict import ModelManager

    manager = ModelManager()
    frame = pd.concat([single_record_frame({"description": t, "source_type": "message"}) for t in texts],
                      ignore_index=True)
    res = manager.score(frame, "hybrid", False)
    return np.asarray(res.scores), float(res.threshold)


def main() -> dict:
    download()
    train, bench = load()
    sel, test = train_test_split(bench, test_size=0.5, stratify=bench.y, random_state=SEED)
    print(f"train {len(train)} ({train.y.mean():.0%} scam) · select {len(sel)} · test {len(test)}", flush=True)
    probs = {}  # name -> (p_select, p_test)

    for name, clf in {"tfidf_logreg": LogisticRegression(C=4, class_weight="balanced", max_iter=3000),
                      "tfidf_svm": CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=5)}.items():
        pipe = make_pipeline(features(), clf).fit(train.text, train.y)
        probs[name] = (pipe.predict_proba(sel.text)[:, 1], pipe.predict_proba(test.text)[:, 1], pipe)
        print(f"  {name} done", flush=True)

    model, tok, device = train_dl(train)
    probs["muril"] = (predict_texts(model, tok, sel.text.tolist(), device, 128),
                      predict_texts(model, tok, test.text.tolist(), device, 128), (model, tok))
    best_ml = max(("tfidf_logreg", "tfidf_svm"), key=lambda n: average_precision_score(sel.y, probs[n][0]))
    probs["hybrid_ml_muril"] = ((probs[best_ml][0] + probs["muril"][0]) / 2,
                                (probs[best_ml][1] + probs["muril"][1]) / 2, None)

    report = {"created": utc_iso(), "data": {"train": len(train), "select": len(sel), "test": len(test)},
              "models": {}}
    for name, (ps, pt, _) in probs.items():
        t = best_threshold(sel.y, ps)
        report["models"][name] = {"select": metrics(sel.y, ps, t, sel.register, sel.kind),
                                  "test": metrics(test.y, pt, t, test.register, test.kind)}
    es, t_job = emscad_scores(sel.text.tolist())
    pt, _ = emscad_scores(test.text.tolist())
    report["models"]["emscad_job_hybrid (baseline)"] = {"select": metrics(sel.y, es, t_job, sel.register, sel.kind),
                                                        "test": metrics(test.y, pt, t_job, test.register, test.kind)}

    # The baseline is not a candidate (trained on job ads). Pick the simplest model whose selection-half AP is
    # within 0.01 of the best: on ~230 rows smaller gaps are noise, and simpler is faster and lighter.
    candidates = list(probs)  # already in order of simplicity
    top = max(report["models"][n]["select"]["average_precision"] for n in candidates)
    best = next(n for n in candidates if report["models"][n]["select"]["average_precision"] >= top - 0.01)
    report["best"] = best
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    parts = {"tfidf": best if best != "muril" else None, "dl": best in ("muril", "hybrid_ml_muril")}
    if best == "hybrid_ml_muril":
        parts["tfidf"] = best_ml
    if parts["tfidf"]:
        joblib.dump(probs[parts["tfidf"]][2], OUT / "tfidf.joblib")
    if parts["dl"]:  # shortcut: MuRIL is ~950 MB; only saved when it is the chosen model
        model.save_pretrained(OUT / "muril")
        tok.save_pretrained(OUT / "muril")
    report["artifact"] = {"tfidf": parts["tfidf"], "dl": DL_NAME if parts["dl"] else None,
                          "threshold": report["models"][best]["select"]["threshold"]}
    (OUT / "meta.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({n: {k: m["test"][k] for k in ("average_precision", "f1", "precision", "recall",
                                                     "false_alarm_rate")} for n, m in report["models"].items()},
                     indent=1))
    print("BEST:", best)
    return report


if __name__ == "__main__":
    main()
