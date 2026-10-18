"""Adversarial scam robustness testing with controlled, reproducible text perturbations.

Each perturbation is tagged:
  * ``harmless``   - formatting only; meaning is unchanged (case, whitespace/punctuation).
  * ``obfuscation`` - meaning preserved for a human reader, surface form changed
                      (spelling variants, synonyms, sentence order).
  * ``semantic``   - may change what the advertisement says (keyword removal); results for
                      this type are not pure robustness measurements.
Ground-truth labels are NEVER changed by perturbation.

Metrics (evaluation set = fixed sample of the test split):
  * original / modified fraud recall at the frozen decision threshold
  * prediction-change rate: share of all rows whose predicted class flips
  * evasion rate: share of frauds detected originally that are missed after perturbation
"""
from __future__ import annotations

import re
from typing import Callable

import numpy as np
import pandas as pd

from src.data.preprocessing import add_derived_text

SPELLING_VARIANTS = {
    "fee": ["f.e.e", "fe e", "phee"], "fees": ["f.e.e.s", "feez"], "payment": ["paymnt", "pay-ment", "p@yment"],
    "whatsapp": ["whats@pp", "w.h.a.t.s.a.p.p", "watsapp"], "telegram": ["telegrm", "tele gram"],
    "deposit": ["dep0sit", "depos1t"], "money": ["m0ney", "mon3y"], "earn": ["e@rn", "earrn"],
    "bank": ["b@nk", "bnk"], "account": ["acc0unt", "acct"], "registration": ["regstration", "regi$tration"],
    "urgent": ["urgnt", "urg3nt"], "income": ["inc0me", "incom"], "cash": ["ca$h", "kash"],
    "interview": ["intervw", "inter view"], "salary": ["sal@ry", "salry"],
}
SYNONYMS = {
    "fee": "charge", "fees": "charges", "payment": "remittance", "pay": "remit", "deposit": "advance",
    "money": "funds", "earn": "receive", "urgent": "time-sensitive", "immediately": "right away",
    "whatsapp": "messaging app", "telegram": "chat app", "registration": "enrolment", "guaranteed": "assured",
    "income": "returns", "bank": "financial", "cash": "funds", "easy": "simple", "home": "residence",
}
SUSPICIOUS_KEYWORDS = sorted(set(SPELLING_VARIANTS) | {"guaranteed", "immediately", "no experience", "work from home",
                                                       "data entry", "weekly", "bitcoin", "gift card", "wire"})
FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]


def _replace_words(text: str, mapping: dict[str, list | str], rng, prob: float = 1.0) -> str:
    def repl(m):
        word = m.group(0)
        options = mapping.get(word.lower())
        if options is None or rng.random() > prob:
            return word
        choice = options if isinstance(options, str) else options[int(rng.integers(len(options)))]
        return choice.upper() if word.isupper() else choice.capitalize() if word[0].isupper() else choice

    pattern = r"\b(" + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)) + r")\b"
    return re.sub(pattern, repl, text, flags=re.IGNORECASE)


def case_change(text: str, rng) -> str:
    words = text.split(" ")
    return " ".join(w.upper() if rng.random() < 0.3 else w.lower() if rng.random() < 0.5 else w for w in words)


def whitespace_punct(text: str, rng) -> str:
    out = []
    for w in text.split(" "):
        out.append(w + ("  " if rng.random() < 0.2 else ""))
        if rng.random() < 0.05:
            out.append("..." if rng.random() < 0.5 else "!!")
    return " ".join(out)


def spelling_variation(text: str, rng) -> str:
    return _replace_words(text, SPELLING_VARIANTS, rng, prob=0.9)


def synonym_replacement(text: str, rng) -> str:
    return _replace_words(text, SYNONYMS, rng, prob=1.0)


def keyword_removal(text: str, rng) -> str:
    pattern = r"\b(" + "|".join(re.escape(k) for k in sorted(SUSPICIOUS_KEYWORDS, key=len, reverse=True)) + r")\b"
    return re.sub(r"\s{2,}", " ", re.sub(pattern, "", text, flags=re.IGNORECASE))


def sentence_reorder(text: str, rng) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) < 3:
        return text
    idx = rng.permutation(len(sentences))
    return " ".join(sentences[i] for i in idx)


PERTURBATIONS: dict[str, tuple[Callable, str, str]] = {
    "case_change": (case_change, "harmless", "Random upper/lower-casing of words"),
    "whitespace_punct": (whitespace_punct, "harmless", "Extra spaces and inserted punctuation"),
    "spelling_variation": (spelling_variation, "obfuscation", "Misspellings / leetspeak of scam keywords"),
    "synonym_replacement": (synonym_replacement, "obfuscation", "Scam keywords replaced by curated synonyms"),
    "sentence_reorder": (sentence_reorder, "obfuscation", "Sentences shuffled within each field"),
    "keyword_removal": (keyword_removal, "semantic", "Obvious suspicious keywords deleted (may change meaning)"),
}


def perturb_frame(df: pd.DataFrame, name: str, seed: int = 42) -> pd.DataFrame:
    fn = PERTURBATIONS[name][0]
    rng = np.random.default_rng(seed)
    out = df.copy()
    for field in FIELDS:
        if field in out.columns:
            out[field] = [fn(str(v), rng) if isinstance(v, str) and v else v for v in out[field]]
    return add_derived_text(out.drop(columns=["text", "dl_text", "content_hash"], errors="ignore"))


def evaluation_sample(test_df: pd.DataFrame, n_genuine: int = 500, seed: int = 42) -> pd.DataFrame:
    """Fixed evaluation set: every fraudulent test row + a seeded sample of genuine rows."""
    fraud = test_df[test_df["label"] == 1]
    genuine = test_df[test_df["label"] == 0]
    genuine = genuine.sample(min(n_genuine, len(genuine)), random_state=seed)
    return pd.concat([fraud, genuine]).sort_values("row_id").reset_index(drop=True)


def run_robustness(eval_df: pd.DataFrame, score_fn: Callable[[pd.DataFrame], np.ndarray], threshold: float,
                   perturbations: list[str] | None = None, seed: int = 42, progress=None) -> dict:
    progress = progress or (lambda m: None)
    y = eval_df["label"].to_numpy().astype(int)
    base_scores = score_fn(eval_df)
    base_pred = base_scores >= threshold
    fraud = y == 1
    detected = base_pred & fraud
    rows, examples = [], []
    for name in perturbations or list(PERTURBATIONS):
        progress(f"Perturbation: {name}")
        pert = perturb_frame(eval_df, name, seed)
        scores = score_fn(pert)
        pred = scores >= threshold
        evaded = detected & ~pred
        rows.append({
            "perturbation": name, "type": PERTURBATIONS[name][1], "description": PERTURBATIONS[name][2],
            "original_fraud_recall": float(base_pred[fraud].mean()) if fraud.any() else None,
            "modified_fraud_recall": float(pred[fraud].mean()) if fraud.any() else None,
            "prediction_change_rate": float((pred != base_pred).mean()),
            "evasion_rate": float(evaded.sum() / max(1, detected.sum())),
            "evaded_count": int(evaded.sum()),
            "genuine_flip_to_fraud_rate": float((pred & ~base_pred)[~fraud].mean()) if (~fraud).any() else None,
            "mean_score_change_fraud": float((scores - base_scores)[fraud].mean()) if fraud.any() else None,
            "changed_text_share": float((pert["text"].to_numpy() != eval_df["text"].to_numpy()).mean()),
        })
        for i in np.where(evaded)[0][:3]:
            examples.append({"perturbation": name, "row_id": int(eval_df["row_id"].iloc[i]),
                             "original_score": float(base_scores[i]), "modified_score": float(scores[i]),
                             "original_excerpt": eval_df["description"].iloc[i][:300],
                             "modified_excerpt": pert["description"].iloc[i][:300]})
    return {"n_rows": int(len(eval_df)), "n_fraud": int(fraud.sum()), "threshold": float(threshold),
            "seed": seed, "baseline_detected_frauds": int(detected.sum()), "results": rows,
            "evasion_examples": examples, "row_ids": eval_df["row_id"].astype(int).tolist(),
            "definition": "Evasion rate = frauds detected on original text but missed after perturbation / "
                          "frauds detected on original text. Labels are never changed."}


def run_experiment(manager, mode: str = "ml", n_genuine: int = 500, perturbations: list[str] | None = None,
                   seed: int = 42, dataset_id: str | None = None, structured_known: bool = False, progress=None) -> dict:
    """Run robustness on the fixed test-split sample with frozen production models and save the report."""
    import config
    from src.data.store import get_split, load_prepared
    from src.database import repository as repo
    from src.utils.metrics_helpers import timestamp_slug, utc_iso, write_json
    from src.utils.paths import relative_to_base

    df = load_prepared(dataset_id or config.DEFAULT_DATASET_ID)
    eval_df = evaluation_sample(get_split(df, "test"), n_genuine, seed)
    probe = manager.score(eval_df.head(2), mode, structured_known)
    score_fn = lambda f: manager.score(f, mode, structured_known).scores  # noqa: E731
    report = run_robustness(eval_df, score_fn, probe.threshold, perturbations, seed, progress)
    report.update({"created_at": utc_iso(), "mode": mode, "profile_id": probe.profile_id,
                   "model_version": probe.model_version, "calibrated": probe.calibrated,
                   "structured_known": structured_known, "n_genuine_sampled": n_genuine})
    path = config.EXPERIMENT_REPORTS_DIR / f"adversarial_{timestamp_slug()}.json"
    write_json(path, report)
    report["report_path"] = relative_to_base(path)
    try:
        repo.record_evaluation_run(kind="adversarial", model_version=probe.model_version,
                                   metrics={"results": report["results"]}, report_path=report["report_path"])
    except Exception:
        pass
    return report


def plot_robustness(report: dict):
    from src.evaluation.metrics import _fig

    df = pd.DataFrame(report["results"])
    fig, ax = _fig((6.4, 3.8))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["original_fraud_recall"], 0.4, label="original recall", color="#94A3B8")
    ax.bar(x + 0.2, df["modified_fraud_recall"], 0.4, label="perturbed recall", color="#4338CA")
    for i, ev in enumerate(df["evasion_rate"]):
        ax.text(i + 0.2, df["modified_fraud_recall"].iloc[i] + 0.02, f"evade {ev:.0%}", ha="center", fontsize=7)
    ax.set_xticks(x, [f"{p}\n({t})" for p, t in zip(df["perturbation"], df["type"])], fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Fraud recall")
    ax.set_title("Fraud recall under text perturbations", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig
