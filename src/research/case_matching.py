"""Privacy-safe scam case matching.

Two documented methods:
  1. Exact identifier match - normalised e-mails, phones, domains and company names are
     compared via keyed HMAC-SHA256 hashes (see security/privacy.py). Raw identifiers are
     not stored. Keyed hashes of predictable values can be confirmed by anyone holding the
     key through guessing; this is pseudonymisation, not anonymisation.
  2. Text similarity - TF-IDF cosine similarity between redacted job descriptions, computed
     locally (no external API).
A match means "possibly related" only. Similar text does not prove that two companies are
the same or that either is fraudulent.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data.preprocessing import clean_text
from src.database import repository as repo

IDENTIFIER_CONFIDENCE = {"email": 0.9, "phone": 0.85, "domain": 0.7, "company": 0.5}
IDENTIFIER_REASON = {"email": "Same contact e-mail address (keyed-hash match)",
                     "phone": "Same contact phone number (keyed-hash match)",
                     "domain": "Same website / link domain (keyed-hash match)",
                     "company": "Same normalised company name (keyed-hash match)"}
SIMILARITY_MIN = 0.35
MAX_CORPUS = 5000


def _confidence_label(score: float) -> str:
    return "High" if score >= 0.8 else "Medium" if score >= 0.55 else "Low"


def similar_texts(query_text: str, corpus: list[dict], top_k: int = 10,
                  min_score: float = SIMILARITY_MIN) -> list[tuple[dict, float]]:
    docs = [clean_text(d["redacted_text"]) for d in corpus]
    if not docs:
        return []
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english")
    try:
        matrix = vec.fit_transform(docs + [clean_text(query_text)])
    except ValueError:  # empty vocabulary
        return []
    sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    order = np.argsort(sims)[::-1][:top_k]
    return [(corpus[i], float(sims[i])) for i in order if sims[i] >= min_score]


def find_related(submission_id: str, query_text: str, fingerprints: list[dict], top_k: int = 10,
                 persist: bool = True) -> list[dict]:
    matches: dict[str, dict] = defaultdict(lambda: {"reasons": [], "score": 0.0, "methods": set()})
    for fp in repo.fingerprints_by_hash([f["keyed_hash"] for f in fingerprints], exclude_submission=submission_id):
        m = matches[fp["submission_id"]]
        conf = IDENTIFIER_CONFIDENCE.get(fp["kind"], 0.5)
        m["reasons"].append(f"{IDENTIFIER_REASON.get(fp['kind'], fp['kind'])}: {fp['masked_value']}")
        m["score"] = max(m["score"], conf)
        m["methods"].add("keyed_hash")
    corpus = [s for s in repo.list_submissions(MAX_CORPUS) if s["id"] != submission_id]
    for sub, sim in similar_texts(query_text, corpus, top_k):
        m = matches[sub["id"]]
        m["reasons"].append(f"Description text similarity {sim:.2f} (TF-IDF cosine)")
        m["score"] = max(m["score"], sim)
        m["methods"].add("text_similarity")
    by_id = {s["id"]: s for s in corpus}
    results = []
    for sid, m in matches.items():
        sub = by_id.get(sid) or repo.get_submission(sid)
        if not sub:
            continue
        results.append({"matched_submission_id": sid, "listing_id": sub["listing_id"], "title": sub["title"],
                        "company": sub.get("company_name_masked"), "submitted_at": sub["created_at"],
                        "score": round(m["score"], 3), "confidence": _confidence_label(m["score"]),
                        "methods": sorted(m["methods"]), "reasons": m["reasons"]})
    results.sort(key=lambda r: r["score"], reverse=True)
    results = results[:top_k]
    if persist:
        for r in results:
            repo.add_related_match(submission_id=submission_id, matched_submission_id=r["matched_submission_id"],
                                   method="+".join(r["methods"]), score=r["score"], reasons=r["reasons"])
    return results


def search_cases(query_text: str, identifiers: list[dict] | None = None, top_k: int = 15) -> list[dict]:
    """Ad-hoc search (not persisted) by free text and/or identifiers."""
    return find_related("__search__", query_text, identifiers or [], top_k=top_k, persist=False)
