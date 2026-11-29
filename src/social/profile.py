"""Fake recruiter / social-media profile detection.

Two kinds of evidence, kept separate so the user can see both:
1. A model trained on a public labeled Instagram fake-account dataset (profile metadata only):
   Logistic Regression, Random Forest, XGBoost (ML) and a PyTorch MLP (DL), plus a hybrid
   average of XGBoost + MLP. The best on the validation split is used.
2. Recruitment-scam rules on the bio, handle and link (the dataset knows nothing about jobs).
We never scrape social networks: the user types what they see, or OCRs a screenshot.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

import config
from src.features.risk_indicators import SEVERITY_WEIGHTS, match_rules

FEATURES = ["profile pic", "nums/length username", "fullname words", "nums/length fullname", "name==username",
            "description length", "external URL", "private", "#posts", "#followers", "#follows"]
COUNT_COLS = ["#posts", "#followers", "#follows", "description length"]
BUNDLE_PATH = config.SOCIAL_ARTIFACTS_DIR / "profile_models.joblib"
METRICS_PATH = config.SOCIAL_ARTIFACTS_DIR / "metrics.json"

JOB_HANDLE = re.compile(r"(job|jobs|hiring|hire|hr|career|careers|recruit|vacanc|placement|work|earn|income)", re.I)
SHORT_LINK = re.compile(r"\b(wa\.me|chat\.whatsapp|t\.me|telegram\.me|bit\.ly|tinyurl|linktr\.ee|forms\.gle|"
                        r"goo\.gl|cutt\.ly|rb\.gy)\b", re.I)
DM_FOR_JOB = re.compile(r"\b(dm|inbox|message)\b.{0,25}\b(job|work|offer|details|apply|earn|income)\b|"
                        r"\b(job|work|earn)\b.{0,25}\b(dm|inbox)\b", re.I)


def _digit_ratio(s: str) -> float:
    s = s or ""
    return round(sum(c.isdigit() for c in s) / len(s), 2) if s else 0.0


def profile_features(username: str, full_name: str, bio: str, has_pic: bool, has_link: bool, private: bool,
                     posts: int, followers: int, follows: int) -> dict:
    username = (username or "").strip().lstrip("@")
    full_name = (full_name or "").strip()
    norm = re.sub(r"[^a-z0-9]", "", full_name.lower())
    return {"profile pic": int(bool(has_pic)), "nums/length username": _digit_ratio(username),
            "fullname words": len(full_name.split()), "nums/length fullname": _digit_ratio(full_name),
            "name==username": int(bool(norm) and norm == re.sub(r"[^a-z0-9]", "", username.lower())),
            "description length": len(bio or ""), "external URL": int(bool(has_link)), "private": int(bool(private)),
            "#posts": max(0, int(posts)), "#followers": max(0, int(followers)), "#follows": max(0, int(follows))}


def _prep(frame: pd.DataFrame) -> np.ndarray:
    x = frame[FEATURES].astype(float).copy()
    x[COUNT_COLS] = np.log1p(x[COUNT_COLS].clip(lower=0))
    return x.to_numpy(dtype=np.float32)


class TorchMLP:
    """Small feed-forward network (the DL model). Stores mean/std so it is self-contained."""

    def __init__(self, hidden=(64, 32), epochs=200, lr=1e-2, seed=42):
        self.hidden, self.epochs, self.lr, self.seed = hidden, epochs, lr, seed

    def _net(self, n_in):
        import torch.nn as nn

        layers, prev = [], n_in
        for h in self.hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.2)]
            prev = h
        return nn.Sequential(*layers, nn.Linear(prev, 1))

    def fit(self, x, y):
        import torch

        torch.manual_seed(self.seed)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        xt = torch.tensor((x - self.mu) / self.sd, dtype=torch.float32)
        yt = torch.tensor(np.asarray(y), dtype=torch.float32).unsqueeze(1)
        self.net = self._net(x.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        self.net.train()
        for _ in range(self.epochs):  # full-batch: the dataset is a few thousand rows
            opt.zero_grad()
            loss = loss_fn(self.net(xt), yt)
            loss.backward()
            opt.step()
        self.net.eval()
        return self

    def predict_proba(self, x):
        import torch

        with torch.no_grad():
            p = torch.sigmoid(self.net(torch.tensor((x - self.mu) / self.sd, dtype=torch.float32))).numpy().ravel()
        return np.column_stack([1 - p, p])


def _metrics(y, p, thr) -> dict:
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

    pred = (p >= thr).astype(int)
    return {"average_precision": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred)),
            "f1": float(f1_score(y, pred)), "accuracy": float((pred == y).mean()), "threshold": float(thr), "n": int(len(y))}


def _best_threshold(y, p) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    from sklearn.metrics import f1_score

    return float(grid[int(np.argmax([f1_score(y, (p >= t).astype(int)) for t in grid]))])


def instafake_frame() -> pd.DataFrame | None:
    """InstaFake (github.com/fcakyon/instafake-dataset) mapped onto our features. Fields it lacks
    (full name, external URL) are set to neutral values, so these scores are a conservative check."""
    folder = config.SOCIAL_DATASET_PATH.parent
    files = [(folder / "instafake_fakeAccountData.json", 1), (folder / "instafake_realAccountData.json", 0)]
    if not all(p.exists() for p, _ in files):
        return None
    rows = []
    for path, _ in files:
        for r in json.loads(path.read_text(encoding="utf-8")):
            rows.append({"profile pic": r["userHasProfilPic"], "fullname words": 1, "nums/length fullname": 0,
                         "nums/length username": round(r["usernameDigitCount"] / max(1, r["usernameLength"]), 2),
                         "name==username": 0, "description length": r["userBiographyLength"], "external URL": 0,
                         "private": r["userIsPrivate"], "#posts": r["userMediaCount"],
                         "#followers": r["userFollowerCount"], "#follows": r["userFollowingCount"], "fake": r["isFake"]})
    return pd.DataFrame(rows)


def train(csv_path=None, seed: int = 42) -> dict:
    """Train ML + DL profile models, choose the best on validation, save the bundle, return metrics."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    df = pd.read_csv(csv_path or config.SOCIAL_DATASET_PATH).drop_duplicates().reset_index(drop=True)
    x, y = _prep(df), df["fake"].astype(int).to_numpy()
    x_tr, x_tmp, y_tr, y_tmp = train_test_split(x, y, test_size=0.3, stratify=y, random_state=seed)
    x_va, x_te, y_va, y_te = train_test_split(x_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed)
    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=seed, n_jobs=-1),
        "xgboost": XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.9,
                                 colsample_bytree=0.9, random_state=seed, eval_metric="logloss"),
        "mlp_torch": TorchMLP(seed=seed),
    }
    for m in models.values():
        m.fit(x_tr, y_tr)
    report, probs = {}, {}
    for name, m in models.items():
        probs[name] = (m.predict_proba(x_va)[:, 1], m.predict_proba(x_te)[:, 1])
    probs["hybrid"] = tuple((probs["xgboost"][i] + probs["mlp_torch"][i]) / 2 for i in (0, 1))
    for name, (pv, pt) in probs.items():
        thr = _best_threshold(y_va, pv)
        report[name] = {"threshold": thr, "val": _metrics(y_va, pv, thr), "test": _metrics(y_te, pt, thr)}
    external = instafake_frame()
    if external is not None:  # independent dataset (Akyon & Kalfaoglu 2019): checks the model generalises
        xe, ye = _prep(external), external["fake"].to_numpy()
        pe = {n: m.predict_proba(xe)[:, 1] for n, m in models.items()}
        pe["hybrid"] = (pe["xgboost"] + pe["mlp_torch"]) / 2
        for name, p in pe.items():
            report[name]["external_instafake"] = _metrics(ye, p, report[name]["threshold"])
    best = max(report, key=lambda k: report[k]["val"]["average_precision"])
    typical = {"real": df[df.fake == 0][FEATURES].median().to_dict(), "fake": df[df.fake == 1][FEATURES].median().to_dict()}
    config.SOCIAL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "best": best, "threshold": report[best]["threshold"], "features": FEATURES,
                 "typical": typical}, BUNDLE_PATH)
    summary = {"dataset": str(csv_path or config.SOCIAL_DATASET_PATH.name), "rows": int(len(df)),
               "split": {"train": int(len(y_tr)), "val": int(len(y_va)), "test": int(len(y_te))},
               "best": best, "models": report}
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


_bundle_cache: dict = {}


def load_bundle() -> dict | None:
    if not BUNDLE_PATH.exists():
        return None
    mtime = BUNDLE_PATH.stat().st_mtime
    if _bundle_cache.get("mtime") != mtime:  # joblib is safe here: only our own train() writes this file
        import torch  # noqa: F401  the bundle holds a torch model; import before unpickling, not during
        _bundle_cache.update(mtime=mtime, bundle=joblib.load(BUNDLE_PATH))
    return _bundle_cache["bundle"]


def load_metrics() -> dict | None:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None


def _score(bundle: dict, feats: dict) -> float:
    x = _prep(pd.DataFrame([feats]))
    m = bundle["models"]
    if bundle["best"] == "hybrid":
        return float((m["xgboost"].predict_proba(x)[0, 1] + m["mlp_torch"].predict_proba(x)[0, 1]) / 2)
    return float(m[bundle["best"]].predict_proba(x)[0, 1])


@dataclass
class Flag:
    severity: str
    text: str
    evidence: str = ""


def profile_flags(username: str, bio: str, link: str, claimed_company: str, verified: bool, followers: int,
                  account_age_days: int | None) -> list[Flag]:
    flags = []
    for ind in match_rules(f"{bio}\n{link}"):
        flags.append(Flag(ind.severity, ind.description, "; ".join(ind.evidence[:2])))
    handle = (username or "").lstrip("@")
    if JOB_HANDLE.search(handle) and any(c.isdigit() for c in handle):
        flags.append(Flag("medium", "Job-themed handle padded with numbers (common for throwaway recruiter accounts).",
                          "@" + handle))
    if DM_FOR_JOB.search(bio or ""):
        flags.append(Flag("medium", "Asks people to DM / inbox for job offers instead of applying through a company site.",
                          DM_FOR_JOB.search(bio).group(0)))
    if SHORT_LINK.search(link or "") or SHORT_LINK.search(bio or ""):
        flags.append(Flag("medium", "Bio link goes to WhatsApp/Telegram, a link shortener or a form, not a company domain.",
                          (SHORT_LINK.search(link or "") or SHORT_LINK.search(bio or "")).group(0)))
    if claimed_company and not verified and followers < 5000:
        flags.append(Flag("medium", f"Claims to recruit for “{claimed_company[:60]}” but is unverified with few followers. "
                                    "Large employers recruit from verified pages and their own careers site."))
    if account_age_days is not None and account_age_days < 90:
        flags.append(Flag("medium", f"Account is only about {account_age_days} days old."))
    return flags


def assess_profile(username: str, full_name: str, bio: str, link: str, has_pic: bool, private: bool, posts: int,
                   followers: int, follows: int, verified: bool = False, claimed_company: str = "",
                   account_age_days: int | None = None) -> dict:
    feats = profile_features(username, full_name, bio, has_pic, bool(link.strip()), private, posts, followers, follows)
    bundle = load_bundle()
    model_p = _score(bundle, feats) if bundle else None
    flags = profile_flags(username, bio, link, claimed_company, verified, followers, account_age_days)
    flag_score = min(1.0, sum(SEVERITY_WEIGHTS.get(f.severity, 0.07) for f in flags))
    if model_p is None:
        risk = flag_score * 100
    else:  # a verified badge strongly lowers the chance of a throwaway account
        risk = (0.55 * model_p + 0.45 * flag_score) * 100 * (0.5 if verified else 1.0)
    high = any(f.severity == "high" for f in flags)
    verdict = "Fake" if risk >= 60 or (high and risk >= 45) else ("Needs Review" if risk >= 35 or high else "Genuine")
    return {"features": feats, "model_probability": model_p, "model_name": bundle["best"] if bundle else None,
            "threshold": bundle["threshold"] if bundle else None, "typical": bundle["typical"] if bundle else None,
            "flags": [f.__dict__ for f in flags], "risk": round(float(risk), 1), "verdict": verdict}
