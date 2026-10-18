"""Home dashboard (registered as the default page in app.py)."""
import pandas as pd
import streamlit as st

import config
from src.data.store import list_prepared
from src.database import repository as repo
from src.models import registry
from src.models.hybrid_model import load_profiles
from src.ui.components import card, empty_state, footer, get_manager, pill, setup_page

stats = repo.prediction_stats()
datasets = list_prepared()
ds = datasets[0] if datasets else None
profiles = load_profiles()
chips = []
if profiles:
    best_id, best = max(profiles.items(), key=lambda kv: kv[1]["test_metrics"]["average_precision"] or 0)
    chips.append((f" best test AP ({best_id})", f"{best['test_metrics']['average_precision']:.3f}"))
    chips.append((" precision at its threshold", f"{best['test_metrics']['precision']:.2f}"))
if ds:
    chips.append((" labeled postings", f"{ds['rows_after_cleaning']:,}"))
chips.append((" calibrated scoring profiles", str(len(profiles))))

setup_page(config.APP_NAME, "🛡️", hero=True, hero_chips=chips,
           subtitle="Analyse job advertisements, recruiter messages, screenshots and documents for recruitment-fraud "
                    "risk using transparent indicators, classical ML and a fine-tuned transformer — with human "
                    "review, evidence timelines and reproducible research experiments.")

manager = get_manager()

c1, c2, c3, c4 = st.columns(4)
if ds:
    val = ds["validation"]["class_distribution"]
    total = sum(val.values())
    c1.metric("Dataset rows", f"{ds['rows_after_cleaning'] / 1000:.1f}k",
              help=f"{ds['rows_after_cleaning']:,} rows from {ds['source_file']}", border=True)
    c2.metric("Fraud share", f"{val['fraudulent (1)'] / max(1, total):.1%}",
              help="Class imbalance — use precision/recall, not accuracy", border=True)
else:
    c1.metric("Dataset rows", "—", border=True)
    c2.metric("Fraud share", "—", border=True)
c3.metric("Analyses", f"{stats['submissions']:,}", border=True)
c4.metric("Pending reviews", f"{stats['pending_reviews']:,}", border=True)

left, right = st.columns([1.35, 1])
with left:
    st.subheader("Model status")
    status = manager.status()
    labels = {"ml_text": "ML (text-only)", "ml_full": "ML (text + structured)", "dl": "Transformer (DistilBERT)",
              "lstm": "BiLSTM (experimental)", "cnn": "CNN screenshots"}
    rows = []
    for role, label in labels.items():
        meta = registry.production_meta(role)
        if role == "cnn":
            rows.append({"Component": label, "Status": "Not operational (no labeled image dataset)", "Version": "—",
                         "Test AP": None, "Test recall": None})
            continue
        rows.append({"Component": label, "Status": "Ready" if meta else "Not trained",
                     "Version": meta["version"] if meta else "—",
                     "Test AP": (meta or {}).get("test_metrics", {}).get("average_precision"),
                     "Test recall": (meta or {}).get("test_metrics", {}).get("recall")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Test AP": st.column_config.NumberColumn(format="%.3f"),
                                "Test recall": st.column_config.NumberColumn(format="%.3f")})
    if profiles:
        st.caption("Validation-calibrated scoring profiles (metrics on the untouched test split):")
        st.dataframe(pd.DataFrame([{"Profile": pid, "Weights": ", ".join(f"{k} {v:.2f}" for k, v in p["weights"].items()),
                                    "Threshold": p["threshold"], "Test precision": p["test_metrics"]["precision"],
                                    "Test recall": p["test_metrics"]["recall"],
                                    "Test AP": p["test_metrics"]["average_precision"]} for pid, p in profiles.items()]),
                     hide_index=True, width="stretch")
    else:
        empty_state("No trained models yet. Open **Model Training** to prepare the dataset and train the baseline.")

with right:
    st.subheader("Detection statistics")
    if stats["by_category"]:
        import altair as alt

        order = ["Low", "Medium", "High", "Critical"]
        data = pd.DataFrame({"Category": order, "Analyses": [stats["by_category"].get(c, 0) for c in order]})
        chart = alt.Chart(data).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
            x=alt.X("Category:N", sort=order, axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y("Analyses:Q", axis=alt.Axis(tickMinStep=1, title="Analyses")),
            color=alt.Color("Category:N", sort=order, legend=None,
                            scale=alt.Scale(domain=order, range=["#059669", "#D97706", "#EA580C", "#E11D48"])))
        st.altair_chart(chart.properties(height=220), width="stretch")
        st.markdown(" ".join(pill(f"{k}: {v}", {"Fake": "pill-bad", "Genuine": "pill-ok"}.get(k, "pill-warn"))
                             for k, v in stats["by_prediction"].items()), unsafe_allow_html=True)
    else:
        empty_state("No analyses recorded yet — try **Analyze Job**.")

st.subheader("Latest analyses")
latest = repo.list_predictions(8)
if latest:
    st.dataframe(pd.DataFrame(latest)[["created_at", "listing_id", "title", "source_type", "prediction", "risk_score",
                                       "risk_category", "profile_id"]], hide_index=True, width="stretch")
else:
    st.caption("Nothing analysed yet.")

st.subheader("How it works")
a, b, c = st.columns(3)
with a:
    card("Evidence", "<div class='muted'>Transparent rules flag payment requests, personal-data requests, off-platform "
         "contact, urgency, unrealistic pay, domain issues and missing information — each with the matched text.</div>",
         step="1")
with b:
    card("Hybrid models", "<div class='muted'>TF-IDF + Logistic Regression / Linear SVM / Random Forest / XGBoost and a "
         "fine-tuned DistilBERT. Weights, calibration and thresholds are tuned on validation data only.</div>", step="2")
with c:
    card("Decision & review", "<div class='muted'>Risk score, category, recommended action and an explicit "
         "<b>Needs Review</b> status for uncertain or conflicting cases, routed to human reviewers.</div>", step="3")
footer()
