from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from src.database import repository as repo
from src.evaluation.drift import MIN_RECENT, drift_report
from src.research.active_learning import verified_labels
from src.services.training_service import launch_background_job, list_jobs
from src.ui.components import actor, pill, require_admin, setup_page

setup_page("Drift Monitor", subtitle="Are the jobs people check today still like the data the models learned from? "
           "When they drift apart, scores get less reliable and the models should be retrained.")
require_admin()

window = st.select_slider("Compare the most recent checks", [50, 100, 300, 1000], value=300)
rep = drift_report(window)
if not rep["recent"]:
    st.markdown("<div class='note'>No checks recorded yet.</div>", unsafe_allow_html=True)
    st.stop()
if not rep["enough_data"]:
    st.warning(f"Only {rep['recent']} checks so far. Drift numbers need at least {MIN_RECENT} to mean anything; "
               "treat everything below as a preview.")

STATUS_PILL = {"Stable": "pill-ok", "Moderate shift": "pill-warn", "Significant shift": "pill-bad"}
def signal_row(s: dict) -> str:
    value = "" if s["psi"] is None else f"PSI {s['psi']:.3f} · "
    return (f"<div class='factor'><span><b>{escape(s['signal'])}</b><br><span class='muted'>"
            f"{escape(s['meaning'])}</span></span><span>{pill(s['status'], STATUS_PILL.get(s['status'], 'pill-grey'))}"
            f"{value}n={s['n_recent']}</span></div>")


st.markdown("".join(signal_row(s) for s in rep["signals"]), unsafe_allow_html=True)
st.caption("PSI (population stability index): below 0.10 stable, 0.10–0.25 moderate, above 0.25 significant. "
           f"{rep['flagged_share']:.0%} of recent checks were flagged Fake or Needs Review; that is expected to be "
           "far above the 4.8% fraud rate in training, because people mostly check offers they already doubt.")

charts = [s for s in rep["signals"] if s["psi"] is not None]
if charts:
    cols = st.columns(len(charts))
    for col, s in zip(cols, charts):
        ref = pd.DataFrame({"value": s["reference"], "set": "training / test"})
        cur = pd.DataFrame({"value": s["current"], "set": "recent checks"})
        data = pd.concat([ref, cur])
        hi = float(data["value"].quantile(0.98))
        data = data[data["value"] <= hi]
        chart = alt.Chart(data).transform_density("value", groupby=["set"], as_=["value", "density"]).mark_area(
            opacity=0.45).encode(x=alt.X("value:Q", title=s["signal"]), y=alt.Y("density:Q", title=None, axis=None),
                                 color=alt.Color("set:N", legend=alt.Legend(orient="bottom", title=None)))
        col.altair_chart(chart.properties(height=180), width="stretch")

daily = pd.DataFrame(repo.list_predictions(window))
daily["day"] = pd.to_datetime(daily["created_at"]).dt.date.astype(str)
st.markdown("#### Verdicts per day")
st.altair_chart(alt.Chart(daily).mark_bar().encode(
    x=alt.X("day:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("count():Q", title=None),
    color=alt.Color("prediction:N", scale=alt.Scale(domain=["Genuine", "Needs Review", "Fake"],
                                                    range=["#4C8A5C", "#C27A2C", "#C2493E"]),
                    legend=alt.Legend(orient="bottom", title=None))).properties(height=200), width="stretch")

st.markdown("#### Retraining")
labels = verified_labels()
n_fraud = int(labels["fraudulent"].sum()) if not labels.empty else 0
if rep["retrain_recommended"]:
    st.error("Significant drift: retraining is recommended.")
st.markdown(f"Reviewer-confirmed cases ready to learn from: **{len(labels)}** ({n_fraud} fraudulent, "
            f"{len(labels) - n_fraud} genuine). Adding them to training (with leak checks against the test set) "
            "and comparing the new model before promoting it happens in the Review queue.")
c1, c2 = st.columns(2)
c1.page_link("pages/7_Review_Center.py", label="Retrain with confirmed cases (Review queue)", icon=":material/rule:")
if c2.button("Retrain all job models from scratch now", icon=":material/model_training:",
             help="Runs the ML baseline training in the background (about 3 minutes); DistilBERT can be "
                  "retrained from the Training page."):
    job = launch_background_job("train_baseline.py", ["--reuse-split"], actor())
    st.success(f"Started {job['job_id']}. Progress: Models → Training → background jobs.")
running = [j for j in list_jobs()[:3]]
if running:
    st.caption("Recent background jobs: " + ", ".join(j.get("job_id", "") for j in running))
