"""Home: start with the job seeker's question ("is this real?"), then show the system's state."""
from html import escape

import pandas as pd
import streamlit as st

from src.data.store import list_prepared
from src.database import repository as repo
from src.models import registry
from src.models.hybrid_model import load_profiles
from src.models.train_cnn import load_cnn_meta
from src.services.detection_service import analyze
from src.social.profile import load_metrics
from src.ui.components import actor, card, empty_state, footer, get_manager, render_result, setup_page

setup_page("Home", header=False)

st.markdown("<div class='intro'><div class='kicker'>Recruitment fraud check</div>"
            "<h1>Got a job offer that feels too good? Check it before you pay, share or reply.</h1>"
            "<p>Paste the advert or the recruiter's message below and choose which it is, so it is scored by the "
            "right models. It is also checked against known scam patterns, and every warning comes with the exact "
            "words that triggered it.</p></div>", unsafe_allow_html=True)
st.write("")

with st.form("quick"):
    text = st.text_area("Job advert or recruiter message", height=150, max_chars=30000, label_visibility="collapsed",
                        placeholder="e.g. “Part-time online job, earn ₹3000 daily. Pay ₹499 registration fee. "
                                    "Contact HR on WhatsApp...”")
    # Two buttons because adverts and messages are scored by different models (see detection_service.analyze).
    with st.container(horizontal=True):
        advert = st.form_submit_button("Check job advert", type="primary", icon=":material/work:")
        message = st.form_submit_button("Check message", type="primary", icon=":material/chat:")
if advert or message:
    if len(text.split()) < 3:
        st.warning("Paste a few sentences so there is something to check.")
    else:
        with st.spinner("Checking..."):
            st.session_state["home_result"] = analyze({"description": text, "display_title": "Quick check"},
                                                      "message" if message else "job_form", None, get_manager(), actor())
            st.session_state["home_text"] = text
            st.session_state["home_kind"] = "recruiter message" if message else "job advert"
if st.session_state.get("home_result"):
    render_result(st.session_state["home_result"], st.session_state.get("home_text"), kind=st.session_state["home_kind"])
    st.divider()

st.markdown("#### Or check something specific")
z, a, b, c = st.columns(4)
with z:
    st.page_link("pages/16_Job_Link.py", label="A job link", icon=":material/link:")
    st.caption("LinkedIn, Naukri or any portal. Checks the link is real, then the job.")
with a:
    st.page_link("pages/12_Poster_Check.py", label="A job poster image", icon=":material/image:")
    st.caption("Photo or screenshot of a poster. Reads the text and any QR code.")
with b:
    st.page_link("pages/13_Profile_Check.py", label="A recruiter's social profile", icon=":material/account_circle:")
    st.caption("Instagram / Facebook / Telegram account that contacted you.")
with c:
    st.page_link("pages/1_Analyze_Job.py", label="A full job advert", icon=":material/work:")
    st.caption("Title, company, website and details for the most complete check.")

# ---------------------------------------------------------------- the system, in plain numbers
stats = repo.prediction_stats()
datasets = list_prepared()
ds = datasets[0] if datasets else None
profiles = load_profiles()
social = load_metrics()
facts = []
if ds:
    facts.append((f"{ds['rows_after_cleaning']:,}", "job postings learned from"))
if profiles:
    best_id, best = max(profiles.items(), key=lambda kv: kv[1]["test_metrics"]["average_precision"] or 0)
    facts.append((f"{best['test_metrics']['precision']:.0%}", f"precision on unseen test jobs ({best_id})"))
    facts.append((f"{best['test_metrics']['recall']:.0%}", "of fake test jobs caught"))
if social:
    facts.append((f"{social['rows']:,}", "social profiles learned from"))
st.markdown("<div class='facts'>" + "".join(f"<div><b>{escape(v)}</b><span>{escape(k)}</span></div>" for v, k in facts)
            + "</div>", unsafe_allow_html=True)

left, right = st.columns([1.35, 1], gap="large")
with left:
    st.markdown("#### Models")
    manager = get_manager()
    labels = {"ml_text": "ML · TF-IDF, text only", "ml_full": "ML · text + structured fields",
              "dl": "DL · DistilBERT", "lstm": "DL · BiLSTM (experimental)"}
    rows = []
    for role, label in labels.items():
        meta = registry.production_meta(role)
        rows.append({"Model": label, "Status": "Ready" if meta else "Not trained",
                     "Test AP": (meta or {}).get("test_metrics", {}).get("average_precision"),
                     "Test recall": (meta or {}).get("test_metrics", {}).get("recall")})
    if social:
        best = social["models"][social["best"]]
        rows.append({"Model": f"Profiles · {social['best']}", "Status": "Ready",
                     "Test AP": best["test"]["average_precision"], "Test recall": best["test"]["recall"]})
    cnn_meta = load_cnn_meta()
    if cnn_meta:
        rows.append({"Model": "Posters · CNN (synthetic, experimental)", "Status": "Ready",
                     "Test AP": cnn_meta["test_metrics"]["average_precision"],
                     "Test recall": cnn_meta["test_metrics"]["recall"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Test AP": st.column_config.NumberColumn(format="%.3f"),
                                "Test recall": st.column_config.NumberColumn(format="%.3f")})
    if not profiles:
        empty_state("No job models trained yet. Open <b>Models → Training</b> to prepare the dataset and train.")

with right:
    st.markdown("#### What people checked")
    if stats["by_category"]:
        import altair as alt

        order = ["Low", "Medium", "High", "Critical"]
        data = pd.DataFrame({"Risk": order, "Checks": [stats["by_category"].get(c, 0) for c in order]})
        chart = alt.Chart(data).mark_bar(size=34).encode(
            x=alt.X("Risk:N", sort=order, axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y("Checks:Q", axis=alt.Axis(tickMinStep=1, title=None)),
            color=alt.Color("Risk:N", sort=order, legend=None,
                            scale=alt.Scale(domain=order, range=["#4C8A5C", "#B9A23A", "#C27A2C", "#C2493E"])))
        st.altair_chart(chart.properties(height=210).configure_view(stroke=None), width="stretch")
        st.caption(" · ".join(f"{k}: {v}" for k, v in stats["by_prediction"].items()))
    else:
        empty_state("Nothing checked yet.")

latest = repo.list_predictions(6)
if latest:
    st.markdown("#### Recent checks")
    st.dataframe(pd.DataFrame(latest)[["created_at", "title", "source_type", "prediction", "risk_score",
                                       "risk_category"]], hide_index=True, width="stretch")
    st.page_link("pages/17_My_Checks.py", label="See all my checks", icon=":material/history:")

st.markdown("#### How a check works")
a, b, c = st.columns(3)
with a:
    card("Evidence first", "<div class='muted'>Plain rules look for fees, ID or bank-detail requests, WhatsApp-only "
         "contact, urgency and unrealistic pay, and quote the matching words.</div>", step="1")
with b:
    card("Two kinds of model", "<div class='muted'>TF-IDF models (Logistic Regression, SVM, Random Forest, XGBoost) "
         "and DistilBERT score the text. Their weights and thresholds are tuned on validation data only.</div>",
         step="2")
with c:
    card("An honest answer", "<div class='muted'>Fake, Genuine or <i>Needs review</i> when the evidence is thin or "
         "the models disagree. A local LLM can add a plain-language second opinion.</div>", step="3")
footer()
