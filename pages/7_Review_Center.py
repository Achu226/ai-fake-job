import pandas as pd
import streamlit as st

from src.models import registry
from src.research import active_learning
from src.services import review_service
from src.services.report_service import to_csv_bytes
from src.ui.components import actor, empty_state, pill, reload_models, require_admin, setup_page

setup_page("Review Center", subtitle="Human verification of uncertain cases (active learning). Unreviewed predictions are "
           "never used as training labels.")
require_admin()

tab_queue, tab_rank, tab_hist, tab_export = st.tabs(["Review queue", "Uncertainty ranking", "Review history",
                                                     "Verified labels & retraining"])

with tab_queue:
    status = st.segmented_control("Status", ["pending", "reviewed", "disputed", "all"], default="pending")
    items = review_service.queue(None if status in (None, "all") else status)
    if not items:
        empty_state("No cases in this view. Cases marked 'Needs Review' are queued automatically; you can also enqueue "
                    "the most uncertain predictions from the Uncertainty ranking tab.")
    else:
        df = pd.DataFrame(items)[["submission_id", "listing_id", "title", "source_type", "status", "priority", "reason",
                                  "submitted_at"]]
        st.dataframe(df, hide_index=True, width="stretch")
        sid = st.selectbox("Open case", [i["submission_id"] for i in items],
                           format_func=lambda s: next(f"{i['listing_id']} · {i['title'] or '(untitled)'} · priority "
                                                      f"{i['priority']:.2f}" for i in items if i["submission_id"] == s))
        case = review_service.case_detail(sid)
        left, right = st.columns([1.4, 1])
        with left:
            st.markdown(pill(f"status: {case['status']}", {"pending": "pill-warn", "reviewed": "pill-ok",
                                                           "disputed": "pill-bad"}[case["status"]]),
                        unsafe_allow_html=True)
            st.text_area("Submitted content (identifiers masked)", case["submission"]["masked_text"], height=260,
                         disabled=True)
            for p in case["predictions"]:
                st.caption(f"{p['created_at']} · {p['prediction']} · risk {p['risk_score']:.0f} ({p['risk_category']}) · "
                           f"score {p['model_score']} · {p['model_version']}")
                if p.get("review_reasons"):
                    st.caption("Review reasons: " + "; ".join(p["review_reasons"]))
        with right:
            st.markdown("**Record decision**")
            with st.form(f"decision_{sid}"):
                decision = st.radio("Decision", active_learning.DECISIONS, horizontal=True)
                reviewer = st.text_input("Reviewer name *", value=actor() if actor() != "anonymous" else "")
                notes = st.text_area("Notes (evidence checked, sources consulted)")
                adjudicate = st.checkbox("Final adjudication (resolves disputes)")
                if st.form_submit_button("Save decision", type="primary"):
                    try:
                        out = review_service.submit_decision(sid, decision, reviewer, notes, adjudicate)
                        st.success(f"Saved. Case status: {out['status']}; consensus label: {out['label'] or 'none'}")
                    except (ValueError, KeyError) as exc:
                        st.error(str(exc))
            if case["decisions"]:
                st.markdown("**Decisions so far**")
                st.dataframe(pd.DataFrame(case["decisions"])[["created_at", "reviewer", "decision", "is_adjudication",
                                                              "notes"]], hide_index=True, width="stretch")

with tab_rank:
    st.markdown("Priority = 0.5 × threshold-distance uncertainty + 0.3 × binary entropy of the score + 0.2 × ML/DL "
                "disagreement.")
    ranked = active_learning.rank_unreviewed(100)
    if ranked:
        st.dataframe(pd.DataFrame(ranked)[["submission_id", "listing_id", "title", "prediction", "model_score",
                                           "uncertainty", "priority", "priority_reason"]], hide_index=True, width="stretch")
        n = st.number_input("Enqueue the N most uncertain", 1, 100, 10)
        if st.button("Add to review queue"):
            st.success(f"{active_learning.enqueue_top(int(n))} case(s) queued.")
    else:
        empty_state("No unreviewed predictions.")

with tab_hist:
    hist = review_service.review_history()
    if hist:
        st.dataframe(pd.DataFrame(hist)[["created_at", "listing_id", "title", "reviewer", "decision", "is_adjudication",
                                         "notes"]], hide_index=True, width="stretch")
    else:
        empty_state("No review decisions yet.")

with tab_export:
    labels = active_learning.verified_labels()
    st.markdown(f"**{len(labels)} verified labels** (consensus or adjudicated Fraudulent/Genuine; inconclusive, pending "
                "and disputed cases are excluded).")
    if not labels.empty:
        st.dataframe(labels.drop(columns=["description"]), hide_index=True, width="stretch")
        if st.button("Export verified labels to data/reviewed_labels/"):
            _, path = active_learning.export_verified_labels(actor())
            st.success(f"Exported to {path}")
        st.download_button("Download verified labels (CSV)", to_csv_bytes(labels.to_dict("records")),
                           "verified_labels.csv")
    st.divider()
    st.markdown("**Controlled retraining** — adds verified labels to the original training split (items duplicating "
                "validation/test rows are removed), retrains the production text model and compares before/after on "
                "the unchanged validation and test splits. The result is saved as a *candidate*.")
    with st.form("retrain"):
        approver = st.text_input("Approver name *")
        approve = st.checkbox("I approve retraining with the verified labels listed above")
        go = st.form_submit_button("Retrain candidate model", disabled=labels.empty)
    if go:
        try:
            with st.spinner("Retraining…"):
                rep = active_learning.retrain_with_verified(approver, approve)
            st.session_state["retrain_report"] = rep
        except (PermissionError, RuntimeError) as exc:
            st.error(str(exc))
    rep = st.session_state.get("retrain_report")
    if rep:
        rows = []
        for split in ("val", "test"):
            for k in ("precision", "recall", "f1", "average_precision"):
                rows.append({"split": split, "metric": k, "before": rep["before"][split][k], "after": rep["after"][split][k],
                             "change": rep["after"][split][k] - rep["before"][split][k]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"Added {rep['added_rows']} rows, removed {rep['removed_for_leakage']} for leakage. "
                   f"Candidate {rep['candidate']} vs baseline {rep['baseline']}. {rep['note']}")
        promoter = st.text_input("Name of person promoting the candidate")
        if st.button("Promote candidate to production (ml_text)") and promoter:
            active_learning.promote_candidate(rep["candidate"], promoter)
            reload_models()
            st.success("Promoted; scoring profiles rebuilt.")
    candidates = [m for m in registry.load_registry()["models"].values() if m.get("candidate_of")]
    if candidates:
        with st.expander("All retraining candidates"):
            st.dataframe(pd.DataFrame([{"version": c["version"], "candidate_of": c["candidate_of"],
                                        "added": c.get("added_verified_labels"),
                                        "test_AP": c["test_metrics"]["average_precision"]} for c in candidates]),
                         hide_index=True)
