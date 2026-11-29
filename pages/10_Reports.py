from datetime import datetime

import pandas as pd
import streamlit as st

from src.database import repository as repo
from src.security.audit import audit
from src.services import report_service as rs
from src.ui.components import actor, empty_state, setup_page

setup_page("Reports & Exports", subtitle="Download predictions, evaluation summaries, experiment results and case evidence "
           "reports as CSV or JSON. Exports contain masked/redacted text only.")

tab_pred, tab_eval, tab_case, tab_files = st.tabs(["Predictions", "Model comparison", "Case evidence report", "All report files"])

with tab_pred:
    df = rs.predictions_table()
    if df.empty:
        empty_state("No predictions recorded yet.")
    else:
        st.dataframe(df, hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        if c1.download_button("Download CSV", df.to_csv(index=False).encode(), "predictions.csv", "text/csv"):
            audit("download_predictions", actor(), "csv")
        c2.download_button("Download JSON", rs.to_json_bytes(df.to_dict("records")), "predictions.json", "application/json")

with tab_eval:
    cmp = rs.model_comparison()
    if not cmp["ml_comparison"] and not cmp["profiles"]:
        empty_state("No evaluation results yet.")
    else:
        if cmp["ml_comparison"]:
            ml = pd.DataFrame(cmp["ml_comparison"]["comparison"])
            st.markdown("**Classical ML comparison**")
            st.dataframe(ml, hide_index=True, width="stretch")
            st.download_button("Download ML comparison (CSV)", ml.to_csv(index=False).encode(), "ml_comparison.csv")
        if cmp["profiles"]:
            prof = pd.DataFrame(cmp["profiles"])
            st.markdown("**Scoring profiles (ML / DL / hybrid)**")
            st.dataframe(prof, hide_index=True, width="stretch")
            st.download_button("Download profiles (CSV)", prof.to_csv(index=False).encode(), "scoring_profiles.csv")
        st.download_button("Download full evaluation summary (JSON)", rs.to_json_bytes(cmp), "evaluation_summary.json")
    runs = repo.list_evaluation_runs()
    if runs:
        st.markdown("**Recorded evaluation runs**")
        st.dataframe(pd.DataFrame(runs)[["created_at", "kind", "model_version", "report_path"]], hide_index=True,
                     width="stretch")

with tab_case:
    subs = repo.list_submissions(500)
    if not subs:
        empty_state("No cases yet.")
    else:
        sid = st.selectbox("Case", [s["id"] for s in subs],
                           format_func=lambda x: next(f"{s['listing_id']} · {s['title'] or '(untitled)'} · {s['created_at']}"
                                                      for s in subs if s["id"] == x))
        report = rs.case_report(sid)
        st.json({k: report[k] for k in ("submission", "predictions")}, expanded=False)
        c1, c2 = st.columns(2)
        c1.download_button("Download case report (JSON)", rs.to_json_bytes(report), f"case_{report['submission']['listing_id']}.json")
        c2.download_button("Download timeline (CSV)", rs.to_csv_bytes(report["timeline"]) if report["timeline"] else b"",
                           f"timeline_{report['submission']['listing_id']}.csv", disabled=not report["timeline"])

with tab_files:
    files = rs.list_report_files()
    if not files:
        empty_state("No report files yet.")
    else:
        table = pd.DataFrame([{"folder": f["folder"], "file": f["name"], "size_kb": f["size_kb"],
                               "modified": datetime.fromtimestamp(f["modified"]).strftime("%Y-%m-%d %H:%M")} for f in files])
        st.dataframe(table, hide_index=True, width="stretch")
        names = st.multiselect("Select files to download as ZIP", [f["name"] for f in files])
        if names:
            st.download_button("Download ZIP", rs.zip_bytes([f["path"] for f in files if f["name"] in names]),
                               "reports.zip", "application/zip")
