from html import escape

import pandas as pd
import streamlit as st

from src.database import repository as repo
from src.research import evidence_timeline as tl
from src.services.report_service import case_report, to_json_bytes
from src.ui.components import EVIDENCE_DOT, actor, empty_state, pill, setup_page

setup_page("Scam Evidence Timeline", subtitle="Append-only history of submissions, predictions, listing changes, reports, "
           "evidence and verification results per listing. Inclusion in the timeline does not make a claim authentic.")

listings = repo.listing_ids()
if not listings:
    empty_state("No listings yet — analyse a job advertisement first.")
    st.stop()

lid = st.selectbox("Listing", [l["listing_id"] for l in listings],
                   format_func=lambda x: next(f"{l['listing_id']} · {l['title'] or '(untitled)'} · {l['submissions']} "
                                              f"submission(s)" for l in listings if l["listing_id"] == x))
events = tl.get_timeline(lid)
legend = " ".join(f"<span class='pill pill-grey'><span style='color:{EVIDENCE_DOT[k]}'>●</span> {escape(v)}</span>"
                  for k, v in tl.EVIDENCE_CLASSES.items())
st.markdown(legend, unsafe_allow_html=True)

left, right = st.columns([1.5, 1])
with left:
    st.markdown(f"#### Events &nbsp;{pill(str(len(events)), 'pill-grey')}", unsafe_allow_html=True)
    items = []
    for i, ev in enumerate(events):
        payload = ev.get("payload") or {}
        extra = ""
        if ev["event_type"] == "evidence_upload":
            extra = f"<div class='meta'>SHA-256 {escape(payload.get('sha256', '')[:20])}… · {payload.get('bytes', 0):,} bytes</div>"
        if ev.get("model_version"):
            extra += f"<div class='meta'>model: {escape(ev['model_version'])}</div>"
        items.append(f"<div class='timeline-item' style='--dot:{EVIDENCE_DOT.get(ev['evidence_class'], '#94A3B8')};"
                     f"animation-delay:{min(i, 12) * 0.04:.2f}s'><div class='box'>"
                     f"<div class='meta'>{escape(ev['created_at'])} · {escape(ev['event_type'])} · by "
                     f"{escape(ev['actor'] or 'unknown')}</div><div style='margin:4px 0 6px;font-weight:500'>"
                     f"{escape(ev['summary'])}</div>{pill(ev['evidence_class_label'], 'pill-grey')}{extra}</div></div>")
    st.markdown(f"<div class='timeline'>{''.join(items)}</div>", unsafe_allow_html=True)
    risk = [e for e in events if e["event_type"] == "prediction"]
    if len(risk) > 1:
        st.markdown("#### Risk score history")
        st.line_chart(pd.DataFrame({"risk": [e["payload"]["risk_score"] for e in risk]},
                                   index=[e["created_at"] for e in risk]), color="#4338CA", height=200)

with right:
    st.markdown("#### Add to timeline")
    kind = st.radio("Type", ["Fraud report (allegation)", "Evidence file", "Verification result"], horizontal=False)
    if kind.startswith("Fraud"):
        with st.form("report"):
            rtype = st.selectbox("Report type", ["Payment demanded", "Identity theft attempt", "Fake offer letter",
                                                 "Impersonation", "Other"])
            desc = st.text_area("Description (personal identifiers are redacted before storage)")
            ref = st.text_input("External reference (e.g. cybercrime complaint number)")
            if st.form_submit_button("Submit report") and desc.strip():
                tl.add_report(lid, actor(), rtype, desc, ref or None)
                st.success("Report recorded as an unverified allegation.")
                st.rerun()
    elif kind.startswith("Evidence"):
        f = st.file_uploader("Evidence file (PDF, DOCX, TXT, image)", type=["pdf", "docx", "txt", "png", "jpg", "jpeg", "webp"])
        desc = st.text_input("What does this file show?")
        if f is not None and st.button("Upload evidence"):
            try:
                info = tl.add_evidence_file(lid, f.getvalue(), f.name, actor(), desc)
                st.success(f"Stored and fingerprinted (SHA-256 {info['sha256'][:16]}…). Authenticity not verified.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        chk = st.file_uploader("Check whether a file matches previously uploaded evidence", key="verify_file")
        if chk is not None:
            hits = tl.verify_evidence_file(lid, chk.getvalue())
            st.write(f"{len(hits)} matching evidence event(s)." if hits else "No identical file was uploaded before.")
    else:
        with st.form("verify"):
            result = st.selectbox("Result", tl.VERIFICATION_RESULTS)
            method = st.text_input("Verification method * (e.g. called company HR via official website number)")
            verifier = st.text_input("Verifier name *", value=actor() if actor() != "anonymous" else "")
            notes = st.text_area("Notes")
            if st.form_submit_button("Record verification"):
                try:
                    tl.add_verification(lid, result, verifier, method, notes)
                    st.success("Verification recorded.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    st.markdown("#### Related reports")
    reports = repo.reports_for_listing(lid)
    if reports:
        st.dataframe(pd.DataFrame(reports)[["created_at", "report_type", "reporter", "external_reference"]],
                     hide_index=True, width="stretch")
    else:
        st.caption("None.")
    latest = repo.latest_submission_for_listing(lid)
    if latest:
        rel = repo.related_matches(latest["id"])
        st.markdown(f"#### Related cases ({len(rel)})")
        for r in rel[:5]:
            other = repo.get_submission(r["matched_submission_id"]) or {}
            st.caption(f"{other.get('listing_id')} · score {r['score']:.2f} · {'; '.join(r['reasons'] or [])}")
        st.download_button("Download case evidence report (JSON)", to_json_bytes(case_report(latest["id"])),
                           f"case_{lid}.json")
