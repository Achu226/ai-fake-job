import pandas as pd
import streamlit as st

from src.database import repository as repo
from src.services.scam_route import build_route
from src.ui.components import (CATEGORY_PILL, PREDICTION_STYLE, empty_state, marked_html, pill, require_admin,
                               route_html, setup_page)

setup_page("My Checks", subtitle="Every check saved on this computer. Phone numbers, e-mails and ID numbers were removed "
           "before saving.")
require_admin()  # open on your own computer; asks for the code once ADMIN_ACCESS_CODE is set on a shared one

checks = repo.list_predictions(500)
if not checks:
    empty_state("Nothing checked yet. Paste a job advert or message on the Home page to start.")
    st.stop()

query = st.text_input("Search your checks", key="checks_search", placeholder="A word from the message, a company, or Fake")
words = query.lower().split()
found = [c for c in checks if all(w in " ".join(str(c[k] or "") for k in (
    "title", "company_name_masked", "prediction", "redacted_text")).lower() for w in words)]
if not found:
    st.info("No saved check matches that search.")
    st.stop()


def preview(check: dict) -> str:
    text = " ".join(check["redacted_text"].split())
    return text[:90] + ("…" if len(text) > 90 else "") or check["title"] or "(no text)"


st.dataframe(pd.DataFrame({"When": pd.to_datetime([c["created_at"] for c in found]),
                           "Result": [c["prediction"] for c in found], "Risk": [c["risk_score"] for c in found],
                           "Checked": [preview(c) for c in found]}),
             hide_index=True, width="stretch",
             column_config={"When": st.column_config.DatetimeColumn(format="D MMM YYYY, h:mm a",
                                                                    timezone=st.context.timezone),
                            "Risk": st.column_config.NumberColumn(format="%.0f / 100")})

by_id = {c["id"]: c for c in found}
check = by_id[st.selectbox("Open a check", list(by_id), format_func=lambda i: f"{by_id[i]['prediction']} · {preview(by_id[i])}")]
st.markdown(pill(check["prediction"], PREDICTION_STYLE[check["prediction"]][1])
            + pill(f"{check['risk_category']} risk, {check['risk_score']:.0f} / 100", CATEGORY_PILL[check["risk_category"]]),
            unsafe_allow_html=True)
# the exact quotes are not stored, so the saved route shows the signs without them
decision = {**check, "indicators": [{**i, "evidence": []} for i in check["indicators"] or []]}
route = build_route(decision)
left, right = st.columns(2, gap="large") if route else (None, st.container())
if route:
    left.markdown(route_html(decision, route), unsafe_allow_html=True)
right.markdown("#### What you checked")
right.markdown(marked_html(check["redacted_text"].strip()), unsafe_allow_html=True)
