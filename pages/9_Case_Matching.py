import pandas as pd
import streamlit as st

from src.database import repository as repo
from src.research.case_matching import search_cases
from src.security.privacy import extract_identifiers, mask_identifiers
from src.ui.components import empty_state, require_admin, setup_page

setup_page("Privacy-Safe Case Matching", subtitle="Find possibly related scam reports without exposing raw identifiers.")
require_admin()

with st.expander("How matching works and its limits", expanded=False):
    st.markdown("""
- **Exact identifier match:** e-mails, phone numbers, domains and company names are normalised and compared as
  **keyed HMAC-SHA256 hashes**; raw values are not stored. This is *pseudonymisation, not anonymisation*: identifiers
  are predictable, so anyone holding the key could confirm a guess by hashing it. Keep `PRIVACY_HASH_KEY` secret.
- **Text similarity:** TF-IDF cosine similarity between redacted descriptions, computed locally — no data is sent to
  external APIs.
- A match means *possibly related*. Similar wording does **not** prove two companies are the same or fraudulent.
- Stored submissions are deleted after the configured retention period (Settings page).
""")

tab_search, tab_case = st.tabs(["Search", "Matches for a stored case"])
with tab_search:
    text = st.text_area("Job description or message to search for", height=150)
    ident = st.text_input("Identifiers to look up (e-mail, phone, website) — hashed before lookup, never stored")
    company = st.text_input("Company name (optional)")
    if st.button("Search", type="primary", disabled=not (text.strip() or ident.strip() or company.strip())):
        fps = extract_identifiers(ident, company or None)
        results = search_cases(text or ident, fps)
        if not results:
            st.info("No related cases found.")
        for r in results:
            st.markdown(f"**{r['title'] or '(untitled)'}** · `{r['listing_id']}` · score **{r['score']:.2f}** "
                        f"({r['confidence']} confidence) · methods: {', '.join(r['methods'])}")
            for reason in r["reasons"]:
                st.caption(f"– {reason}")

with tab_case:
    subs = repo.list_submissions(500)
    if not subs:
        empty_state("No stored submissions yet.")
    else:
        sid = st.selectbox("Submission", [s["id"] for s in subs],
                           format_func=lambda x: next(f"{s['listing_id']} · {s['title'] or '(untitled)'} · {s['created_at']}"
                                                      for s in subs if s["id"] == x))
        sub = repo.get_submission(sid)
        st.text_area("Masked content", mask_identifiers(sub["redacted_text"]), height=150, disabled=True)
        fps = repo.fingerprints_for(sid)
        if fps:
            st.markdown("**Stored identifier fingerprints (masked)**")
            st.dataframe(pd.DataFrame(fps)[["kind", "masked_value"]].assign(
                keyed_hash=[f["keyed_hash"][:12] + "…" for f in fps]), hide_index=True, width="stretch")
        matches = repo.related_matches(sid)
        if matches:
            rows = []
            for m in matches:
                other = repo.get_submission(m["matched_submission_id"]) or {}
                rows.append({"listing_id": other.get("listing_id"), "title": other.get("title"), "method": m["method"],
                             "score": m["score"], "reasons": "; ".join(m["reasons"] or [])})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.caption("No related cases were found when this submission was analysed.")
