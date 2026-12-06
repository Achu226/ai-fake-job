import streamlit as st

from src.data.dataset_loader import TEXT_FIELDS, DatasetError, load_csv, suggest_mapping
from src.security.file_validation import validate_upload
from src.services.bulk_service import MAX_ROWS, bulk_check
from src.services.report_service import to_csv_bytes
from src.ui.components import get_manager, mode_selector, setup_page

setup_page("Bulk Check", subtitle="Upload a CSV of job adverts and check every row at once.")
st.caption(f"Each row gets the same check as a single advert. Up to {MAX_ROWS:,} rows per file. "
           "Nothing is saved: results stay on this page until you download them.")

up = st.file_uploader("CSV file with one job advert per row", type=["csv"])
if up is None:
    st.session_state.pop("bulk_result", None)
    st.stop()
check = validate_upload(up.getvalue(), up.name, allowed_kinds={"csv"})
if not check.ok:
    st.error(check.error)
    st.stop()
try:
    df = load_csv(up.getvalue())
except DatasetError as exc:
    st.error(str(exc))
    st.stop()
st.caption(f"{len(df):,} rows · columns: {', '.join(map(str, df.columns[:20]))}")
if len(df) > MAX_ROWS:
    st.warning(f"Only the first {MAX_ROWS:,} of {len(df):,} rows will be checked.")

st.markdown("Which column holds each part of the advert?")
cols, guess = ["(none)"] + list(df.columns), suggest_mapping(list(df.columns))
mapping = {}
for field, slot in zip(TEXT_FIELDS, st.columns(len(TEXT_FIELDS))):
    sel = slot.selectbox(field.replace("_", " ").capitalize(), cols,
                         index=cols.index(guess[field]) if guess.get(field) in cols else 0, key=f"bulk_map_{field}")
    if sel != "(none)":
        mapping[field] = sel
if "description" not in mapping and "title" not in mapping:
    st.info("Pick at least the description or title column.")
    st.stop()

mode = mode_selector("bulk_mode")
if st.button(f"Check {min(len(df), MAX_ROWS):,} rows", type="primary"):
    bar = st.progress(0.0, text="Starting…")
    st.session_state["bulk_result"] = bulk_check(
        df, mapping, mode, get_manager(), progress=lambda i, n: bar.progress(i / n, text=f"Checked {i:,} of {n:,}"))
    bar.empty()

res = st.session_state.get("bulk_result")
if res is not None:
    st.divider()
    counts = res["check_verdict"].value_counts()
    for slot, label in zip(st.columns(4), ["Fake", "Needs Review", "Genuine", "Skipped (no text)"]):
        slot.metric(label, f"{counts.get(label, 0):,}")
    errors = res["check_verdict"].str.startswith("Error").sum()
    if errors:
        st.warning(f"{errors} rows could not be checked (marked 'Error' in the results).")
    shown = [c for c in (mapping.get("title"), mapping.get("description")) if c] + [c for c in res.columns if c.startswith("check_")]
    st.dataframe(res[shown].sort_values("check_risk_score", ascending=False, na_position="last"),
                 width="stretch", hide_index=True)
    st.download_button("Download results (CSV)", to_csv_bytes(res), "bulk_check_results.csv", "text/csv", type="primary")
    st.caption("Automated risk assessment, not proof. Verify flagged employers through official channels.")
