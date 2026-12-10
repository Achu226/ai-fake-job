from html import escape

import streamlit as st

from src.features.job_link import check_job_link, clean_page_text
from src.services.detection_service import analyze
from src.ui.components import actor, get_manager, mode_selector, render_result, setup_page

setup_page("Job Link Check", subtitle="Found a job on LinkedIn, Naukri or another portal, or a recruiter sent you a "
           "link? Check that the link is real, then check the job itself.")

st.markdown("<div class='how'><div>Paste the job link below.</div>"
            "<div>Open the job page and press <kbd>Ctrl</kbd>+<kbd>A</kbd>, then <kbd>Ctrl</kbd>+<kbd>C</kbd>.</div>"
            "<div>Paste it in the box below. Menus and buttons are removed for you.</div></div>",
            unsafe_allow_html=True)

url = st.text_input("Job link", placeholder="https://www.linkedin.com/jobs/view/…  or  https://www.naukri.com/job-listings-…")

VERDICTS = {  # status -> (css class, headline)
    "portal": ("v-ok", "Real {portal} link"),
    "lookalike": ("v-fake", "Fake look-alike site"),
    "suspicious": ("v-warn", "Unusual link"),
    "other": ("", "Not a job portal"),
    "invalid": ("v-warn", "This is not a valid link"),
}
link = check_job_link(url) if url.strip() else None
if link:
    css, head = VERDICTS[link["status"]]
    if link["status"] == "portal":
        body = (f"This link really is {escape(link['portal'])}"
                + (f" (job {escape(link['job_id'])})" if link["job_id"] else "")
                + ". That proves where the advert is posted, not that it is honest: scammers post on real portals "
                  "too, so check the job text below.")
    elif link["status"] == "lookalike":
        body = "Do not log in, upload your CV or pay anything on this site."
    elif link["status"] == "other":
        body = "Fine for a company's own careers page. Check the findings and the job text below."
    else:
        body = "Check the findings below before you open it."
    findings = "".join(f"<li>{escape(f['finding'])}</li>" for f in link["findings"])
    st.markdown(f"<div class='linkcheck {css}'><div class='label'>The link</div>"
                f"<div class='value'>{escape(head.format(portal=link['portal'] or ''))}</div>"
                f"<div class='muted'>{body}</div><div class='url'>{escape(link['url'])}</div>"
                + (f"<ul>{findings}</ul>" if findings else "") + "</div>", unsafe_allow_html=True)

page = st.text_area("Job page text", height=260, max_chars=60000,
                    placeholder="Paste everything you copied from the job page here.")
cleaned = clean_page_text(page)
words = len(cleaned.split())
if page.strip():
    st.caption(f"Kept {words:,} words of job text; removed menus, buttons, the portal's own warning banner and "
               "the 'similar jobs' list.")
    with st.expander("Show the text that will be checked"):
        st.text(cleaned or "(nothing left after cleaning)")
elif link and link["status"] in ("portal", "other"):
    st.info("We don't open the link for you: LinkedIn and Naukri don't allow other apps to read their pages. "
            "Copying the page yourself takes two seconds and also works for jobs you can only see when logged in.",
            icon=":material/content_copy:")

mode = mode_selector("link_mode")
if st.button("Check this job", type="primary", icon=":material/search:", disabled=words < 15,
             help=None if words >= 15 else "Paste the job page text first (at least a few sentences)."):
    body = cleaned + (f"\nJob link: {link['url']}" if link and link["valid"] else "")
    title = f"{link['portal']} job" if link and link["portal"] else "Job from a link"
    with st.spinner("Checking the job…"):
        st.session_state["link_result"] = analyze({"description": body, "display_title": title}, "job_form", mode,
                                                  get_manager(), actor())
        st.session_state["link_text"] = body
if st.session_state.get("link_result"):
    st.divider()
    render_result(st.session_state["link_result"], st.session_state.get("link_text"), kind="job posting from a link")
