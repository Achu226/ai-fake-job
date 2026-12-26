"""Entry point and page router.  Launch with:  streamlit run app.py"""
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"

PAGES = {
    "": [st.Page("pages/0_Home.py", title="Home", icon=":material/home:", default=True),
         st.Page("pages/17_My_Checks.py", title="My checks", icon=":material/history:")],
    "Check something": [
        st.Page("pages/16_Job_Link.py", title="Job link", icon=":material/link:"),
        st.Page("pages/1_Analyze_Job.py", title="Job advert", icon=":material/work:"),
        st.Page("pages/12_Poster_Check.py", title="Job poster", icon=":material/image:"),
        st.Page("pages/13_Profile_Check.py", title="Recruiter profile", icon=":material/account_circle:"),
        st.Page("pages/3_Message_Analyzer.py", title="Message or e-mail", icon=":material/chat:"),
        st.Page("pages/2_Document_Scanner.py", title="Document or screenshot", icon=":material/description:"),
        st.Page("pages/15_Bulk_Check.py", title="Many adverts (CSV)", icon=":material/table_view:"),
    ],
    "Investigate": [
        st.Page("pages/7_Review_Center.py", title="Review queue", icon=":material/rule:"),
        st.Page("pages/8_Evidence_Timeline.py", title="Evidence timeline", icon=":material/timeline:"),
        st.Page("pages/9_Case_Matching.py", title="Related cases", icon=":material/hub:"),
    ],
    "Models": [
        st.Page("pages/4_Model_Training.py", title="Training", icon=":material/model_training:"),
        st.Page("pages/5_Model_Evaluation.py", title="Evaluation", icon=":material/query_stats:"),
        st.Page("pages/6_Research_Lab.py", title="Research lab", icon=":material/science:"),
        st.Page("pages/14_Drift_Monitor.py", title="Drift monitor", icon=":material/monitoring:"),
    ],
    "Admin": [
        st.Page("pages/10_Reports.py", title="Reports & exports", icon=":material/download:"),
        st.Page("pages/11_Settings.py", title="Settings", icon=":material/settings:"),
    ],
}

st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "logo_icon.svg"))
st.navigation(PAGES, expanded=True).run()
