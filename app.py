"""Entry point and page router.  Launch with:  streamlit run app.py"""
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"

PAGES = {
    "Overview": [st.Page("pages/0_Home.py", title="Home Dashboard", icon="🏠", default=True)],
    "Detect": [
        st.Page("pages/1_Analyze_Job.py", title="Analyze Job", icon="🔎"),
        st.Page("pages/2_Document_Scanner.py", title="Screenshot & Document Scanner", icon="📄"),
        st.Page("pages/3_Message_Analyzer.py", title="Message Analyzer", icon="💬"),
    ],
    "Models & Research": [
        st.Page("pages/4_Model_Training.py", title="Model Training", icon="🧠"),
        st.Page("pages/5_Model_Evaluation.py", title="Model Evaluation", icon="📊"),
        st.Page("pages/6_Research_Lab.py", title="Research Lab", icon="🧪"),
    ],
    "Investigation": [
        st.Page("pages/7_Review_Center.py", title="Review Center", icon="🧑‍⚖️"),
        st.Page("pages/8_Evidence_Timeline.py", title="Evidence Timeline", icon="🕒"),
        st.Page("pages/9_Case_Matching.py", title="Case Matching", icon="🔗"),
    ],
    "Administration": [
        st.Page("pages/10_Reports.py", title="Reports & Exports", icon="📦"),
        st.Page("pages/11_Settings.py", title="Settings & System", icon="⚙️"),
    ],
}

st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "logo_icon.svg"))
st.navigation(PAGES).run()
