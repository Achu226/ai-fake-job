import streamlit as st

from src.services.detection_service import analyze
from src.ui.components import actor, get_manager, mode_selector, render_result, setup_page

setup_page("Job Advert Check", subtitle="Paste the advert as you found it. The more fields you fill in (company, "
           "website, contact), the more there is to check.")

EXAMPLES = {
    "None": {},
    "Suspicious example": {
        "title": "Online Data Entry Executive - Work From Home",
        "company_name": "Global Hiring Solutions",
        "description": "Urgent hiring! No experience needed. Earn $400 per day doing simple typing work from home. "
                       "Selected candidates must pay a refundable registration fee of $49 for the training kit. "
                       "No interview required - instant joining. Contact our HR on WhatsApp for details.",
        "contact_details": "hr.globalhiring2024@gmail.com, +1 555 010 2233",
        "company_website": "http://global-hiring-jobs.xyz",
    },
    "Typical genuine example": {
        "title": "Junior Accountant",
        "company_name": "Northwind Traders",
        "company_profile": "Northwind Traders is a family-owned food distributor serving restaurants across the "
                           "Midwest since 1998, with 450 employees in four warehouses.",
        "description": "We are seeking a Junior Accountant to support our finance team with accounts payable, bank "
                       "reconciliations and month-end close. You will work closely with the Finance Manager, prepare "
                       "journal entries and help with audit preparation.",
        "requirements": "Bachelor's degree in accounting or finance. 1-2 years of experience. Proficiency in Excel.",
        "benefits": "Medical and dental insurance, 401(k) with match, paid time off.",
        "company_website": "https://www.northwindtraders.com",
    },
}

ex = st.selectbox("Start from an example", list(EXAMPLES))
data = EXAMPLES[ex]

with st.form("job_form"):
    c1, c2 = st.columns(2)
    title = c1.text_input("Job title", data.get("title", ""), max_chars=300)
    company = c2.text_input("Company name", data.get("company_name", ""), max_chars=200)
    description = st.text_area("Job description *", data.get("description", ""), height=180, max_chars=30000)
    company_profile = st.text_area("Company profile", data.get("company_profile", ""), height=80, max_chars=10000)
    c3, c4 = st.columns(2)
    requirements = c3.text_area("Requirements", data.get("requirements", ""), height=90, max_chars=10000)
    benefits = c4.text_area("Benefits / salary information", data.get("benefits", ""), height=90, max_chars=10000)
    c5, c6 = st.columns(2)
    contact = c5.text_input("Contact details (e-mail / phone shown in the ad)", data.get("contact_details", ""))
    website = c6.text_input("Company website (optional)", data.get("company_website", ""))
    with st.expander("Structured details (improves the structured-feature model when known)"):
        s1, s2, s3 = st.columns(3)
        logo = s1.selectbox("Company logo shown?", ["Unknown", "Yes", "No"])
        questions = s2.selectbox("Screening questions?", ["Unknown", "Yes", "No"])
        remote = s3.selectbox("Remote / telecommuting?", ["Unknown", "Yes", "No"])
        s4, s5, s6 = st.columns(3)
        employment = s4.selectbox("Employment type", ["", "Full-time", "Part-time", "Contract", "Temporary", "Other"])
        experience = s5.selectbox("Required experience", ["", "Internship", "Entry level", "Associate",
                                                          "Mid-Senior level", "Director", "Executive", "Not Applicable"])
        education = s6.selectbox("Required education", ["", "High School or equivalent", "Bachelor's Degree",
                                                         "Master's Degree", "Doctorate", "Unspecified"])
        s7, s8, s9 = st.columns(3)
        industry = s7.text_input("Industry")
        function = s8.text_input("Function")
        location = s9.text_input("Location (e.g. US, NY, New York)")
        salary = st.text_input("Salary range (e.g. 40000-50000)")
    mode = mode_selector("analyze_mode")
    submitted = st.form_submit_button("Analyze advertisement", type="primary")

if submitted:
    if len(description.strip()) < 3 and len(title.strip()) < 3:
        st.error("Please provide at least a job title or description.")
        st.stop()
    tri = {"Unknown": None, "Yes": 1, "No": 0}
    fields = {"title": title, "company_name": company, "description": description, "company_profile": company_profile,
              "requirements": requirements, "benefits": benefits, "contact_details": contact, "company_website": website,
              "has_company_logo": tri[logo], "has_questions": tri[questions], "telecommuting": tri[remote],
              "employment_type": employment, "required_experience": experience, "required_education": education,
              "industry": industry, "function": function, "location": location, "salary_range": salary}
    with st.spinner("Scoring with the selected models…"):
        try:
            st.session_state["last_job_result"] = analyze(fields, "job_form", mode, get_manager(), actor())
            st.session_state["last_job_text"] = "\n".join(f"{k}: {v}" for k, v in fields.items()
                                                          if isinstance(v, str) and v.strip())
        except Exception as exc:  # show a safe message without internals
            st.error(f"Analysis failed ({exc.__class__.__name__}). Check that models are trained on the Model Training page.")
            st.stop()

if st.session_state.get("last_job_result"):
    st.divider()
    render_result(st.session_state["last_job_result"], st.session_state.get("last_job_text"))
