"""Synthetic labeled job postings for tests (no side effects on import)."""
import numpy as np
import pandas as pd

GENUINE_TITLES = ["Software Engineer", "Accountant", "Marketing Manager", "Data Analyst", "Nurse", "Sales Associate",
                  "Mechanical Engineer", "HR Generalist", "Teacher", "Product Designer", "Customer Success Lead"]
GENUINE_SENTENCES = [
    "You will collaborate with cross-functional teams to deliver reliable products.",
    "The role involves preparing monthly reports and presenting findings to stakeholders.",
    "We offer structured onboarding, mentoring and a clear career path.",
    "Responsibilities include maintaining documentation and improving internal processes.",
    "You will analyse requirements, write tests and participate in code reviews.",
    "The successful candidate will manage client relationships and coordinate projects.",
    "Our office is located in the city centre with flexible hybrid working.",
    "Interviews consist of a phone screen followed by a technical discussion.",
]
FRAUD_SENTENCES = [
    "Earn $500 per day from home with no experience needed.",
    "Pay a refundable registration fee to receive your training kit.",
    "Contact our hiring manager on WhatsApp immediately.",
    "No interview required, instant joining guaranteed.",
    "Send your bank account details and a copy of your passport to process salary.",
    "Limited slots available, apply within 24 hours.",
    "You will receive payments on behalf of the company and forward funds.",
    "Weekly pay of $2000 guaranteed for simple data entry work.",
]


def make_synthetic(n: int = 480, fraud_rate: float = 0.25, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        fraud = rng.random() < fraud_rate
        k = int(rng.integers(3, 6))
        pool = FRAUD_SENTENCES + GENUINE_SENTENCES[:2] if fraud else GENUINE_SENTENCES
        desc = " ".join(rng.choice(pool, size=k, replace=True)) + f" Reference {i}."
        rows.append({
            "job_id": i, "title": str(rng.choice(GENUINE_TITLES)) + (" - work from home" if fraud and rng.random() < .5 else ""),
            "company_profile": "" if fraud and rng.random() < 0.7 else f"Company {int(rng.integers(1, 60))} has served "
                               "clients for over a decade with hundreds of employees.",
            "description": desc, "requirements": "" if fraud else "Relevant degree and two years of experience.",
            "benefits": "" if rng.random() < 0.5 else "Health insurance and paid leave.",
            "telecommuting": int(fraud and rng.random() < 0.5), "has_company_logo": int(not fraud or rng.random() < 0.2),
            "has_questions": int(rng.random() < 0.5), "employment_type": str(rng.choice(["Full-time", "Part-time", ""])),
            "required_experience": str(rng.choice(["Entry level", "Mid-Senior level", ""])),
            "required_education": str(rng.choice(["Bachelor's Degree", ""])), "industry": "", "function": "",
            "location": str(rng.choice(["US, NY, New York", "GB, LND, London", "IN, TN, Chennai"])),
            "department": "", "salary_range": "", "fraudulent": int(fraud),
        })
    return pd.DataFrame(rows)
