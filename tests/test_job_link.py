"""Job-link check (offline): real portals, look-alikes, job ids and page-copy cleaning."""
import pytest

from src.features.job_link import check_job_link, clean_page_text
from src.features.risk_indicators import match_rules


@pytest.mark.parametrize("url,portal,job_id", [
    ("https://www.linkedin.com/jobs/view/3757940104/", "LinkedIn", "3757940104"),
    ("https://in.linkedin.com/jobs/view/accountant-at-acme-4012345678?trk=x", "LinkedIn", "4012345678"),
    ("https://www.linkedin.com/jobs/collections/recommended/?currentJobId=4098765432", "LinkedIn", "4098765432"),
    ("https://www.naukri.com/job-listings-python-developer-acme-bengaluru-3-to-5-years-061225500123", "Naukri",
     "061225500123"),
    ("in.indeed.com/viewjob?jk=1234567", "Indeed", "1234567"),
])
def test_real_portals(url, portal, job_id):
    r = check_job_link(url)
    assert (r["status"], r["portal"], r["job_id"]) == ("portal", portal, job_id)


@pytest.mark.parametrize("url", ["https://www.linkedln.com/jobs/view/123456789", "http://naukri-jobs-apply.xyz/offer",
                                 "https://naukri.com.verify-offer.in/login", "https://www.indeeed.com/viewjob"])
def test_lookalikes_flagged(url):
    r = check_job_link(url)
    assert r["status"] == "lookalike" and r["findings"][0]["severity"] == "high"


@pytest.mark.parametrize("url", ["https://careers.nokia.com/job/123", "https://shiny.com/jobs", "https://naukrigulf.com/x"])
def test_no_false_lookalike(url):
    assert check_job_link(url)["status"] != "lookalike"


def test_invalid_link():
    assert check_job_link("not a link at all")["status"] == "invalid"


def test_clean_page_text_drops_chrome_banner_and_tail():
    page = "\n".join(["Skip to main content", "Sign in", "Data Analyst", "Acme Corp · Pune", "Easy Apply", "Save",
                      "About the job", "Analyse sales data in SQL and build dashboards.",
                      "Beware of imposters! naukri.com does not promise a job or an interview in exchange of money.",
                      "People also viewed", "Fake job: pay registration fee now"])
    text = clean_page_text(page)
    assert "Data Analyst" in text and "dashboards" in text
    assert "Sign in" not in text and "Beware" not in text and "registration fee" not in text
    assert "upfront_payment" not in {i.rule_id for i in match_rules(text)}
