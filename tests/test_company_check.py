"""Company vs contact check."""
from src.features.company_check import claimed_brand, company_indicators


def _ids(*a, **k):
    return {i.rule_id for i in company_indicators(*a, **k)}


def test_brand_on_gmail_is_flagged():
    text = "Greetings from TCS HR. You are selected. Send documents to tcs.hr.recruit@gmail.com"
    assert claimed_brand(None, text) == "TCS"
    assert "brand_free_email" in _ids(None, text)


def test_lookalike_domain_flagged_official_and_platform_not():
    assert "brand_domain_mismatch" in _ids("Infosys Ltd", "Apply at https://infosys-careers.in/apply")
    assert not _ids("Infosys Ltd", "Apply at https://career.infosys.com/jobdesc?id=1 or mail hr@infosys.com")
    assert not _ids("Amazon", "Apply on https://amazon.jobs/en/jobs/123 or amazon.wd5.myworkdayjobs.com/x")


def test_no_brand_no_flag():
    # a skill mention is not a claim to be that company; unknown firms on Gmail only get the existing weak signal
    assert claimed_brand(None, "Need 3 years experience with Oracle and AWS. Mail cv to hr.brightpath@gmail.com") is None
    assert not _ids("Bright Path Solutions", "Mail cv to hr.brightpath@gmail.com")
