"""Headless execution of every Streamlit page with streamlit.testing (no browser needed)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted((ROOT / "pages").glob("*.py"), key=lambda p: int(p.name.split("_")[0]))


@pytest.mark.parametrize("page", PAGES, ids=[p.stem for p in PAGES])
def test_page_runs_without_exception(page, trained):
    # Run every page through the app.py router, as in the real app (st.page_link only resolves there).
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    if page.name != "0_Home.py":
        at.switch_page(f"pages/{page.name}").run()
    assert not at.exception, [e.value for e in at.exception]


def test_router_lists_all_pages():
    text = (ROOT / "app.py").read_text(encoding="utf-8")
    for page in PAGES:
        assert f"pages/{page.name}" in text


def test_analyze_page_produces_result(trained):
    at = AppTest.from_file(str(ROOT / "pages" / "1_Analyze_Job.py"), default_timeout=120).run()
    at.text_area[0].set_value("Urgent hiring! Earn $500 per day from home. Pay a registration fee on WhatsApp now. "
                              "No interview needed, send bank account details for salary processing today.")
    at.button[0].click().run()
    assert not at.exception
    assert "last_job_result" in at.session_state
    decision = at.session_state["last_job_result"]["decision"]
    assert decision["prediction"] in ("Fake", "Needs Review", "Genuine")
    assert all("@" not in e for ind in decision["indicators"] for e in ind["evidence"] if "domain:" not in e)
