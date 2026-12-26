"""Shared Streamlit UI building blocks: page setup, design system, cached resources and
result rendering. All user-supplied text is HTML-escaped before it is placed in markup.
Styles live in ``styles.css`` next to this module."""
from __future__ import annotations

import hmac
from html import escape
from pathlib import Path
from urllib.parse import quote

import streamlit as st

import config

STYLES_PATH = Path(__file__).with_name("styles.css")

PAGE_SECTIONS = {
    "Job Advert Check": "Check something", "Document or Screenshot": "Check something",
    "Message Check": "Check something", "Job Poster Check": "Check something",
    "Recruiter Profile Check": "Check something",
    "Model Training": "Models", "Model Evaluation": "Models", "Research Lab": "Models",
    "Review Center": "Investigate", "Scam Evidence Timeline": "Investigate",
    "Privacy-Safe Case Matching": "Investigate", "Reports & Exports": "Admin",
    "Settings & System Information": "Admin", "Drift Monitor": "Models", "My Checks": "Your history",
}
PREDICTION_STYLE = {"Fake": ("v-fake", "pill-bad"), "Genuine": ("v-ok", "pill-ok"),
                    "Needs Review": ("v-warn", "pill-warn")}
CATEGORY_PILL = {"Low": "pill-ok", "Medium": "pill-warn", "High": "pill-bad", "Critical": "pill-bad"}
CATEGORY_COLOR = {"Low": "#4C8A5C", "Medium": "#B9A23A", "High": "#C27A2C", "Critical": "#C2493E"}
SEVERITY_PILL = {"high": "pill-bad", "medium": "pill-warn", "low": "pill-grey"}
SEVERITY_CLASS = {"high": "sev-high", "medium": "sev-medium", "low": "sev-low"}
ACTION_ICON = {"Proceed Carefully": "→", "Verify Independently": "→", "Avoid Payment and Verify": "✕",
               "Submit for Review": "→"}
EVIDENCE_DOT = {"automated_finding": "#3E8A80", "user_allegation": "#C27A2C", "verified_evidence": "#4C8A5C",
                "human_review": "#5B6B8C", "system": "#8A8F94"}


# ------------------------------------------------------------------ page scaffolding
@st.cache_data(show_spinner=False)
def _stylesheet(mtime: float) -> str:
    return STYLES_PATH.read_text(encoding="utf-8")


def inject_styles() -> None:
    st.markdown(f"<style>{_stylesheet(STYLES_PATH.stat().st_mtime)}</style>", unsafe_allow_html=True)


def setup_page(title: str, icon: str = "", subtitle: str | None = None, header: bool = True) -> None:
    st.set_page_config(page_title=f"{title} · FraudShield", page_icon=":material/shield:", layout="wide")
    inject_styles()
    config.ensure_directories()
    _init_db()
    with st.sidebar:
        st.markdown(_sidebar_status(), unsafe_allow_html=True)
        st.text_input("Your name (for the audit log)", key="actor_name", placeholder="optional")
    if header:
        crumb = PAGE_SECTIONS.get(title, "FraudShield")
        sub = f"<p>{escape(subtitle)}</p>" if subtitle else ""
        st.markdown(f"<div class='page-head'><div class='crumb'>{escape(crumb)}</div>"
                    f"<h1>{escape(title)}</h1>{sub}</div>", unsafe_allow_html=True)


@st.cache_data(ttl=300, show_spinner=False)
def _ocr_available() -> bool:
    from src.documents.ocr import tesseract_status

    return bool(tesseract_status().get("available"))


def _sidebar_status() -> str:
    from src.models import registry

    def row(label, ok, text_ok="Ready", text_off="Not trained", warn=False):
        dot = "dot-ok" if ok else ("dot-warn" if warn else "dot-off")
        return (f"<div class='row'><span>{label}</span><span><i class='dot {dot}'></i>"
                f"{text_ok if ok else text_off}</span></div>")

    try:
        prod = {r: registry.production_meta(r) is not None for r in ("ml_text", "dl", "lstm")}
    except Exception:
        prod = {"ml_text": False, "dl": False, "lstm": False}
    try:
        from src.database.repository import prediction_stats

        pending = prediction_stats()["pending_reviews"]
    except Exception:
        pending = 0
    from src.llm import ollama

    llm = ollama.status()
    return ("<div class='side-card'><div class='title'>System</div>"
            + row("ML model", prod["ml_text"]) + row("Transformer", prod["dl"])
            + row("BiLSTM", prod["lstm"], text_off="Optional")
            + row("Tesseract OCR", _ocr_available(), "Available", "Not installed", warn=True)
            + row("Local LLM", llm["available"], "Online", "Offline", warn=True)
            + row("Pending reviews", pending == 0, "0", str(pending), warn=True)
            + "</div>")


def footer() -> None:
    st.markdown(f"<div class='app-footer'><span>FraudShield · v{config.APP_VERSION}</span>"
                "<span>Automated risk assessments are not proof of fraud — verify independently.</span></div>",
                unsafe_allow_html=True)


# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner=False)
def _init_db():
    from src.database.connection import init_db

    init_db()
    return True


@st.cache_resource(show_spinner="Loading trained models…")
def get_manager():
    import threading

    import torch  # noqa: F401  import once here: two threads importing torch at once fails half-initialised

    from src.models.predict import ModelManager

    manager = ModelManager()

    def _warm():  # load local checkpoints in the background (never downloads anything)
        for role in ("ml_text", "ml_full", "dl"):
            try:
                manager.scorer(role)
            except Exception:
                pass

    threading.Thread(target=_warm, daemon=True).start()
    return manager


def reload_models() -> None:
    get_manager.clear()


def actor() -> str:
    return (st.session_state.get("actor_name") or "").strip()[:100] or "anonymous"


def require_admin() -> bool:
    """Gate admin pages behind ADMIN_ACCESS_CODE when it is configured."""
    code = config.get_secret("ADMIN_ACCESS_CODE")
    if not code:  # local single-user mode; the Settings page explains how to add a code
        return True
    if st.session_state.get("admin_ok"):
        return True
    entered = st.text_input("Admin access code", type="password")
    if entered and hmac.compare_digest(entered.encode(), code.encode()):
        st.session_state["admin_ok"] = True
        st.rerun()
    elif entered:
        st.error("Incorrect access code.")
    st.stop()
    return False


# ------------------------------------------------------------------ small elements
def pill(text: str, kind: str = "pill-info") -> str:
    return f"<span class='pill {kind}'>{escape(str(text))}</span>"


def card(title: str, body_html: str, step: str | None = None) -> None:
    badge = f"<div class='step'>{escape(step)}</div>" if step else ""
    st.markdown(f"<div class='card'>{badge}<h4>{escape(title)}</h4>{body_html}</div>", unsafe_allow_html=True)


def empty_state(message: str, icon: str = "") -> None:
    st.markdown(f"<div class='note'>{message}</div>", unsafe_allow_html=True)


def show_fig(fig) -> None:
    import matplotlib.pyplot as plt

    st.pyplot(fig, width=int(fig.get_figwidth() * 110))  # natural size; st.pyplot renders at high dpi
    plt.close(fig)


def gauge(risk: float) -> str:
    pos = max(0.0, min(100.0, float(risk)))
    return (f"<div class='gauge'><div class='marker' style='left:{pos}%'></div></div>"
            "<div class='gauge-scale'><span>LOW</span><span>MEDIUM</span><span>HIGH</span><span>CRITICAL</span></div>")


def risk_ring(risk: float, category: str) -> str:
    return f"<div class='ring-holder'><div class='num'>{risk:.0f}<small>/ 100</small></div></div>"


# ------------------------------------------------------------------ analysis result
def _verdict_html(d: dict) -> str:
    vclass, _ = PREDICTION_STYLE.get(d["prediction"], ("v-warn", "pill-warn"))
    action = d["recommended_action"]
    main = (f"<div class='vcard v-main {vclass}'><div class='label'>Prediction</div>"
            f"<div class='value'>{escape(d['prediction'])}</div>"
            f"<div class='sub'>{escape(d['risk_category'])} risk · uncertainty {escape(d['uncertainty_status'])}</div>"
            f"<div class='action'>{ACTION_ICON.get(action, '→')} {escape(action)}</div></div>")
    risk = (f"<div class='vcard'><div class='ring-wrap'>{risk_ring(d['risk_score'], d['risk_category'])}<div>"
            f"<div class='label'>Risk score</div>"
            f"<div style='margin-top:6px'>{pill(d['risk_category'] + ' risk', CATEGORY_PILL[d['risk_category']])}</div>"
            f"<div class='sub'>Indicator score {d['indicator_score']:.2f}</div></div></div>{gauge(d['risk_score'])}</div>")
    if d["model_score"] is None:
        conf = ("<div class='vcard'><div class='label'>Model confidence</div><div class='value' style='font-size:1.4rem'>"
                "No model</div><div class='sub'>Indicators only — train a model on the Model Training page.</div></div>")
    else:
        score, thr = float(d["model_score"]), float(d["threshold"] or 0.5)
        conf = (f"<div class='vcard'><div class='label'>Model confidence</div>"
                f"<div class='value' style='font-size:1.8rem'>{score:.3f}</div>"
                f"<div class='conf-bar'><div class='fill' style='width:{score * 100:.1f}%'></div>"
                f"<div class='thr' style='left:{thr * 100:.1f}%' title='decision threshold'></div></div>"
                f"<div class='sub'>{escape(d['score_label'])} · threshold {thr:.3f}</div></div>")
    return f"<div class='verdict-grid'>{main}{risk}{conf}</div>"


def route_html(d: dict, route: dict) -> str:
    fake, n = d["prediction"] == "Fake", route["current"]
    # the hard headline needs an actual ask (stop 3); before that even a Fake verdict can be a false alarm
    head = f"You are at stop {n} of 5. Get off here." if fake and n == 3 else (
        f"{'Likely' if fake else 'Possible'} scam: stop {n} of 5. Check before you go on.")
    verdict = "Likely fake" if fake else "Not confirmed"
    items = ""
    for s in route["stops"]:
        here = s["state"] == "here"
        if s["state"] == "next":
            body = f"<p>{escape(s['ahead'])}</p>"
        elif s["state"] == "unseen":
            body = "<p>No sign of this in the text.</p>"
        elif here:
            body = "".join(f"<p>{escape(label)}</p>" + (f"<q>{escape(quote)}</q>" if quote else "")
                           for label, quote in s["items"])
        else:  # the quotes for earlier stops are in the evidence list below the map
            body = f"<p>{escape('. '.join(label for label, _ in s['items']))}.</p>"
        lead = "You are here: " if here else "What often comes next: " if s["state"] == "next" else ""
        mark = " aria-current='step'" if here else ""
        items += (f"<li class='{s['state']}'{mark}>"
                  f"<span class='no'>{s['n']}</span><div class='stop'><b>{lead}{escape(s['title'])}</b>{body}</div></li>")
    return (f"<div class='route-map'><h2>{head}</h2><p class='sub'>{verdict}, risk {d['risk_score']:.0f} of 100. "
            f"This is the usual route of a job scam, matched to the words you pasted.</p><ol class='route'>{items}</ol></div>")


def _render_route(result: dict, route: dict) -> None:
    from src.services.ready_messages import friend_warning
    from src.services.scam_route import receipt_png

    d = result["decision"]
    left, right = st.columns([1.5, 1], gap="large")
    left.markdown(route_html(d, route), unsafe_allow_html=True)
    with right:
        picture = receipt_png(d)
        st.image(picture, width="stretch", caption="Scam receipt. It holds no names, contacts or message text, so it is "
                                                   "safe to share.")
        st.download_button("Save receipt to share", picture, "scam-receipt.png", "image/png", icon=":material/share:",
                           key=f"receipt_{result.get('submission_id') or id(result)}")
        warning = friend_warning(d, route)
        st.link_button("Warn on WhatsApp", "https://wa.me/?text=" + quote(warning), icon=":material/forum:")
        with st.expander("See or copy the warning"):
            st.code(warning, language=None, wrap_lines=True)


def marked_html(text: str) -> str:
    """The checked text with the words that triggered a rule marked. Safe to place in markup."""
    from src.features.risk_indicators import rule_spans

    out, pos = "", 0
    for start, end, severity in rule_spans(text):
        out += f"{escape(text[pos:start])}<mark class='{severity}'>{escape(text[start:end])}</mark>"
        pos = end
    out += escape(text[pos:])
    # splitlines, not "\n": any blank line (also \r\r) would end the HTML block and let Markdown parse the rest
    return f"<div class='marked'>{'<br>'.join(out.splitlines())}</div>"


def _render_marked(text: str, fake: bool) -> None:
    html = marked_html(text)
    if "<mark" not in html:
        return
    st.markdown("#### The words that gave it away" if fake else "#### Words to be careful about")
    st.markdown("<div class='muted'><mark class='high'>Solid line</mark> strong warning &nbsp; "
                "<mark class='medium'>dashed line</mark> be careful</div>" + html, unsafe_allow_html=True)


def _render_questions(d: dict) -> None:
    from src.services.ready_messages import recruiter_questions

    message = recruiter_questions(d)
    if not message:
        return
    with st.expander("Not sure? Ask the recruiter these questions", icon=":material/help:",
                     expanded=d["prediction"] == "Needs Review"):
        st.code(message, language=None, wrap_lines=True)
        st.caption("A real recruiter can answer these easily. If they avoid them, rush you or ask for money, stop replying.")


def _recovery_help(result: dict) -> None:
    from src.services.recovery_help import BANK_MESSAGE, help_steps

    key = result.get("submission_id") or "unsaved"
    with st.container(border=True):
        st.markdown("#### Already paid or shared your details?")
        st.caption("Tick what happened to see what to do first. Nothing you tick is saved.")
        paid = st.checkbox("I paid money", key=f"paid_{key}")
        shared = st.checkbox("I shared my ID or bank details", key=f"shared_{key}")
        access = st.checkbox("I shared an OTP or let them control my phone", key=f"access_{key}")
        steps = help_steps(paid, shared, access)
        if not steps:
            return
        st.markdown("<ol class='steps recovery'>" + "".join(f"<li><b>{escape(t)}</b><br>{escape(x)}</li>" for t, x in steps)
                    + "</ol>", unsafe_allow_html=True)
        st.link_button("Open cybercrime.gov.in", "https://cybercrime.gov.in", icon=":material/open_in_new:")
        if paid:
            st.markdown("**Message for your bank** (fill in the brackets)")
            st.code(BANK_MESSAGE, language=None, wrap_lines=True)
        st.caption("These numbers are for India. Elsewhere, call your bank and the police first. Getting money back is "
                   "not guaranteed, but reporting fast gives you the best chance.")


def render_result(result: dict, text: str | None = None, kind: str = "job advertisement") -> None:
    from src.services.scam_route import build_route

    d = result["decision"]
    route = build_route(d)
    if route:
        _render_route(result, route)
    else:
        st.markdown(_verdict_html(d), unsafe_allow_html=True)
    if d["prediction"] != "Genuine":
        _recovery_help(result)
    if text:
        _render_marked(text, d["prediction"] == "Fake")
    _render_questions(d)
    if route:
        with st.expander("Scores and model confidence"):
            st.markdown(_verdict_html(d), unsafe_allow_html=True)

    if d["review_reasons"]:
        st.warning("**Why this needs human review:**\n\n" + "\n".join(f"- {r}" for r in d["review_reasons"]))

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.markdown(f"#### Fraud indicators and evidence &nbsp;{pill(str(len(d['indicators'])), 'pill-grey')}",
                    unsafe_allow_html=True)
        if not d["indicators"]:
            st.markdown("<div class='muted'>No rule-based indicators matched. This does not mean the listing is safe.</div>",
                        unsafe_allow_html=True)
        for i, ind in enumerate(d["indicators"]):
            tags = pill(ind["severity"].upper(), SEVERITY_PILL[ind["severity"]]) + pill(ind["category"], "pill-info")
            if ind["weak"]:
                tags += pill("weak signal", "pill-grey")
            if ind["experimental"]:
                tags += pill("experimental", "pill-grey")
            ev = "".join(f"<div class='ev'>{escape(e)}</div>" for e in ind["evidence"][:3])
            st.markdown(f"<div class='ind {SEVERITY_CLASS[ind['severity']]}' style='animation-delay:{min(i, 10) * 0.04:.2f}s'>"
                        f"<div class='head'>{escape(ind['description'])}</div>{tags}{ev}</div>", unsafe_allow_html=True)
    with right:
        st.markdown("#### Verify independently")
        steps = "".join(f"<li>{escape(s)}</li>" for s in d["verification_steps"][:7])
        st.markdown(f"<ol class='steps'>{steps}</ol>", unsafe_allow_html=True)
        st.markdown("#### Models used")
        comps = result.get("components", {})
        if comps:
            rows = ""
            for key, c in comps.items():
                w = result.get("weights", {}).get(key)
                weight = f" · weight {w:.2f}" if w is not None else ""
                rows += (f"<div class='model-row'><div>{pill(key.upper())}<div class='name'>{escape(c['name'])}</div>"
                         f"<div class='muted' style='font-size:.75rem'>threshold {c['threshold']:.3f}{weight}</div></div>"
                         f"<div style='text-align:right'><div class='score'>{c['raw']:.3f}</div>"
                         f"<div class='mini-bar'><span style='width:{c['raw'] * 100:.0f}%'></span></div></div></div>")
            st.markdown(rows, unsafe_allow_html=True)
            if d["model_agreement"]:
                ag = d["model_agreement"]
                st.markdown(pill("Models agree" if ag["agree"] else "Models disagree",
                                 "pill-ok" if ag["agree"] else "pill-warn"), unsafe_allow_html=True)
        else:
            st.markdown("<span class='muted'>No trained model available.</span>", unsafe_allow_html=True)
        st.caption(f"Profile: {d['profile_id'] or 'none (uncalibrated)'} · mode: {d['mode']} · {d['timestamp']}")
        st.caption(f"Model version: {d['model_version']}")

    lang = result.get("language") or {}
    if lang.get("code_mixed") or not lang.get("validated_for_model", True):
        st.info(f"Language analysis: {lang.get('note')} Scripts: {lang.get('script_shares')} "
                f"Romanised markers: {lang.get('romanised_hits') or 'none'}")
    if result.get("domain"):
        dom = result["domain"]
        with st.expander(f"Website / domain checks — {dom.get('hostname') or dom.get('input_value')}"):
            for f in dom["findings"]:
                st.markdown(f"- {pill(f['severity'], SEVERITY_PILL.get(f['severity'], 'pill-grey'))} {escape(f['finding'])}",
                            unsafe_allow_html=True)
            for u in dom["unavailable_checks"]:
                st.markdown(f"- <span class='muted'>{escape(u)}</span>", unsafe_allow_html=True)
    if d["notes"]:
        with st.expander("Limitations and notes for this assessment"):
            for n in d["notes"]:
                st.markdown(f"- {n}")
    if result.get("related_cases"):
        with st.expander(f"Possibly related cases ({len(result['related_cases'])})"):
            for rc in result["related_cases"]:
                st.markdown(f"**{escape(rc['title'] or rc['listing_id'])}** · `{rc['listing_id']}` · score {rc['score']:.2f} "
                            f"({rc['confidence']})  \n" + "  \n".join(f"– {escape(r)}" for r in rc["reasons"]))
            st.caption("A match means 'possibly related', not that the companies are identical or fraudulent.")
    if result.get("listing_id"):
        st.caption(f"Saved as listing `{result['listing_id']}` · submission `{result['submission_id']}`")
    complaint_tools(result)
    if text:
        llm_panel(text, key=f"llm_{result.get('submission_id') or id(result)}", kind=kind)
    st.markdown(f"<div class='disclaimer'><span>{escape(d['disclaimer'])}</span></div>", unsafe_allow_html=True)


def complaint_tools(result: dict) -> None:
    from src.services.report_service import complaint_pdf, complaint_summary

    key = result.get("submission_id") or str(id(result))
    c1, c2 = st.columns([1, 2], vertical_alignment="top")
    c1.download_button("Download complaint report (PDF)", complaint_pdf(result), mime="application/pdf",
                       file_name=f"fraud-check-{result.get('listing_id') or 'report'}.pdf", key=f"pdf_{key}",
                       icon=":material/picture_as_pdf:")
    with c2.expander("Text to paste into a complaint form (cybercrime.gov.in / 1930)"):
        st.code(complaint_summary(result), language=None, wrap_lines=True)
    if result.get("submission_id"):
        report_scam_button(result)


def report_scam_button(result: dict) -> None:
    """Community report: the phone numbers, e-mails, UPI IDs and sites in this check warn the next person."""
    from src.research.evidence_timeline import add_report

    sid = result["submission_id"]
    done = st.session_state.setdefault("reported", set())
    if sid in done:
        st.success("Reported. Anyone who checks a job with the same phone, e-mail, UPI ID or website will be warned.",
                   icon=":material/campaign:")
        return
    with st.popover("This is a scam: report it", icon=":material/campaign:"):
        st.caption("Your report is saved on this server only. The phone numbers, e-mails, UPI IDs and websites "
                   "in this check are stored as keyed hashes, never in plain text, and used to warn others.")
        what = st.selectbox("What happened?", ["They asked me to pay", "They asked for my documents / OTP",
                                               "Fake company or recruiter", "Other"], key=f"rtype_{sid}")
        note = st.text_area("Anything else? (optional)", max_chars=1000, key=f"rnote_{sid}")
        if st.button("Send report", type="primary", key=f"rsend_{sid}"):
            add_report(result["listing_id"], actor(), "user_scam_report", f"{what}. {note}".strip(), submission_id=sid)
            done.add(sid)
            st.rerun()


def llm_panel(text: str, key: str, kind: str = "job advertisement") -> None:
    """Optional second opinion from a local Ollama model, shown next to (never instead of) the model verdict."""
    from src.llm import ollama

    if not ollama.status()["available"]:
        st.caption("Local LLM second opinion: Ollama is not running (start it to enable this).")
        return
    if st.button("Ask the local LLM for a second opinion", key=key, icon=":material/forum:"):
        with st.spinner(f"Asking {ollama.model_name()} on this computer..."):
            st.session_state[key + "_out"] = ollama.second_opinion(text, kind)
    out = st.session_state.get(key + "_out")
    if out:
        render_llm_opinion(out)


def render_llm_opinion(out: dict) -> None:
    if out.get("error"):
        st.warning(f"The local LLM could not answer: {out['error']}")
        return
    style = {"likely_fake": "pill-bad", "suspicious": "pill-warn", "likely_genuine": "pill-ok"}
    flags = "".join(f"<li>{escape(f)}</li>" for f in out.get("red_flags", [])[:8])
    risk = f"risk {out['risk']}/100"
    st.markdown(f"<div class='llm'><div class='who'>Second opinion · {escape(out.get('model', ''))}</div>"
                f"<div style='margin:6px 0'>{pill(out['verdict'].replace('_', ' '), style.get(out['verdict'], 'pill-grey'))}"
                f"{pill(risk, 'pill-grey')}</div><div>{escape(out.get('explanation', ''))}</div>"
                + (f"<ul class='steps' style='margin-top:8px'>{flags}</ul>" if flags else "")
                + "<div class='muted' style='margin-top:8px;font-size:.78rem'>A language model can be wrong or "
                  "overconfident. Treat this as a reading aid, not evidence.</div></div>", unsafe_allow_html=True)


def mode_selector(key: str = "mode") -> str:
    manager = get_manager()
    status = manager.status()
    options = ["hybrid", "ml", "dl"]
    if status.get("lstm"):
        options.append("lstm")
    default = config.load_settings()["hybrid"]["default_mode"]
    labels = {"hybrid": "Hybrid ML + DL", "ml": "ML only", "dl": "DistilBERT only", "lstm": "BiLSTM (experimental)"}
    choice = st.segmented_control("Detection mode", options, default=default if default in options else "hybrid",
                                  format_func=labels.get, key=key)
    if choice in ("hybrid", "dl") and not status.get("dl"):
        st.caption("No transformer model trained yet — falls back to ML-only scoring.")
    return choice or "hybrid"
