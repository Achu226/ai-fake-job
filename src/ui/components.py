"""Shared Streamlit UI building blocks: page setup, design system, cached resources and
result rendering. All user-supplied text is HTML-escaped before it is placed in markup."""
from __future__ import annotations

import hmac
from html import escape

import streamlit as st

import config

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root { --ink:#1E293B; --muted:#64748B; --line:#E2E8F0; --card:#FFFFFF; --brand:#4338CA; --brand-soft:#EEF2FF;
        --fake:#DC2626; --fake-soft:#FEF2F2; --ok:#059669; --ok-soft:#ECFDF5; --warn:#D97706; --warn-soft:#FFFBEB; }
html, body, [class*="css"], .stMarkdown, .stText { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -0.01em; color: var(--ink); }
.app-hero { background: linear-gradient(120deg, #312E81 0%, #4338CA 55%, #0EA5E9 120%); color: #fff;
            border-radius: 18px; padding: 26px 30px; margin-bottom: 18px; }
.app-hero h1 { color:#fff; font-size: 1.75rem; margin: 0 0 6px 0; }
.app-hero p { color: #E0E7FF; margin: 0; font-size: 0.98rem; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 18px 20px;
        box-shadow: 0 1px 2px rgba(15,23,42,0.04); margin-bottom: 12px; }
.card h4 { margin: 0 0 8px 0; font-size: 0.95rem; color: var(--ink); }
.muted { color: var(--muted); font-size: 0.88rem; }
.pill { display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
        border: 1px solid transparent; margin: 2px 4px 2px 0; }
.pill-ok { background: var(--ok-soft); color: var(--ok); border-color: #A7F3D0; }
.pill-bad { background: var(--fake-soft); color: var(--fake); border-color: #FECACA; }
.pill-warn { background: var(--warn-soft); color: var(--warn); border-color: #FDE68A; }
.pill-info { background: var(--brand-soft); color: var(--brand); border-color: #C7D2FE; }
.pill-grey { background: #F1F5F9; color: #475569; border-color: #E2E8F0; }
.verdict { border-radius: 16px; padding: 20px 22px; border: 1px solid var(--line); background: #fff; }
.verdict .label { font-size: 0.8rem; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
.verdict .value { font-size: 2rem; font-weight: 700; line-height: 1.15; }
.v-fake { border-left: 6px solid var(--fake); } .v-fake .value { color: var(--fake); }
.v-ok { border-left: 6px solid var(--ok); } .v-ok .value { color: var(--ok); }
.v-warn { border-left: 6px solid var(--warn); } .v-warn .value { color: var(--warn); }
.gauge { height: 14px; border-radius: 999px; background: linear-gradient(90deg,#10B981 0%,#FBBF24 45%,#F97316 70%,#DC2626 100%);
         position: relative; margin: 10px 0 4px 0; }
.gauge .marker { position: absolute; top: -5px; width: 4px; height: 24px; background: #0F172A; border-radius: 2px; }
.gauge-scale { display:flex; justify-content: space-between; font-size: 0.72rem; color: var(--muted); }
.ind { border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px; margin-bottom: 8px; background:#fff; }
.ind .head { font-weight: 600; font-size: 0.92rem; }
.ind .ev { font-family: ui-monospace, 'Cascadia Code', monospace; font-size: 0.8rem; background: #F8FAFC;
           border-radius: 8px; padding: 6px 8px; margin-top: 6px; color: #334155; white-space: pre-wrap; }
.disclaimer { background: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 12px; padding: 12px 14px;
              font-size: 0.85rem; color: #475569; }
.timeline-item { border-left: 3px solid var(--line); padding: 4px 0 12px 16px; position: relative; }
.timeline-item:before { content:''; position:absolute; left:-8px; top:6px; width:13px; height:13px; border-radius:50%;
                        background: var(--dot, #94A3B8); border: 2px solid #fff; box-shadow: 0 0 0 1px var(--line); }
section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--line); }
div[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius: 14px; padding: 12px 16px; }
div[data-testid="stMetricValue"] { font-size: 1.55rem; }
div[data-testid="stMetricValue"] > div { overflow: visible; text-overflow: clip; }
</style>
"""

PREDICTION_STYLE = {"Fake": ("v-fake", "pill-bad"), "Genuine": ("v-ok", "pill-ok"),
                    "Needs Review": ("v-warn", "pill-warn")}
CATEGORY_PILL = {"Low": "pill-ok", "Medium": "pill-warn", "High": "pill-bad", "Critical": "pill-bad"}
SEVERITY_PILL = {"high": "pill-bad", "medium": "pill-warn", "low": "pill-grey"}
EVIDENCE_DOT = {"automated_finding": "#4338CA", "user_allegation": "#D97706", "verified_evidence": "#059669",
                "human_review": "#0EA5E9", "system": "#94A3B8"}


def setup_page(title: str, icon: str = "🛡️", subtitle: str | None = None, hero: bool = False) -> None:
    st.set_page_config(page_title=f"{title} · Fraud Detection", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    config.ensure_directories()
    _init_db()
    with st.sidebar:
        st.markdown(f"**🛡️ Recruitment Fraud Detection**  \n<span class='muted'>v{config.APP_VERSION} · "
                    "Hybrid ML-DL</span>", unsafe_allow_html=True)
        st.text_input("Your name (recorded in the audit log)", key="actor_name", placeholder="e.g. Reviewer A")
    if hero:
        st.markdown(f"<div class='app-hero'><h1>{escape(title)}</h1><p>{escape(subtitle or '')}</p></div>",
                    unsafe_allow_html=True)
    else:
        st.title(f"{icon} {title}")
        if subtitle:
            st.caption(subtitle)


@st.cache_resource(show_spinner=False)
def _init_db():
    from src.database.connection import init_db

    init_db()
    return True


@st.cache_resource(show_spinner="Loading trained models…")
def get_manager():
    import threading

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
    if not code:
        st.info("Local mode: admin pages are not protected. Set ADMIN_ACCESS_CODE in .env to require an access code.",
                icon="🔓")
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


def pill(text: str, kind: str = "pill-info") -> str:
    return f"<span class='pill {kind}'>{escape(str(text))}</span>"


def card(title: str, body_html: str) -> None:
    st.markdown(f"<div class='card'><h4>{escape(title)}</h4>{body_html}</div>", unsafe_allow_html=True)


def empty_state(message: str, icon: str = "ℹ️") -> None:
    st.info(message, icon=icon)


def show_fig(fig) -> None:
    import matplotlib.pyplot as plt

    st.pyplot(fig, width="stretch")
    plt.close(fig)


def gauge(risk: float) -> str:
    pos = max(0.0, min(100.0, float(risk)))
    return (f"<div class='gauge'><div class='marker' style='left:calc({pos}% - 2px)'></div></div>"
            "<div class='gauge-scale'><span>0 Low</span><span>25</span><span>50</span><span>75</span><span>100 Critical</span></div>")


def render_result(result: dict) -> None:
    d = result["decision"]
    vclass, _ = PREDICTION_STYLE.get(d["prediction"], ("v-warn", "pill-warn"))
    c1, c2, c3 = st.columns([1.15, 1.35, 1.2])
    with c1:
        st.markdown(f"<div class='verdict {vclass}'><div class='label'>Prediction</div><div class='value'>"
                    f"{escape(d['prediction'])}</div><div class='muted' style='margin-top:6px'>Recommended action</div>"
                    f"<div style='font-weight:600'>{escape(d['recommended_action'])}</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='verdict'><div class='label'>Risk score</div><div class='value'>{d['risk_score']:.0f}"
                    f"<span class='muted' style='font-size:1rem'> / 100</span></div>{gauge(d['risk_score'])}"
                    f"<div style='margin-top:8px'>{pill(d['risk_category'] + ' risk', CATEGORY_PILL[d['risk_category']])}"
                    f"</div></div>", unsafe_allow_html=True)
    with c3:
        ms = "n/a" if d["model_score"] is None else f"{d['model_score']:.3f}"
        thr = "n/a" if d["threshold"] is None else f"{d['threshold']:.3f}"
        st.markdown(f"<div class='verdict'><div class='label'>Model confidence</div><div class='value' style='font-size:1.5rem'>"
                    f"{ms}</div><div class='muted'>{escape(d['score_label'])}</div><div class='muted'>Decision threshold "
                    f"{thr} · uncertainty: <b>{escape(d['uncertainty_status'])}</b></div></div>", unsafe_allow_html=True)

    if d["review_reasons"]:
        st.warning("**Why this needs human review:**\n\n" + "\n".join(f"- {r}" for r in d["review_reasons"]))

    left, right = st.columns([1.5, 1])
    with left:
        st.markdown("#### Fraud indicators and evidence")
        if not d["indicators"]:
            st.markdown("<div class='muted'>No rule-based indicators matched. This does not mean the listing is safe.</div>",
                        unsafe_allow_html=True)
        for ind in d["indicators"]:
            tags = pill(ind["severity"].upper(), SEVERITY_PILL[ind["severity"]]) + pill(ind["category"], "pill-info")
            if ind["weak"]:
                tags += pill("weak signal", "pill-grey")
            if ind["experimental"]:
                tags += pill("experimental", "pill-grey")
            ev = "".join(f"<div class='ev'>{escape(e)}</div>" for e in ind["evidence"][:3])
            st.markdown(f"<div class='ind'><div class='head'>{escape(ind['description'])}</div>{tags}{ev}</div>",
                        unsafe_allow_html=True)
    with right:
        st.markdown("#### Verify independently")
        st.markdown("\n".join(f"- {s}" for s in d["verification_steps"][:7]))
        st.markdown("#### Models used")
        comps = result.get("components", {})
        if comps:
            for key, c in comps.items():
                w = result.get("weights", {}).get(key)
                st.markdown(f"{pill(key.upper())} `{c['name']}` raw score **{c['raw']:.3f}** "
                            f"(threshold {c['threshold']:.3f}{', weight ' + format(w, '.2f') if w is not None else ''})",
                            unsafe_allow_html=True)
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
        st.info(f"🌐 Language analysis: {lang.get('note')} Scripts: {lang.get('script_shares')} "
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
    st.markdown(f"<div class='disclaimer'>⚠️ {escape(d['disclaimer'])}</div>", unsafe_allow_html=True)


def mode_selector(key: str = "mode") -> str:
    manager = get_manager()
    status = manager.status()
    options = ["hybrid", "ml", "dl"]
    if status.get("lstm"):
        options.append("lstm")
    default = config.load_settings()["hybrid"]["default_mode"]
    labels = {"hybrid": "Hybrid ML + DL", "ml": "ML only", "dl": "DL only (DistilBERT)", "lstm": "BiLSTM (experimental)"}
    choice = st.segmented_control("Detection mode", options, default=default if default in options else "hybrid",
                                  format_func=labels.get, key=key)
    if choice in ("hybrid", "dl") and not status.get("dl"):
        st.caption("⚠️ No transformer model trained yet — falls back to ML-only scoring.")
    return choice or "hybrid"
