import platform

import pandas as pd
import streamlit as st

import config
from src.data.store import list_prepared
from src.database import repository as repo
from src.database.connection import database_status
from src.documents.ocr import tesseract_status
from src.features.risk_indicators import describe_rules
from src.models import registry
from src.models.hybrid_model import build_profiles
from src.models.train_transformer import device_info
from src.security.audit import audit
from src.ui.components import actor, reload_models, require_admin, setup_page
from src.utils.paths import relative_to_base

setup_page("Settings & System Information")
require_admin()
s = config.load_settings()

tab_sys, tab_llm, tab_thr, tab_priv, tab_rules, tab_audit = st.tabs(
    ["System", "Local LLM", "Thresholds & weights", "Privacy & retention", "Indicator rules", "Audit log"])

with tab_sys:
    dev = device_info()
    db = database_status()
    ocr = tesseract_status()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("App version", config.APP_VERSION, border=True)
    c2.metric("Compute", dev["device"].upper(), dev.get("gpu_name", "CPU only"), delta_color="off", border=True)
    c3.metric("Database", db.get("backend", "error"), "OK" if db["ok"] else "unavailable", border=True)
    c4.metric("Tesseract OCR", "available" if ocr["available"] else "missing", border=True)
    if not config.get_secret("ADMIN_ACCESS_CODE"):
        st.caption("Admin pages are open because no ADMIN_ACCESS_CODE is set in .env. That is fine on your own "
                   "computer; set one before sharing the app.")
    rdap = st.toggle("Look up the company website's registration date online (RDAP/WHOIS). Sends only the domain "
                     "name to rdap.org and the domain's registry.", value=s["domain"]["rdap_lookup"])
    if rdap != s["domain"]["rdap_lookup"]:
        config.save_settings({"domain": {"rdap_lookup": rdap}})
        audit("settings_changed", actor(), "domain", {"rdap_lookup": rdap})
        st.toast("Saved.")
    st.markdown("**Paths**")
    st.dataframe(pd.DataFrame([{"item": k, "path": relative_to_base(v)} for k, v in {
        "Raw datasets": config.RAW_DIR, "Processed datasets": config.PROCESSED_DIR,
        "External test sets": config.EXTERNAL_TEST_DIR, "Reviewed labels": config.REVIEWED_LABELS_DIR,
        "Model artefacts": config.ARTIFACTS_DIR, "Reports": config.REPORTS_DIR,
        "Reference logos": config.REFERENCE_LOGOS_DIR}.items()]), hide_index=True, width="stretch")
    st.markdown("**Prepared datasets**")
    st.dataframe(pd.DataFrame([{"id": m["dataset_id"], "source": m["source_file"], "sha256": m["source_sha256"][:16] + "…",
                                "rows": m["rows_after_cleaning"]} for m in list_prepared()]), hide_index=True)
    st.markdown("**Production models**")
    st.json(registry.load_registry()["production"])
    st.caption(f"Python {platform.python_version()} · torch {dev.get('torch')} · DB {db.get('url', '')} · "
               f"tables: {len(db.get('tables', []))}")
    if not ocr["available"]:
        st.caption(ocr["message"])
    if db.get("backend") == "sqlite":
        st.caption("SQLite is intended for single-user local use. For multi-user deployment set DATABASE_URL to "
                   "PostgreSQL/MySQL and add authentication in front of Streamlit.")

with tab_thr:
    with st.form("thresholds"):
        st.markdown("**Decision engine**")
        d = s["decision"]
        c1, c2, c3 = st.columns(3)
        margin = c1.number_input("Uncertainty margin around threshold", 0.0, 0.5, float(d["uncertainty_margin"]), 0.01)
        disagree = c2.number_input("ML/DL disagreement gap", 0.0, 1.0, float(d["disagreement_threshold"]), 0.05)
        min_words = c3.number_input("Minimum words for a confident decision", 0, 200, int(d["min_words"]))
        c4, c5 = st.columns(2)
        w_model = c4.slider("Weight of model score in the risk score", 0.0, 1.0, float(d["model_weight_in_risk"]), 0.05)
        fallback = c5.number_input("Fallback threshold (uncalibrated)", 0.05, 0.95, float(d["fallback_threshold"]), 0.01)
        st.markdown("**Risk category bands (upper bounds)**")
        b = s["risk_bands"]
        b1, b2, b3 = st.columns(3)
        low = b1.number_input("Low < ", 1, 99, int(b["low"]))
        med = b2.number_input("Medium < ", 1, 99, int(b["medium"]))
        high = b3.number_input("High < (≥ is Critical)", 1, 99, int(b["high"]))
        st.markdown("**Hybrid combination**")
        h = s["hybrid"]
        h1, h2, h3, h4 = st.columns(4)
        mode = h1.selectbox("Default mode", ["hybrid", "ml", "dl"], index=["hybrid", "ml", "dl"].index(h["default_mode"]))
        tuned = h2.toggle("Use validation-tuned weights", value=h["use_tuned_weights"])
        ml_w = h3.number_input("ML weight (if not tuned)", 0.0, 1.0, float(h["ml_weight"]), 0.05)
        dl_w = h4.number_input("DL weight (if not tuned)", 0.0, 1.0, float(h["dl_weight"]), 0.05)
        cal = st.selectbox("Calibration method", ["platt", "isotonic", "auto"],
                           index=["platt", "isotonic", "auto"].index(h.get("calibration_method", "platt")))
        if st.form_submit_button("Save and rebuild scoring profiles", type="primary"):
            if not low < med < high:
                st.error("Bands must satisfy Low < Medium < High.")
            else:
                config.save_settings({"decision": {"uncertainty_margin": margin, "disagreement_threshold": disagree,
                                                   "min_words": int(min_words), "model_weight_in_risk": w_model,
                                                   "fallback_threshold": fallback},
                                      "risk_bands": {"low": low, "medium": med, "high": high},
                                      "hybrid": {"default_mode": mode, "use_tuned_weights": tuned, "ml_weight": ml_w,
                                                 "dl_weight": dl_w, "calibration_method": cal}})
                with st.spinner("Re-fitting calibration and thresholds on validation data…"):
                    build_profiles()
                reload_models()
                audit("settings_changed", actor(), "thresholds")
                st.success("Saved.")
    if s["decision"].get("threshold_overrides"):
        st.info(f"Operating-threshold overrides from the cost-sensitive analysis: {s['decision']['threshold_overrides']}")

with tab_llm:
    from src.llm import ollama

    llm_status = ollama.status(max_age=0)
    if not llm_status["available"]:
        st.warning("Ollama is not reachable at " + config.OLLAMA_URL + ". Install it from ollama.com and run "
                   "`ollama pull qwen3.5:4b` (a vision model, so it can also read posters).")
    with st.form("llm"):
        enabled = st.toggle("Offer a local LLM second opinion", value=s["llm"]["enabled"])
        models = [m for m in llm_status["models"] if "embed" not in m and not m.startswith("bge")] or [s["llm"]["model"]]
        current = s["llm"]["model"] if s["llm"]["model"] in models else models[0]
        model = st.selectbox("Model", models, index=models.index(current),
                             help="Poster reading needs a vision-capable model (e.g. qwen3.5, gemma3, llava).")
        timeout = st.number_input("Timeout (seconds)", 10, 900, int(s["llm"]["timeout_seconds"]))
        if st.form_submit_button("Save"):
            config.save_settings({"llm": {"enabled": enabled, "model": model, "timeout_seconds": int(timeout)}})
            audit("settings_changed", actor(), "llm", {"enabled": enabled, "model": model})
            st.success("Saved.")
    st.caption("The LLM never changes the model verdict. Its answer is validated and shown as a second opinion.")

with tab_priv:
    p = s["privacy"]
    with st.form("privacy"):
        days = st.number_input("Retention period for stored submissions (days)", 1, 3650, int(p["retention_days"]))
        raw = st.toggle("Store raw (unredacted) text — not recommended", value=p["store_raw_text"])
        if st.form_submit_button("Save privacy settings"):
            config.save_settings({"privacy": {"retention_days": int(days), "store_raw_text": raw}})
            audit("settings_changed", actor(), "privacy", {"retention_days": int(days), "store_raw_text": raw})
            st.success("Saved. Applies to new submissions.")
    st.markdown("Submissions past their retention date are deleted together with their predictions, timeline events, "
                "fingerprints and matches.")
    confirm = st.checkbox("I understand expired records will be permanently deleted")
    if st.button("Purge expired records now", disabled=not confirm):
        n = repo.purge_expired()
        audit("retention_purge", actor(), None, {"deleted_submissions": n})
        st.success(f"Deleted {n} expired submission(s).")
    st.caption("Keyed-hash secret: set PRIVACY_HASH_KEY in .env (otherwise a local key is generated in "
               "artifacts/.privacy_key, which is git-ignored).")

with tab_rules:
    st.dataframe(pd.DataFrame(describe_rules()), hide_index=True, width="stretch")
    st.caption("Weak indicators can never by themselves make a case 'Fake' or 'Needs Review'. Experimental code-mixed "
               "rules are unvalidated.")

with tab_audit:
    logs = repo.list_audit(300)
    if logs:
        st.dataframe(pd.DataFrame(logs), hide_index=True, width="stretch")
    else:
        st.caption("No audit events yet.")
