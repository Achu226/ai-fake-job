import pandas as pd
import streamlit as st

import config
from src.evaluation.metrics import plot_confusion, plot_curves
from src.models import registry
from src.models.hybrid_model import load_profiles
from src.services.report_service import model_comparison
from src.ui.components import empty_state, setup_page, show_fig
from src.utils.metrics_helpers import read_json

setup_page("Model Evaluation", subtitle="All numbers below are computed from stored predictions on the held-out test split "
           "(never used for training, model selection or threshold tuning).")


def class_report(m: dict) -> pd.DataFrame:
    tn, fp, fn, tp = m["tn"], m["fp"], m["fn"], m["tp"]
    def prf(tp_, fp_, fn_):
        p = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        r = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)
    g, f = prf(tn, fn, fp), prf(tp, fp, fn)
    return pd.DataFrame([{"class": "Genuine (0)", "precision": g[0], "recall": g[1], "f1": g[2], "support": tn + fp},
                         {"class": "Fraudulent (1)", "precision": f[0], "recall": f[1], "f1": f[2], "support": tp + fn}])


profiles = load_profiles()
reg = registry.load_registry()
if not profiles and not reg["models"]:
    empty_state("No trained models yet. Train the baseline on the Model Training page.")
    st.stop()

tab_prof, tab_models, tab_cmp, tab_xd, tab_adv = st.tabs(
    ["Scoring profiles", "Individual models", "Model comparison", "Cross-dataset", "Adversarial robustness"])

with tab_prof:
    if not profiles:
        st.info("No calibrated profiles yet.")
    else:
        pid = st.selectbox("Profile", list(profiles), format_func=lambda p: f"{p} — {profiles[p]['mode']}")
        p = profiles[pid]
        m = p["test_metrics"]
        c = st.columns(3) + st.columns(3)
        for col, (k, label) in zip(c, [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
                                       ("average_precision", "Avg precision"), ("roc_auc", "ROC-AUC"),
                                       ("false_positive_rate", "False-positive rate")]):
            col.metric(label, "—" if m.get(k) is None else f"{m[k]:.3f}", border=True)
        st.caption(f"Components: {p['components']} · weights {p['weights']} ({p['weights_source']}) · calibration "
                   f"{p['calibration']['selected']} · threshold {p['threshold']:.3f} ({p['threshold_rule']})")
        a, b, cc = st.columns(3)
        with a:
            show_fig(plot_confusion(m["confusion_matrix"], f"Test confusion matrix (n={m['n']:,})"))
        with b:
            show_fig(plot_curves({pid: p["test_curves"]}, "pr", "Precision-recall (test)"))
        with cc:
            show_fig(plot_curves({pid: p["test_curves"]}, "roc", "ROC (test)"))
        st.markdown("**Classification report (test, at the validation-chosen threshold)**")
        st.dataframe(class_report(m), hide_index=True, width="stretch")
        cal = p["test_calibration"]
        st.markdown(f"**Calibration on test:** Brier {cal['brier_before']:.4f} → {cal['brier_after']:.4f}, "
                    f"ECE {cal['ece_before']:.4f} → {cal['ece_after']:.4f} (before → after calibration).")
        show_fig(plot_curves({pid: p["test_curves"]}, "rel", "Reliability diagram (test)"))
        st.caption("Accuracy is not shown as a headline metric: with ~5% fraud, predicting 'genuine' for everything "
                   "would already be ~95% accurate.")

with tab_models:
    rows = list(reg["models"].values())
    version = st.selectbox("Model version", [r["version"] for r in sorted(rows, key=lambda r: r.get("registered_at", ""),
                                                                            reverse=True)])
    meta = reg["models"][version]
    detail = read_json(config.BASE_DIR / meta.get("dir", "") / "metrics.json") or meta
    m = meta["test_metrics"]
    st.caption(f"{meta['kind']} · {meta['name']} · features: {meta.get('feature_set')} · trained {meta.get('trained_at')} "
               f"on {meta.get('train_rows', '?'):,} rows · threshold {meta['threshold']:.3f} ({meta.get('score_type')})")
    a, b = st.columns(2)
    with a:
        show_fig(plot_confusion(m["confusion_matrix"], "Test confusion matrix"))
    with b:
        if detail.get("test_curves"):
            show_fig(plot_curves({meta["name"]: detail["test_curves"]}, "pr", "Precision-recall (test)"))
    st.dataframe(class_report(m), hide_index=True, width="stretch")
    if meta.get("history"):
        st.markdown("**Training history**")
        st.dataframe(pd.DataFrame(meta["history"]), hide_index=True, width="stretch")
    if detail.get("top_terms"):
        st.markdown("**Most influential TF-IDF terms (actual model coefficients)**")
        c1, c2 = st.columns(2)
        c1.dataframe(pd.DataFrame(detail["top_terms"]["fraud"], columns=["term → fraud", "weight"]), hide_index=True)
        c2.dataframe(pd.DataFrame(detail["top_terms"]["genuine"], columns=["term → genuine", "weight"]), hide_index=True)

with tab_cmp:
    cmp = model_comparison()
    if cmp["ml_comparison"]:
        st.markdown("**Classical ML models** (same split; selection by validation AP)")
        st.dataframe(pd.DataFrame(cmp["ml_comparison"]["comparison"]), hide_index=True, width="stretch")
    if cmp["profiles"]:
        st.markdown("**Calibrated scoring profiles (ML, DL, hybrid)**")
        st.dataframe(pd.DataFrame(cmp["profiles"]), hide_index=True, width="stretch")
    curves = {pid: p["test_curves"] for pid, p in profiles.items()}
    if curves:
        a, b = st.columns(2)
        with a:
            show_fig(plot_curves(curves, "pr", "Precision-recall, all profiles (test)"))
        with b:
            show_fig(plot_curves(curves, "roc", "ROC, all profiles (test)"))

with tab_xd:
    reports = sorted(config.EXPERIMENT_REPORTS_DIR.glob("cross_dataset_*.json"), reverse=True) + \
              sorted(config.EXPERIMENT_REPORTS_DIR.glob("domain_shift_*.json"), reverse=True)
    if not reports:
        st.info("No cross-dataset results yet — run them in the Research Lab.")
    for path in reports[:6]:
        r = read_json(path)
        with st.expander(f"{r.get('protocol')} — {path.name}"):
            if "comparison" in r and r["comparison"]:
                st.dataframe(pd.DataFrame(r["comparison"]), hide_index=True, width="stretch")
            elif "in_domain_test" in r:
                st.dataframe(pd.DataFrame([{"split": "in-domain test", **{k: r["in_domain_test"][k] for k in
                                            ("precision", "recall", "f1", "average_precision", "roc_auc")}},
                                           {"split": "out-of-domain test", **{k: r["out_of_domain_test"][k] for k in
                                            ("precision", "recall", "f1", "average_precision", "roc_auc")}}]),
                             hide_index=True, width="stretch")
            st.json({k: v for k, v in r.items() if k not in ("external_curves", "validation", "comparison")}, expanded=False)

with tab_adv:
    reports = sorted(config.EXPERIMENT_REPORTS_DIR.glob("adversarial_*.json"), reverse=True)
    if not reports:
        st.info("No robustness results yet — run them in the Research Lab.")
    for path in reports[:4]:
        r = read_json(path)
        with st.expander(f"{r.get('model_version', '')} — {path.name}", expanded=path == reports[0]):
            st.dataframe(pd.DataFrame(r["results"]), hide_index=True, width="stretch")
            st.caption(r["definition"])
