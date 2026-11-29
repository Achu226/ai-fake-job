import pandas as pd
import streamlit as st

import config
from src.data.dataset_loader import (CATEGORICAL_FIELDS, BINARY_FIELDS, TEXT_FIELDS, DatasetError, load_csv,
                                     save_uploaded_dataset, suggest_mapping)
from src.data.store import list_prepared
from src.database import repository as repo
from src.evaluation import adversarial, cost_sensitive, cross_dataset, limited_data
from src.evaluation.metrics import _fig
from src.models.hybrid_model import load_profiles, profile_scores
from src.security.audit import audit
from src.services.report_service import to_csv_bytes, to_json_bytes
from src.ui.components import actor, empty_state, get_manager, require_admin, setup_page, show_fig
from src.utils.metrics_helpers import write_json, timestamp_slug

setup_page("Research Lab", subtitle="Reproducible experiments. Every result here is computed on demand from real data "
           "and saved under reports/experiments/.")
require_admin()
manager = get_manager()
prepared = [m["dataset_id"] for m in list_prepared()]
if not prepared or not manager.status().get("ml_text"):
    empty_state("Prepare a dataset and train the baseline model first (Model Training page).")
    st.stop()

tab_xd, tab_adv, tab_ld, tab_cost = st.tabs(["Cross-dataset generalisation", "Adversarial robustness",
                                             "Limited labeled data", "Cost-sensitive thresholds"])

# ------------------------------------------------------------------ Feature 1
with tab_xd:
    st.markdown("**Protocol A — independent external dataset.** The production model is applied *frozen* to an "
                "uploaded dataset; nothing is fitted on it. Threshold and calibration come from the source validation "
                "split. Rows duplicating source training rows are removed. This differs from a random train/test split.")
    up = st.file_uploader("External labeled CSV", type=["csv"], key="xd_upload")
    if up is not None:
        try:
            ext = load_csv(up.getvalue())
        except DatasetError as exc:
            st.error(str(exc))
            st.stop()
        st.caption(f"{len(ext):,} rows · columns: {', '.join(ext.columns[:20])}")
        guess = suggest_mapping(list(ext.columns))
        cols = ["(none)"] + list(ext.columns)
        st.markdown("Schema mapping (external column → expected field)")
        mapping = {}
        grid = st.columns(4)
        for i, field in enumerate(["fraudulent"] + TEXT_FIELDS + BINARY_FIELDS + CATEGORICAL_FIELDS):
            default = guess.get(field)
            sel = grid[i % 4].selectbox(field, cols, index=cols.index(default) if default in cols else 0, key=f"map_{field}")
            if sel != "(none)":
                mapping[field] = sel
        mode = st.segmented_control("Model", ["ml", "hybrid", "dl"], default="ml", key="xd_mode")
        if st.button("Run cross-dataset evaluation", type="primary", disabled="fraudulent" not in mapping):
            save_uploaded_dataset(up.getvalue(), up.name, external=True)
            with st.status("Evaluating…", expanded=True) as s:
                rep = cross_dataset.evaluate_external(ext, mapping, "fraudulent", manager, mode or "ml",
                                                      prepared[0], up.name.rsplit(".", 1)[0], progress=st.write)
                s.update(state="complete")
            if not rep.get("ok"):
                for e in rep.get("errors", []):
                    st.error(e)
            else:
                repo.record_evaluation_run(kind="cross_dataset", model_version=rep["model_version"],
                                           metrics=rep["external_metrics"], report_path=rep["report_path"])
                audit("cross_dataset_evaluation", actor(), rep["report_path"])
                for issue in rep["compatibility"]["issues"]:
                    st.warning(issue)
                st.write(f"Rows evaluated: {rep['rows_evaluated']:,} · removed as duplicates of training rows: "
                         f"{rep['overlap_with_training_removed']:,}")
                st.dataframe(pd.DataFrame(rep["comparison"]), hide_index=True, width="stretch")
                st.download_button("Download JSON report", to_json_bytes(rep), "cross_dataset_report.json")
    st.divider()
    st.markdown("**Protocol B — within-dataset domain shift** (*not* an independent dataset): train a fresh TF-IDF + "
                "LR baseline on one sub-population and compare in-domain vs out-of-domain test performance.")
    c1, c2 = st.columns(2)
    column = c1.selectbox("Shift attribute", ["country", "industry", "function", "employment_type"])
    values = c2.text_input("Source-domain values (comma separated; blank = most frequent)", "US" if column == "country" else "")
    if st.button("Run domain-shift experiment"):
        with st.spinner("Training and evaluating…"):
            rep = cross_dataset.domain_shift_experiment(prepared[0], column,
                                                        [v.strip() for v in values.split(",") if v.strip()] or None)
        if not rep.get("ok"):
            st.error("; ".join(rep["errors"]))
        else:
            st.caption(f"{rep['protocol']} · sizes {rep['sizes']} · fraud rates {rep['fraud_rates']}")
            st.dataframe(pd.DataFrame([{"split": "in-domain test", **rep["in_domain_test"]},
                                       {"split": "out-of-domain test", **rep["out_of_domain_test"]}])[
                ["split", "n", "positives", "precision", "recall", "f1", "average_precision", "roc_auc",
                 "false_positive_rate"]], hide_index=True, width="stretch")
            st.download_button("Download JSON report", to_json_bytes(rep), "domain_shift_report.json")

# ------------------------------------------------------------------ Feature 2
with tab_adv:
    st.markdown("Fixed evaluation set: **all fraudulent test rows + a seeded sample of genuine test rows**. Labels are "
                "never changed. *Harmless* = formatting only; *obfuscation* = same meaning, different surface form; "
                "*semantic* = may change the meaning (reported separately).")
    c1, c2, c3 = st.columns(3)
    mode = c1.segmented_control("Model", ["ml", "hybrid", "dl"], default="ml", key="adv_mode")
    n_gen = c2.number_input("Genuine rows sampled", 100, 3000, 500, 100)
    seed = c3.number_input("Seed", 0, 10_000, 42, key="adv_seed")
    perts = st.multiselect("Perturbations", list(adversarial.PERTURBATIONS), default=list(adversarial.PERTURBATIONS),
                           format_func=lambda p: f"{p} ({adversarial.PERTURBATIONS[p][1]})")
    if st.button("Run robustness test", type="primary", disabled=not perts):
        with st.status("Scoring original and perturbed texts…", expanded=True) as s:
            rep = adversarial.run_experiment(manager, mode or "ml", int(n_gen), perts, int(seed), prepared[0],
                                             progress=st.write)
            s.update(state="complete")
        st.session_state["adv_report"] = rep
        audit("adversarial_experiment", actor(), rep["report_path"])
    rep = st.session_state.get("adv_report")
    if rep:
        st.caption(f"{rep['model_version']} · threshold {rep['threshold']:.3f} · {rep['n_fraud']} fraud / "
                   f"{rep['n_rows']} rows · detected originally: {rep['baseline_detected_frauds']}")
        st.dataframe(pd.DataFrame(rep["results"]), hide_index=True, width="stretch")
        show_fig(adversarial.plot_robustness(rep))
        if rep["evasion_examples"]:
            with st.expander("Examples that evaded detection"):
                st.dataframe(pd.DataFrame(rep["evasion_examples"]), hide_index=True, width="stretch")
        st.download_button("Download JSON report", to_json_bytes(rep), "adversarial_report.json")

# ------------------------------------------------------------------ Feature 6
with tab_ld:
    st.markdown("TF-IDF + Logistic Regression trained on small labeled subsets; evaluated on the fixed test split with "
                "thresholds from validation. Unlabeled rows in the self-training experiment keep **hidden** labels — they "
                "are never assumed to be genuine.")
    c1, c2, c3 = st.columns(3)
    sizes = c1.text_input("Subset sizes", "50, 100, 250, 500, 1000, 2500")
    ks = c2.text_input("Few-shot k (per class)", "5, 10, 25")
    seeds = c3.text_input("Seeds", "0, 1, 2")
    st_sizes = st.text_input("Self-training labeled sizes (blank = skip; slower)", "100, 500")
    if st.button("Run limited-data experiments", type="primary"):
        parse = lambda s: tuple(int(x) for x in s.replace(" ", "").split(",") if x)  # noqa: E731
        with st.status("Running experiments…", expanded=True) as s:
            rep = limited_data.run_limited_data(prepared[0], parse(sizes), parse(ks), parse(seeds), parse(st_sizes),
                                                progress=st.write)
            s.update(state="complete")
        st.session_state["ld_report"] = rep
        repo.record_evaluation_run(kind="limited_data", model_version="tfidf-logreg (experiment)",
                                   metrics={"aggregate": rep["aggregate"]}, report_path=rep["report_path"])
    rep = st.session_state.get("ld_report")
    if rep:
        show_fig(limited_data.plot_limited_data(rep))
        st.dataframe(pd.DataFrame(rep["aggregate"]), hide_index=True, width="stretch")
        st.download_button("Download runs (CSV)", to_csv_bytes(rep["runs"]), "limited_data_runs.csv")

# ------------------------------------------------------------------ Feature 7
with tab_cost:
    profiles = load_profiles()
    if not profiles:
        st.info("No calibrated profiles available.")
    else:
        settings = config.load_settings()
        c1, c2, c3 = st.columns(3)
        pid = c1.selectbox("Scoring profile", list(profiles))
        c_fn = c2.number_input("Cost of a missed scam (false negative)", 0.1, 1000.0,
                               float(settings["cost"]["false_negative_cost"]))
        c_fp = c3.number_input("Cost of flagging a genuine job (false positive)", 0.1, 1000.0,
                               float(settings["cost"]["false_positive_cost"]))
        c4, c5, c6 = st.columns(3)
        objective = c4.selectbox("Objective", list(cost_sensitive.OBJECTIVES), format_func=cost_sensitive.OBJECTIVES.get)
        recall_target = c5.slider("Recall target", 0.5, 1.0, 0.9, 0.01)
        precision_floor = c6.slider("Precision floor", 0.1, 1.0, 0.5, 0.05)
        _, yv, sv = profile_scores(profiles[pid], "val")
        _, yt, scores_t = profile_scores(profiles[pid], "test")
        res = cost_sensitive.analyze(yv, sv, yt, scores_t, c_fn, c_fp, objective, recall_target, precision_floor)
        rec, tm = res["recommended"], res["test_at_recommended"]
        m = st.columns(3) + st.columns(2)
        m[0].metric("Recommended threshold", f"{rec['threshold']:.3f}", border=True)
        m[1].metric("Test recall", f"{tm['recall']:.3f}", border=True)
        m[2].metric("Test precision", f"{tm['precision']:.3f}", border=True)
        m[3].metric("Missed scams (FN)", f"{tm['fn']}", border=True)
        m[4].metric("Flagged genuine (FP)", f"{tm['fp']} ({tm['false_positive_rate']:.1%})", border=True)
        st.caption("Threshold chosen on validation; numbers above are from the independent test split. Costs are your "
                   "assumptions. Raising recall towards 100% increases the number of genuine jobs flagged.")
        sweep = res["sweep"]
        fig, ax = _fig((7, 3.6))
        ax.plot(sweep["threshold"], sweep["fn"], label="false negatives (val)", color="#B8433A", lw=2)
        ax.plot(sweep["threshold"], sweep["fp"], label="false positives (val)", color="#5B6B8C", lw=2)
        ax2 = ax.twinx()
        ax2.plot(sweep["threshold"], sweep["expected_cost"], label="expected cost", color="#3E8A80", ls="--")
        ax.axvline(rec["threshold"], color="#8A8F94", lw=1)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(bottom=0)
        ax2.set_ylim(bottom=0)
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Count (symlog)")
        ax2.set_ylabel("Expected cost")
        ax.legend(loc="upper center", fontsize=8, frameon=False)
        show_fig(fig)
        a, b = st.columns(2)
        a.markdown("**Objective comparison (test results)**")
        a.dataframe(pd.DataFrame(res["objective_comparison"]), hide_index=True, width="stretch")
        b.markdown("**Recall at precision levels (validation)**")
        b.dataframe(pd.DataFrame(res["recall_at_precision_val"]), hide_index=True, width="stretch")
        with st.expander("Full validation threshold sweep"):
            st.dataframe(sweep, hide_index=True, width="stretch")
        c1, c2, c3 = st.columns(3)
        if c1.button("Save report"):
            path = config.EXPERIMENT_REPORTS_DIR / f"cost_sensitive_{pid}_{timestamp_slug()}.json"
            write_json(path, {**{k: v for k, v in res.items() if k != "sweep"}, "profile": pid,
                              "sweep": sweep.to_dict("records")})
            st.success(f"Saved {path.name}")
        if c2.button(f"Apply {rec['threshold']:.3f} as operating threshold for {pid}"):
            overrides = dict(settings["decision"].get("threshold_overrides") or {})
            overrides[pid] = float(rec["threshold"])
            config.save_settings({"decision": {"threshold_overrides": overrides},
                                  "cost": {"false_negative_cost": c_fn, "false_positive_cost": c_fp}})
            audit("threshold_override", actor(), pid, {"threshold": float(rec["threshold"]), "objective": objective})
            st.success("Saved. New analyses with this profile use the new threshold.")
        if c3.button("Reset to validation-tuned default"):
            overrides = dict(settings["decision"].get("threshold_overrides") or {})
            overrides.pop(pid, None)
            config.save_settings({"decision": {"threshold_overrides": overrides}})
            st.success("Reset.")
