import pandas as pd
import streamlit as st

import config
from src.data.dataset_loader import DatasetError, list_raw_datasets, load_csv, save_uploaded_dataset, suggest_mapping
from src.data.splitting import SplitConfig
from src.data.store import list_prepared, prepare_dataset_store
from src.data.validation import validate_dataset
from src.models import registry
from src.models.hybrid_model import build_profiles
from src.models.train_cnn import dataset_status, load_cnn_meta
from src.models.train_ml import available_models, train_ml_models
from src.models.train_transformer import device_info
from src.services.training_service import launch_background_job, list_jobs, record_training_summary, tail
from src.ui.components import actor, reload_models, require_admin, setup_page
from src.utils.paths import relative_to_base

setup_page("Model Training", subtitle="Prepare datasets, train and compare models, and manage checkpoints.")
require_admin()
settings = config.load_settings()

tab_data, tab_ml, tab_dl, tab_ckpt = st.tabs(["1 · Dataset", "2 · ML models", "3 · Transformer / LSTM", "4 · Checkpoints"])

with tab_data:
    st.markdown("Original files are never modified; cleaned copies and fixed split assignments are stored in "
                "`data/processed/<dataset_id>/`.")
    up = st.file_uploader("Upload a labeled CSV dataset", type=["csv"])
    if up is not None and st.button("Save upload"):
        path = save_uploaded_dataset(up.getvalue(), up.name)
        st.success(f"Saved to {relative_to_base(path)}")
    files = list_raw_datasets()
    if not files:
        st.warning("No CSV found in data/raw. Download `fake_job_postings.csv` (EMSCAD) — see README.")
        st.stop()
    chosen = st.selectbox("Dataset file", files, format_func=relative_to_base)
    try:
        raw = load_csv(chosen)
    except DatasetError as exc:
        st.error(str(exc))
        st.stop()
    mapping_guess = suggest_mapping(list(raw.columns))
    label_col = st.selectbox("Label column", list(raw.columns),
                             index=list(raw.columns).index(mapping_guess.get("fraudulent", raw.columns[-1])))
    report = validate_dataset(raw.rename(columns={label_col: "fraudulent"}) if label_col != "fraudulent" else raw)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{report.n_rows:,}", border=True)
    m2.metric("Genuine / Fraudulent", f"{report.class_distribution.get('genuine (0)', 0):,} / "
                                      f"{report.class_distribution.get('fraudulent (1)', 0):,}", border=True)
    m3.metric("Duplicate texts", f"{report.duplicate_texts:,}", border=True)
    m4.metric("Invalid / unlabeled", f"{report.invalid_label_count} / {report.unlabeled_count}", border=True)
    for e in report.errors:
        st.error(e)
    for w in report.warnings:
        st.warning(w)
    with st.expander("Missing values per column"):
        st.dataframe(pd.DataFrame({"missing": report.missing_values}).assign(
            share=lambda d: d["missing"] / max(1, report.n_rows)), width="stretch")
    st.markdown("**Preprocessing & split configuration**")
    c1, c2, c3, c4 = st.columns(4)
    val_frac = c1.number_input("Validation fraction", 0.05, 0.3, float(settings["split"]["val_fraction"]), 0.05)
    test_frac = c2.number_input("Test fraction", 0.05, 0.3, float(settings["split"]["test_fraction"]), 0.05)
    group = c3.toggle("Group-aware split (near-duplicates)", value=settings["split"]["group_aware"])
    near = c4.number_input("Near-duplicate cosine threshold", 0.7, 1.0,
                           float(settings["split"]["near_duplicate_threshold"]), 0.01, disabled=not group)
    seed = st.number_input("Random seed", 0, 10_000, int(settings["random_seed"]))
    dataset_id = st.text_input("Dataset id", config.DEFAULT_DATASET_ID if chosen == config.DEFAULT_DATASET_PATH
                               else chosen.stem.lower()[:40])
    if st.button("Prepare dataset (clean + split)", type="primary", disabled=not report.is_valid):
        mapping = {"fraudulent": label_col} if label_col != "fraudulent" else None
        with st.status("Preparing dataset…", expanded=True) as s:
            meta = prepare_dataset_store(chosen, dataset_id, SplitConfig(val_frac, test_frac, int(seed), group, near),
                                         mapping=mapping, progress=st.write)
            s.update(label="Dataset prepared", state="complete")
        st.json(meta["split_summary"])
    prepared = list_prepared()
    if prepared:
        st.markdown("**Prepared datasets**")
        st.dataframe(pd.DataFrame([{"dataset_id": m["dataset_id"], "source": m["source_file"],
                                    "rows": m["rows_after_cleaning"], "created": m["created_at"],
                                    "group_aware": m["split_config"]["group_aware"],
                                    **{f"{k}_rows": v["rows"] for k, v in m["split_summary"].items() if isinstance(v, dict)}}
                                   for m in prepared]), hide_index=True, width="stretch")

prepared_ids = [m["dataset_id"] for m in list_prepared()]

with tab_ml:
    if not prepared_ids:
        st.info("Prepare a dataset first.")
    else:
        ds_id = st.selectbox("Prepared dataset", prepared_ids, key="ml_ds")
        models = st.multiselect("Models", available_models(), default=available_models(),
                                help="logreg/linear_svm use TF-IDF text; random_forest/xgboost use compact TF-IDF + "
                                     "engineered structured features.")
        st.caption("Models are compared on validation average precision; the test split is scored once for reporting.")
        if st.button("Train selected models", type="primary", disabled=not models):
            with st.status("Training…", expanded=True) as s:
                summary = train_ml_models(ds_id, models, progress=st.write)
                record_training_summary(summary, actor=actor())
                st.write("Rebuilding calibrated scoring profiles on validation data…")
                build_profiles()
                reload_models()
                s.update(label="Training complete", state="complete")
            st.dataframe(pd.DataFrame(summary["comparison"]), hide_index=True, width="stretch")
            st.success(f"Selected: {summary['selected']}. Report: {summary['report_path']}")

with tab_dl:
    dev = device_info()
    st.markdown(f"**Compute:** `{dev['device']}`" + (f" — {dev.get('gpu_name')} ({dev.get('gpu_memory_gb')} GB)"
                                                     if dev.get("gpu_name") else " — CUDA not available, CPU fallback"))
    if not prepared_ids:
        st.info("Prepare a dataset first.")
    else:
        tcfg = settings["transformer"]
        with st.form("dl_form"):
            ds_id = st.selectbox("Prepared dataset", prepared_ids)
            c1, c2, c3 = st.columns(3)
            model_name = c1.text_input("Hugging Face model", tcfg["model_name"],
                                       help="e.g. distilbert-base-uncased, bert-base-uncased. Downloaded on first use.")
            epochs = c2.number_input("Epochs", 1, 10, int(tcfg["epochs"]))
            batch = c3.number_input("Batch size", 2, 64, int(tcfg["batch_size"]), help="8–16 fits a 6 GB GPU at 256 tokens")
            c4, c5, c6 = st.columns(3)
            max_len = c4.number_input("Max tokens", 64, 512, int(tcfg["max_length"]), 32)
            lr = c5.number_input("Learning rate", 1e-6, 1e-3, float(tcfg["learning_rate"]), format="%.1e")
            limit = c6.number_input("Max training rows (0 = all)", 0, 100_000, 0, 500)
            cpu = st.checkbox("Force CPU")
            go = st.form_submit_button("Start transformer training in background", type="primary")
        if go:
            args = ["--dataset-id", ds_id, "--model-name", model_name, "--epochs", int(epochs), "--batch-size", int(batch),
                    "--max-length", int(max_len), "--learning-rate", float(lr)]
            if limit:
                args += ["--max-train-samples", int(limit)]
            if cpu:
                args.append("--cpu")
            job = launch_background_job("train_transformer.py", args, actor())
            st.success(f"Started job {job['job_id']} (pid {job['pid']}). Progress appears below.")
        if st.button("Start BiLSTM training (experimental) in background"):
            job = launch_background_job("train_lstm.py", ["--dataset-id", prepared_ids[0]], actor())
            st.success(f"Started job {job['job_id']}.")
    st.markdown("**Background jobs**")
    jobs = list_jobs()
    if not jobs:
        st.caption("No jobs yet.")
    for job in jobs[:5]:
        log_text = tail(job["log"], 25)
        done = "TRAINING_COMPLETE" in log_text
        failed = "Traceback" in log_text or "ERROR" in log_text
        with st.expander(f"{'✅' if done else '❌' if failed else '⏳'} {job['job_id']}", expanded=not done and job is jobs[0]):
            st.code(log_text or "(no output yet)", language="text")
    c1, c2 = st.columns(2)
    if c1.button("Refresh job status"):
        st.rerun()
    if c2.button("Reload models into the app"):
        reload_models()
        st.success("Models reloaded.")
    cnn, cnn_meta = dataset_status(), load_cnn_meta()
    if cnn_meta:
        t = cnn_meta["test_metrics"]
        st.markdown(f"**Poster CNN (experimental):** trained {cnn_meta['trained_at'][:10]} on {cnn_meta['device']} · "
                    f"images {cnn['counts']} · test AP {t['average_precision']:.3f}, recall {t['recall']:.2f}, "
                    f"precision {t['precision']:.2f}. Not used for verdicts: on the synthetic posters (same designs "
                    "for both classes) pixels alone do not separate fake from real, so posters are judged by "
                    "OCR + text models. See reports/evaluations/poster_comparison.json.")
    else:
        st.markdown(f"**Poster CNN:** not trained. Needs ≥{cnn['min_per_class']} images per class in "
                    f"`data/images/{{genuine,fraudulent}}` (found {cnn['counts']}). Run "
                    "`scripts\\make_poster_dataset.py` then `scripts\\train_poster_cnn.py`.")

with tab_ckpt:
    reg = registry.load_registry()
    prod = reg["production"]
    rows = []
    for v, m in sorted(reg["models"].items(), key=lambda kv: kv[1].get("registered_at", ""), reverse=True):
        roles = [r for r, pv in prod.items() if pv == v]
        rows.append({"version": v, "kind": m["kind"], "name": m["name"], "feature_set": m.get("feature_set"),
                     "dataset": m.get("dataset_id"), "trained_at": m.get("trained_at"), "roles": ", ".join(roles),
                     "val_AP": m.get("val_metrics", {}).get("average_precision"),
                     "test_AP": m.get("test_metrics", {}).get("average_precision"),
                     "candidate_of": m.get("candidate_of"),
                     "exists": (config.BASE_DIR / m.get("path", "_missing_")).exists()})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        c1, c2, c3 = st.columns([2, 1, 1])
        version = c1.selectbox("Model version", [r["version"] for r in rows if r["exists"]])
        role = c2.selectbox("Assign role", ["ml_text", "ml_full", "dl", "lstm"])
        if c3.button("Set as production"):
            meta = registry.get_model_meta(version)
            valid = {"ml_text": meta["kind"] == "ml" and meta.get("feature_set") == "text", "ml_full": meta["kind"] == "ml",
                     "dl": meta["kind"] == "dl", "lstm": meta["kind"] == "lstm"}[role]
            if not valid:
                st.error("This model type cannot fill that role.")
            else:
                registry.set_production(role, version)
                build_profiles()
                reload_models()
                st.success(f"{version} is now production for {role}; scoring profiles rebuilt.")
    else:
        st.info("No checkpoints registered yet.")
