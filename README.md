<div align="center">

# 🛡️ FraudShield

**Got a job offer that feels too good? Check it before you pay, share or reply.**

A free, offline fake-job and recruitment-scam checker for job seekers in India: job adverts, LinkedIn/Naukri links,
posters, WhatsApp/Telegram chats, recruiter profiles and Hindi/Hinglish messages.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DistilBERT-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/tests-180%20passing-2E7D32)
![Runs offline](https://img.shields.io/badge/runs-100%25%20offline-455A64)

</div>

<p align="center"><img src="docs/images/result.png" alt="FraudShield flags a fake work-from-home offer as Fake, risk 88 of 100, with the evidence behind it" width="900"></p>

## What it does

| Check | How |
|---|---|
| 🔗 **Job link** | Is the LinkedIn / Naukri / Indeed link real, or a look-alike site like `linkedln.com`? Then scores the job text |
| 📄 **Job advert** | Classical ML + fine-tuned DistilBERT hybrid, plus 20+ transparent scam rules showing the exact words that triggered them |
| 🖼️ **Job poster** | Reads the poster with OCR, decodes QR codes, catches design-template contacts like `+123-456-7890` |
| 💬 **WhatsApp / Telegram chat** | Import an exported chat, pick the recruiter, check only their messages |
| 🇮🇳 **Hindi & Hinglish** | Devanagari and romanised Hinglish rules plus an Indian scam-message model (Telegram "task" scams, fees, OTP requests) |
| 🏢 **Company check** | Claims to be TCS / Infosys / Amazon but uses Gmail or `infosys-careers.in`? Flagged |
| 👤 **Recruiter profile** | Fake-account model for Instagram / Facebook / Telegram recruiters |
| 🚩 **Community reports** | Report a scam once; anyone who later checks the same phone, UPI ID, e-mail or website is warned |
| 🧩 **Browser extension** | A *Check this job* button on LinkedIn, Naukri, Indeed and 5 more job sites |
| 📊 **Bulk CSV, API, reports** | Check up to 2,000 adverts at once, REST API, complaint PDF for cybercrime.gov.in |

Every result says **Fake**, **Genuine** or **Needs Review**, with a 0–100 risk score, the evidence, and what to verify
next. Nothing leaves your computer: no cloud APIs, and the optional LLM second opinion runs locally with Ollama.

### How well it works (measured on held-out test data)

| Model | Test set | Precision | Recall (fakes caught) |
|---|---|---|---|
| ML + DistilBERT hybrid (job adverts) | 2,554 EMSCAD postings | **0.92** | **0.75** |
| Indian scam-message model | 234 real Indian SMS and messages | **0.89** | **0.87** |

<p align="center"><img src="docs/images/home.png" alt="FraudShield home page with a paste box and quick links to check a job link, poster, recruiter profile or full advert" width="900"></p>

## Quick start (Windows)

```powershell
git clone https://github.com/Achu226/ai-fake-job.git
cd ai-fake-job
.\start.bat
```

`start.bat` sets up Python, the database and the baseline models, then opens <http://localhost:8501>. Download the
dataset first ([§7](#7-dataset)); full setup (GPU, OCR, training) is in [§8](#8-installation-windows-powershell) and
[§9](#9-usage).

---

# Full project report: Hybrid ML-DL Based Fake Job and Recruitment Fraud Detection Platform

A research-oriented Streamlit application that analyses job advertisements, recruiter messages, screenshots and
documents for recruitment-fraud risk. It combines transparent rule-based indicators, classical machine learning
(TF-IDF + Logistic Regression / Linear SVM / Random Forest / XGBoost), a fine-tuned DistilBERT transformer, a
calibrated hybrid score, a decision engine with an explicit **Needs Review** state, human review (active learning),
an evidence timeline, privacy-safe case matching and seven reproducible research experiments.

> **Disclaimer.** Every output is an automated risk assessment, **not proof** of fraud or legitimacy. A low score
> never guarantees safety. Verify employers through official channels before sharing personal data or paying anything.

---

## 1. Abstract

Online recruitment fraud ("fake jobs") lures candidates into paying fees, handing over identity or bank details, or
acting as money mules. This project builds a complete, locally-runnable detection platform. On the public EMSCAD
dataset (17,880 postings, 4.8 % fraudulent) with a leakage-safe group-aware split, the best single model (TF-IDF +
Linear SVM) reaches a test average precision (AP) of **0.841**; the validation-tuned hybrid of that model with a
fine-tuned DistilBERT reaches **AP 0.849, precision 0.921 and recall 0.750** at the validation-chosen threshold. The
system reports *why* (matched phrases, missing information, model agreement), routes uncertain cases to humans,
and quantifies robustness, cross-domain generalisation, low-label performance and the cost of missed scams.

## 2. Problem statement

Job seekers cannot easily tell legitimate offers from scams, and platforms face a severe class imbalance (≈5 % fraud),
adversarial wording, new scam patterns with few labels, multilingual/code-mixed messages and content arriving as
screenshots or documents. A useful system must (a) detect fraud with measured — not claimed — accuracy, (b) explain
its evidence, (c) know when it is unsure, and (d) protect the personal data it handles.

## 3. Existing systems and limitations

* Keyword blocklists: transparent but easily evaded by rewording; high false-positive rates.
* Single black-box classifiers (often reported with accuracy on random splits): accuracy is misleading at 5 % prevalence,
  random splits leak near-duplicate re-posted scams between train and test, and scores are presented as probabilities
  without calibration.
* No human-in-the-loop, no evidence history, no handling of screenshots/documents, and no privacy controls.

## 4. Proposed system

| Layer | What it does |
|---|---|
| Input | Job form (text + structured fields), screenshots (OCR), PDF/DOCX/TXT, recruiter messages, optional website |
| Preprocessing | Unicode/HTML normalisation, identifier tokenisation, field combination, schema validation, group-aware splitting |
| Evidence | 15 transparent regex/structured rules (payment requests, ID/bank requests, mule activity, off-platform contact, urgency, unrealistic pay, no interview, URL shorteners, code-mixed fee phrases …) + offline domain checks + script/code-mixing detection |
| Models | ML: TF-IDF+LR, TF-IDF+Linear SVM, RF and XGBoost on TF-IDF+engineered features; DL: DistilBERT fine-tuned with PyTorch; experimental BiLSTM |
| Hybrid | `hybrid = Σ wᵢ·sᵢ / Σ wᵢ` over *available* model scores, weights tuned on validation AP, Platt-calibrated on validation |
| Decision engine | Prediction (Fake / Genuine / Needs Review), risk score 0–100, category, action, uncertainty, agreement, evidence |
| Persistence | SQLAlchemy (SQLite by default; PostgreSQL/MySQL via `DATABASE_URL`) |
| Human loop | Review queue, consensus/dispute/adjudication, verified-label export, approved retraining with before/after metrics |
| Research | Cross-dataset, adversarial robustness, limited data, cost-sensitive thresholds, timeline, case matching, active learning |

### Architecture

```
            ┌──────────── Streamlit UI (app.py router + pages/) ─────────────┐
            │ Analyze · Scanner · Messages · Training · Evaluation · Research │
            │ Review · Timeline · Case matching · Reports · Settings          │
            └───────────────┬───────────────────────────────┬─────────────────┘
                            │                               │
                 src/services (detection, decision engine, review, reports, training)
                            │
   ┌────────────┬───────────┼─────────────┬──────────────┬──────────────┬─────────────┐
 src/data    src/features  src/models    src/evaluation  src/research   src/documents  src/security
 load/valid  rules, TF-IDF train_ml/dl   metrics, cross- active learn., OCR, PDF,     file valid.,
 preprocess  structured,   hybrid, calib dataset, adver- timeline, case DOCX          privacy, audit
 split/store URL, language predict       sarial, limited matching
             logo          registry      data, cost
                            │
            artifacts/ (models, registry, profiles)   data/ (raw, processed, …)   SQLite DB   reports/
```

## 5. Features and modules

| # | Page | Main modules |
|---|---|---|
| 1 | Home dashboard — dataset stats, model status, detection statistics, latest analyses | `pages/0_Home.py` |
| 2 | Analyze Job — text + structured fields, website, mode (hybrid/ML/DL) | `src/services/detection_service.py`, `decision_engine.py` |
| 3 | Screenshot & Document Scanner — OCR/PDF/DOCX/TXT, editable extracted text, logo impersonation check | `src/documents/*`, `src/features/image_features.py` |
| 4 | Recruitment Message Analyzer — e-mails/chats, code-mixed detection | `src/features/language.py`, `risk_indicators.py` |
| 5 | Model Training — dataset validation, split config, ML training, background transformer/LSTM jobs, checkpoints | `src/models/train_*.py`, `training_service.py` |
| 6 | Model Evaluation — classification report, confusion matrix, PR/ROC, reliability, comparison, cross-dataset & adversarial results | `src/evaluation/metrics.py` |
| 7 | Research Lab — the four quantitative experiments | `src/evaluation/{cross_dataset,adversarial,limited_data,cost_sensitive}.py` |
| 8 | Review Center — queue, uncertainty ranking, decisions, history, verified-label export, approved retraining | `src/research/active_learning.py` |
| 9 | Evidence Timeline — submissions, listing changes, risk changes, reports, evidence files (SHA-256), verifications | `src/research/evidence_timeline.py` |
| 10 | Case Matching — keyed-hash identifier matching + TF-IDF similarity, masked identifiers | `src/research/case_matching.py`, `src/security/privacy.py` |
| 11 | Reports & Exports — CSV/JSON predictions, evaluation summaries, case reports, ZIP of report files | `src/services/report_service.py` |
| 12 | Settings & System — CUDA/CPU, DB status, OCR status, local LLM model, thresholds, weights, calibration, retention, rules, audit log | `config.py` |
| 13 | **Job Poster Check** — poster photo/screenshot → Tesseract OCR or local vision LLM transcription, QR-code decoding + link checks, poster-specific rules, then the hybrid ML-DL score | `pages/12_Poster_Check.py`, `src/features/poster.py` |
| 14 | **Recruiter Profile Check** — Instagram/Facebook/Telegram recruiter account: fake-account model (Logistic Regression, Random Forest, XGBoost, PyTorch MLP) + recruitment-scam bio/handle/link rules | `pages/13_Profile_Check.py`, `src/social/profile.py` |
| 15 | **Local LLM second opinion** (optional, Ollama, offline) on every check; validated JSON, never overrides the model verdict | `src/llm/ollama.py` |
| 16 | **Bulk CSV check** — upload a CSV (up to 2,000 rows), map its columns, get every advert's verdict, risk and warning signs; download the results. Nothing is saved | `pages/15_Bulk_Check.py`, `src/services/bulk_service.py` |
| 17 | **Job Link Check** — paste a LinkedIn/Naukri/Indeed (15 portals) link: real-portal and job-id check, look-alike domain detection; then paste the page text (Ctrl+A, Ctrl+C), menus and portal banners are stripped and the job is scored. Nothing is fetched (portals block and forbid scraping) | `pages/16_Job_Link.py`, `src/features/job_link.py` |
| 18 | **Template-placeholder contacts** — posters/adverts with design-template contacts (+123-456-7890, reallygreatsite.com, lorem ipsum) are flagged high-severity → *Needs Review* (evidence-only rule, not a model feature) | `src/features/risk_indicators.py` (`EVIDENCE_RULES`) |
| 19 | **Company check** — a job claiming to be TCS, Infosys, Amazon, HDFC Bank… (24 brands) but using a Gmail address or a look-alike domain (infosys-careers.in) is flagged high-severity; hiring platforms (Workday, Greenhouse, Naukri…) are allowed | `src/features/company_check.py` |
| 20 | **WhatsApp / Telegram chat import** — upload WhatsApp *Export chat* (.txt/.zip, Android or iPhone) or Telegram Desktop JSON; pick the recruiter and only their messages are checked | `pages/3_Message_Analyzer.py`, `src/features/chat_import.py` |
| 21 | **Community scam reports** — "This is a scam: report it" on every result; any later check with the same phone, e-mail, UPI ID or website (keyed-hash match, never plain text) gets a high-severity *reported by others* warning. Reviewer-confirmed frauds count too | `src/services/detection_service.py` (`community_indicators`) |
| 22 | **Hindi / Hinglish** — Devanagari and romanised Hinglish rules (fees, documents/OTP, easy money, urgency) + Telegram task-scam rule, and an Indian scam-message model for chats and Hindi/Hinglish text (see §7) | `src/features/risk_indicators.py`, `src/models/message_model.py` |
| 23 | **Browser extension** — Chrome/Edge button *Check this job* on LinkedIn, Naukri, Indeed, foundit, Glassdoor, Internshala, Shine, apna; sends the page text only to your local API (`/v1/link`) | `extension/` |
| 24 | **Scam route map + receipt** — a suspicious result is shown as a five-stop route (bait, shortcut, ask, more demands, gone) with "you are here", plus a PNG receipt to share that holds no names, contacts or message text. Rules can only reach stop 3; stops 4-5 say what often comes next. Never shown for *Genuine* | `src/services/scam_route.py`, `src/ui/components.py` |
| 25 | **"I already paid" help** — under every result that is not *Genuine*: tick what happened (paid, shared ID/bank details, shared OTP/screen) and get the steps in order (1930, bank, Aadhaar lock, cybercrime.gov.in, proof, refund scams) plus a message for the bank. Fixed text for India; nothing is saved | `src/services/recovery_help.py` |
| 26 | **Marked words, ready messages, My checks** — the checked text with the trigger words marked; a WhatsApp warning for friends (fixed wording, no personal data); questions to ask the recruiter (not for *Fake*); a searchable history of saved checks | `src/services/ready_messages.py`, `src/features/risk_indicators.py` (`rule_spans`), `pages/17_My_Checks.py` |

### Research features (all implemented, tested and runnable from the UI and scripts)

1. **Cross-dataset generalisation** — *Protocol A*: frozen production model applied to an uploaded external dataset
   (schema mapping, label validation, compatibility checks, removal of rows duplicating training data, threshold from
   source validation, in- vs out-of-distribution comparison, CSV + JSON export). *Protocol B*: within-dataset domain
   shift (e.g. train on US postings, test on non-US) — clearly labelled as **not** an independent dataset.
2. **Adversarial robustness** — six seeded perturbations tagged *harmless* (case, whitespace/punctuation),
   *obfuscation* (spelling variants, synonyms, sentence reorder) or *semantic* (keyword removal). Reports original vs
   modified fraud recall, prediction-change rate, evasion rate and evading examples. Labels are never changed.
3. **Evidence timeline** — append-only events with UTC timestamps (`YYYY-MM-DDTHH:MM:SSZ`), actor, content hash,
   model version and an evidence class: automated finding / user allegation / human review / verified evidence / system.
4. **Active learning with human review** — priority = 0.5·threshold-distance uncertainty + 0.3·binary entropy +
   0.2·ML/DL disagreement; pending/reviewed/disputed queue; adjudication; only consensus labels are exported;
   retraining needs an approver name + explicit approval, removes items duplicating val/test rows, saves a *candidate*
   and reports before/after on unchanged val/test splits; promotion is a separate explicit step.
5. **Privacy-safe case matching** — HMAC-SHA256 keyed hashes of normalised e-mails, phones, domains and company names
   (pseudonymisation, **not** anonymisation — predictable identifiers can be confirmed by anyone holding the key),
   local TF-IDF similarity, masked identifiers, match reasons + confidence, retention purge, optional admin access code.
6. **Limited labeled data** — stratified subsets, balanced k-shot per class, optional self-training with *hidden*
   labels (never assumed genuine), repeated seeds, mean ± std, comparison with the fully supervised baseline, plot.
7. **Cost-sensitive false-negative prevention** — validation threshold sweep, PR trade-off, recall at precision
   levels, FN/FP counts, expected cost `C_fn·FN + C_fp·FP`, four objectives, recommended threshold evaluated once on
   test, and an option to apply it as the operating threshold.

## 6. Algorithms

* **TF-IDF + Logistic Regression** (baseline): word 1–2-grams, sublinear TF, `class_weight="balanced"`.
* **TF-IDF + Linear SVM**: sigmoid-calibrated inside the training fold (`CalibratedClassifierCV`) to emit scores.
* **Random Forest / XGBoost**: compact TF-IDF (5k terms) + 43 engineered features (binary flags with explicit
  *unknown* indicators, missing-field flags, field lengths, capitalisation, identifier tokens, money mentions, rule
  hit counts) + one-hot categoricals. Used only when structured fields are known.
* **DistilBERT** (`distilbert-base-uncased`): PyTorch loop, AdamW, linear warm-up, class-weighted cross-entropy,
  mixed precision on CUDA, gradient clipping, per-epoch validation, best-checkpoint saving (safetensors), early stopping.
* **BiLSTM** (experimental): vocabulary from the training split only, mean+max pooling.
* **Calibration**: Platt scaling on validation (default; rank-preserving). Isotonic is optional — on EMSCAD it
  overfitted the 123 validation frauds and lowered test AP (0.841 → 0.799), which is why Platt is the default.
* **CNN for screenshots**: pipeline in `src/models/train_cnn.py` requires a labeled image dataset that does **not**
  exist here, so it is **not operational**; screenshots are analysed via OCR + text models.

## 7. Dataset

Primary: **EMSCAD — "Real or Fake: Fake Job Posting Prediction"** (`fake_job_postings.csv`, 17,880 rows, CC0),
target column `fraudulent`. The copy used here has SHA-256
`59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60`.

Download one of:
* Kaggle: <https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction>
* Hugging Face mirror (CC0): <https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction>

and place it at `data/raw/fake_job_postings.csv`. Uploaded datasets are stored unchanged under `data/raw/uploads/`;
cleaned copies and split assignments go to `data/processed/<dataset_id>/`. Invalid or missing labels are dropped and
reported — **never converted to "genuine"**. The project never scrapes job sites.

**Indian scam messages** (for chats, SMS, e-mails and Hindi/Hinglish text), in `data/raw/indian_scam/`:
* [IndiaScam-9](https://huggingface.co/datasets/ArnabSaha1996/indiascam-9) (CC-BY-4.0): 1,829 synthetic training
  messages in English, Devanagari Hindi and romanised Hinglish, plus **IndiaScam-Bench-2026**, 467 real public Indian
  SMS (relabelled) and hand-written messages: a different source, so it is a fair test.
* [tri-fraud-alerts-india](https://huggingface.co/datasets/karanverma19/tri-fraud-alerts-india) (MIT): 150 English,
  Hindi and Punjabi scam/safe messages, added to training.

`python -m src.models.train_message` downloads both datasets if they are missing, then trains TF-IDF + Logistic Regression, TF-IDF + linear SVM, fine-tuned
[MuRIL](https://huggingface.co/google/muril-base-cased) (Google's BERT for Indian languages) and their average. Half of
the bench chooses the model and threshold, and the other half is the final test. Results are in
`artifacts/message/meta.json`.

Checked and not used: the DIFrauD job-scam set and other Kaggle/Hugging Face "fake job" sets are copies of EMSCAD; the
Kaggle "10k fake job postings" set has no genuine jobs (and is generated), so it would teach the model the writing
style of one source instead of what a scam looks like.

## 8. Installation (Windows PowerShell)

```powershell
git clone https://github.com/Achu226/ai-fake-job.git
cd ai-fake-job
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# GPU build of PyTorch (adjust the CUDA version to your driver; see https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
copy .env.example .env      # then set PRIVACY_HASH_KEY (and optionally ADMIN_ACCESS_CODE)
```

**Tesseract OCR** (for screenshots): install from <https://github.com/UB-Mannheim/tesseract/wiki> (add the Tamil /
Hindi language packs if needed) and either add it to `PATH` or set `TESSERACT_CMD` in `.env`. Without it, the scanner
still extracts PDF/DOCX/TXT and lets you type screenshot text manually.

## 9. Usage

**Quick start:** double-click `start.bat` (or run `.\start.bat`). It creates `.venv` and installs the requirements
on first run, initialises the database, offers to train the baseline models if none exist, and opens the app at
<http://localhost:8501>. Keep the window open; press Ctrl+C in it to stop the app.

Individual steps:

```powershell
python scripts\initialize_database.py                      # create tables
python scripts\train_baseline.py                           # clean + group-aware split + 4 ML models + profiles (~6–9 min)
python scripts\train_transformer.py --epochs 3             # DistilBERT on GPU (~8 min on RTX 4050; downloads model once)
python scripts\train_lstm.py --epochs 6                    # optional experimental BiLSTM
python scripts\evaluate_models.py                          # rebuild calibrated profiles + PNG plots
python scripts\evaluate_models.py --experiments            # + cost, adversarial, domain-shift, limited-data experiments
streamlit run app.py                                       # launch the app at http://localhost:8501
python scripts\train_social.py                             # recruiter-profile models (~30 s, CPU)
python scripts\make_poster_dataset.py                      # 2,598 synthetic job posters from EMSCAD (~1.5 min)
python scripts\train_poster_cnn.py                         # poster CNN (~3 min on GPU)
python scripts\evaluate_posters.py                         # CNN vs OCR + text models on the test posters
python -m pytest                                           # run the automated tests
```

**Recruiter-profile dataset.** Download the Instagram fake-profile dataset (5,000 labeled profiles, MIT licence) from
<https://huggingface.co/datasets/djsuriya19/instagram_bot_detection> to `data/raw/social/instagram_fake_profiles.csv`.
Optionally add the InstaFake research dataset (<https://github.com/fcakyon/instafake-dataset>, `data/fake-v1.0/*.json`,
saved as `data/raw/social/instafake_fakeAccountData.json` / `instafake_realAccountData.json`); training then also reports
an independent external score. Measured: XGBoost test AP 0.999 (same-dataset split, optimistic) and InstaFake AUC
0.98 / PyTorch MLP AUC 0.99 (independent data).

**REST API.** Double-click `start_api.bat` (or `.venv\Scripts\python -m uvicorn api:app --port 8000`) and open
<http://127.0.0.1:8000/docs> to try every endpoint; Postman can import <http://127.0.0.1:8000/openapi.json>.
Endpoints: `GET /health`, `POST /v1/job`, `POST /v1/message`, `POST /v1/link` (job-page text + link, used by the extension), `POST /v1/poster` (image upload, `use_llm=true` adds
the vision LLM), `POST /v1/profile`, `GET /v1/report/{submission_id}.pdf`. Add `?save=false` to score without storing.
The API listens on this computer only; set `API_KEY` in `.env` to require an `X-API-Key` header.

**Browser extension.** Start the API (above), open `chrome://extensions` (or `edge://extensions`), turn on
*Developer mode*, choose *Load unpacked* and select the `extension` folder. Open any job on LinkedIn or Naukri and press
**Check this job** (bottom right). If you set `API_KEY`, enter it in the extension's settings (toolbar icon). The
extension reads only the page you are looking at and sends it only to `127.0.0.1` / `localhost`.

**Domain age (RDAP/WHOIS).** When a company website is given, its registration date and registrar are looked up via
public RDAP (rdap.org), the successor of WHOIS. A domain younger than 180 days is a warning sign. Only the domain name
is sent; switch it off under Settings → System.

**Drift monitor.** Models → Drift monitor compares recent checks with the training data (text length) and with the
production models' own test-set scores, using the population stability index (PSI: < 0.10 stable, > 0.25 retrain). It
links to retraining with reviewer-confirmed cases and can start a full ML retrain in the background.

**Complaint report.** Every result has "Download complaint report (PDF)" (verdict, warning signs with the matching
words, website checks, masked content, where to report: cybercrime.gov.in / helpline 1930) and a ready-to-paste
complaint text. Phone numbers, e-mails and IDs stay masked; victims add them from their own screenshots.

**Local LLM (optional).** Install Ollama (<https://ollama.com>) and run `ollama pull qwen3.5:4b` (a vision model, so it
can also read posters). Choose another model under Settings → Local LLM. Without a GPU an answer takes 20–90 s.

**OCR.** Install Tesseract: `winget install UB-Mannheim.TesseractOCR`.

**Job-poster images.** No public labeled dataset of fake vs real job-poster images exists (searched Kaggle, Hugging
Face, Roboflow and papers; all fake-job datasets are text), and collecting real scam posters would copy real people's
phone numbers. `make_poster_dataset.py` therefore renders the text of real EMSCAD postings (all 866 fraudulent plus
1,732 sampled genuine) as posters in `data/images/{fraudulent,genuine}/`. Each poster keeps its posting's
train/val/test split, and colours, fonts and layouts are drawn independently of the label, so the only class signal is
the text. Result on the 372 test posters: the pixel-only CNN is at chance (ROC-AUC 0.50, AP 0.36 vs a base rate of
0.33): it cannot read the words. Tesseract OCR + the production text models on the same posters reach AP 0.872,
ROC-AUC 0.923, precision 0.95 and recall 0.45 at the profile threshold (mean OCR confidence 89.5%; recall is lower
than on full adverts because a poster shows only part of the posting). This is why the Poster Check page judges posters by OCR +
text models and keeps the CNN out of the verdict.

Useful options: `train_baseline.py --reuse-split --models logreg linear_svm --no-group-split`,
`train_transformer.py --batch-size 8 --max-length 192 --max-train-samples 2000 --cpu`.

## 10. Evaluation methodology

* **Split**: 70/15/15 train/validation/test, stratified and **group-aware** — exact duplicates and near-duplicates
  (TF-IDF cosine ≥ 0.9, label-free) share a group so re-posted scams never span splits (12,264 groups from 17,880 rows).
* **Leakage control**: all vectorisers/encoders are fitted inside pipelines on the training split only; model selection,
  hybrid weights, calibration and thresholds use **validation** only; the **test** split is scored once for reporting.
* **Metrics**: precision, recall, F1, average precision (primary, robust to imbalance), ROC-AUC, false-positive rate,
  confusion matrix, Brier score and ECE for calibration. Accuracy is deliberately not a headline metric.

### Results on EMSCAD (test split: 2,554 postings, 124 fraudulent)

Classical models (threshold = max-F1 on validation):

| Model | Features | Val AP | Test AP | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | TF-IDF | 0.830 | **0.855** | 0.780 | 0.831 | 0.805 | 0.976 |
| Linear SVM | TF-IDF | 0.845 | 0.841 | 0.818 | 0.798 | 0.808 | 0.974 |
| Random Forest | TF-IDF + structured | 0.800 | 0.815 | 0.633 | 0.806 | 0.709 | 0.982 |
| XGBoost | TF-IDF + structured | **0.887** | 0.809 | 0.755 | 0.645 | 0.696 | 0.970 |

XGBoost was best on validation but generalised worse on test — the selection is reported honestly rather than
re-chosen with test data. Linear SVM became the production text model (best validation AP among text models).

Calibrated scoring profiles (Platt on validation):

| Profile | Components (weights) | Threshold | Precision | Recall | F1 | AP | ROC-AUC | FPR | Brier before→after |
|---|---|---|---|---|---|---|---|---|---|
| ml_text | Linear SVM | 0.280 | 0.818 | 0.798 | 0.808 | 0.841 | 0.974 | 0.009 | 0.0155 → 0.0152 |
| ml_full | XGBoost | 0.425 | 0.755 | 0.645 | 0.696 | 0.809 | 0.970 | 0.011 | 0.0205 → 0.0193 |
| dl | DistilBERT (3 epochs, 256 tokens) | 0.750 | 0.844 | 0.435 | 0.574 | 0.708 | 0.941 | 0.004 | 0.0234 → 0.0219 |
| **hybrid_text** | SVM 0.65 + DistilBERT 0.35 | 0.539 | **0.921** | 0.750 | **0.827** | **0.849** | 0.975 | **0.003** | 0.0150 → 0.0145 |
| hybrid_full | XGBoost 0.85 + DistilBERT 0.15 | 0.387 | 0.780 | 0.774 | 0.777 | 0.819 | 0.971 | 0.011 | 0.0188 → 0.0179 |
| lstm (experimental) | BiLSTM, 6 epochs, 300 tokens | 0.526 | 0.859 | 0.637 | 0.731 | 0.789 | 0.965 | 0.005 | 0.0181 → 0.0185 |

DistilBERT alone is weaker than TF-IDF on this dataset (it sees only the first 256 tokens), but it adds complementary
signal: the hybrid has the best AP and F1 and the lowest false-positive rate.

### Research experiment results (generated by `scripts/evaluate_models.py --experiments`)

**Cost-sensitive thresholds** (hybrid_text, cost of a missed scam = 10 × cost of a false alarm; thresholds chosen on
validation, numbers from test):

| Objective | Threshold | Recall | Precision | Missed scams (FN) | False alarms (FP) |
|---|---|---|---|---|---|
| Max F1 | 0.530 | 0.750 | 0.921 | 31 | 8 |
| Min expected cost | 0.080 | 0.895 | 0.581 | 13 | 80 |
| Recall ≥ 0.90 (validation) | 0.105 | 0.871 | 0.621 | 16 | 66 |

Catching 18 more scams costs 72 more genuine jobs flagged (≈ 3.3 % of genuine postings instead of 0.3 %).

**Adversarial robustness** (hybrid_text; all 124 test frauds + 500 sampled genuine, seed 42; 93 frauds detected on
the original text):

| Perturbation | Type | Fraud recall | Evasion rate | Prediction-change rate |
|---|---|---|---|---|
| Case change | harmless | 0.750 → 0.742 | 1.1 % | 0.2 % |
| Whitespace / punctuation | harmless | 0.750 → 0.750 | 0.0 % | 0.2 % |
| Spelling variation | obfuscation | 0.750 → 0.742 | 3.2 % | 0.8 % |
| Synonym replacement | obfuscation | 0.750 → 0.742 | 1.1 % | 0.2 % |
| Sentence reorder | obfuscation | 0.750 → 0.669 | **11.8 %** | 1.9 % |
| Keyword removal | semantic | 0.750 → 0.726 | 3.2 % | 0.5 % |

Sentence reordering is the most effective evasion — plausibly because the transformer truncates at 256 tokens and
reordering changes which content it sees.

**Within-dataset domain shift** (train on US postings, test on held-out US vs non-US postings; *not* an
independent dataset): AP 0.859 in-domain vs **0.710** out-of-domain; recall 0.837 vs 0.650.

**Limited labeled data** (TF-IDF + LR, test AP, mean ± std over seeds 0/1/2; full report in
`reports/experiments/limited_data_*.json`, plot in `reports/evaluations/limited_data.png`):

| Protocol | Labeled examples | Test AP | Test recall |
|---|---|---|---|
| Stratified subset | 50 (≈2–3 frauds) | 0.218 ± 0.089 | 0.196 |
| Stratified subset | 500 | 0.418 ± 0.058 | 0.411 |
| Stratified subset | 2,500 | 0.607 ± 0.019 | 0.516 |
| Few-shot, balanced k = 25 per class | 50 | 0.379 ± 0.036 | 0.336 |
| Self-training (labels hidden for the rest) | 100 | 0.294 ± 0.092 | 0.269 |
| Self-training | 500 | 0.401 ± 0.056 | 0.301 |
| Fully supervised | 12,772 | 0.844 | 0.790 |

Balanced few-shot sampling beats a random subset of the same size (0.379 vs 0.218 at 50 labels), but neither
few-shot nor self-training comes close to the supervised baseline, and self-training gave no reliable gain (high
variance, slightly worse than plain supervision at 500 labels). Emerging scam patterns therefore still need a few
hundred reviewed examples — which motivates the active-learning review loop.

## 11. Risk scoring and decisions

* `m` = model score anchored so that the validation-tuned threshold maps to 0.5; `r` = `1 − Π(1 − wᵢ)` over triggered
  indicators (high 0.35, medium 0.18, low 0.07; weak indicators capped at 0.15 in total).
* `risk = 100 · (0.75·m + 0.25·r)` → Low < 25 ≤ Medium < 50 ≤ High < 75 ≤ Critical (all configurable).
* **Fake** only if the model score ≥ threshold and no review condition applies — rules alone never produce "Fake".
* **Needs Review** if the score is within ±0.10 of the threshold, ML and DL disagree, there are < 15 words, the text is
  non-English/code-mixed, or high-severity indicators contradict a low model score.
* Weak signals (missing logo, unfamiliar TLD, formatting, no-experience wording) can never by themselves make a case
  Fake or Needs Review.
* The score is labelled "calibrated fraud probability" only when a validation-calibrated profile is used; otherwise
  "uncalibrated risk score".

## 12. Security and privacy

* Uploads: extension allow-list, magic-byte checks, size limits, image-pixel limits, DOCX zip-bomb / macro / path checks,
  filename sanitising and traversal-safe paths. Uploaded content is parsed, never executed.
* Untrusted content (ads, documents, messages) is treated as data; instructions inside it are never followed (tested).
* Stored text is redacted (e-mails reduced to their domain, phones/ID numbers replaced); raw text storage is off by
  default; identifiers for matching are keyed hashes only; UI and evidence snippets mask identifiers; logs pass through
  a redaction filter; configurable retention with purge; audit log of security-relevant actions.
* Secrets only from environment / Streamlit secrets; `.env` is git-ignored; no API keys are needed for core functions.
* Model artefacts are loaded only from the project's own `artifacts/` (pickle files are never accepted from users).
* SQLite is for single-user local use; for multi-user deployment use PostgreSQL/MySQL and real authentication.

## 13. Testing

`python -m pytest` runs 180 tests in an isolated temporary project (own database, registry and artefacts) covering
dataset validation, missing values, leakage-safe splitting, training, prediction outputs, model-loading failures,
decision rules, invalid uploads, OCR failure handling, database CRUD, review consensus/disputes, timeline consistency,
cross-dataset evaluation (verifies nothing is fitted on external data), adversarial perturbations, limited-data
reproducibility, threshold selection, privacy masking and case matching, plus headless execution of every Streamlit
page with `streamlit.testing`.

## 14. Known limitations

* EMSCAD is US-centric job-board data from 2012–2014; performance on today's WhatsApp/Telegram scams, Indian job
  portals or chat conversations is **not validated** (domain shift alone cut AP from 0.86 to 0.71).
* Hindi and Hinglish messages are scored by the Indian scam-message model (TF-IDF + Logistic Regression). On the
  held-out half of IndiaScam-Bench it catches 87% of scams (96% of job/task scams), but it also flags 27% of genuine
  messages, mostly bank OTP/KYC alerts that use scam words. Its training data is synthetic (LLM-written); the test set
  is real but small (234 messages). Tamil, Telugu and other scripts are still unvalidated and routed to review.
* Community reports are unverified user claims. One false report marks that phone, e-mail, UPI ID or site for
  everyone; reviewers can see each report on the Evidence timeline.
* The browser extension finds the job text by page layout; when LinkedIn or Naukri change their pages it falls back to
  the whole page (menus are then removed by the same cleaner as the Job link page).
* No independent second fake-job dataset with compatible labels was available offline; Protocol A is fully implemented
  and tested with synthetic data, and Protocol B (domain shift) provides real cross-domain evidence.
* No labeled real-world poster/screenshot image dataset: the CNN is trained on synthetic posters only, scores at chance
  there and is not used for verdicts; logo matching needs verified reference logos and its thresholds are heuristic.
* Domain age / WHOIS / reputation are **not** checked (no authorized data source configured) and are reported as such.
* The rule weights and risk-score blend are expert heuristics, not learned parameters.
* Tesseract is an external dependency; OCR quality varies with screenshot quality.
* Posters are judged by their text (OCR/LLM), QR links and poster rules. The synthetic poster test measures the OCR
  pipeline on clean rendered images; real phone photos (blur, angle, stylised fonts) will read worse.
* The profile model learned *fake accounts* in general from Instagram metadata; recruitment-specific evidence comes from
  the bio/handle/link rules. Profiles are typed in by the user — the app never logs in to or scrapes social networks.
* The local LLM can be wrong or overconfident; it is shown as a second opinion only.

## 15. Future enhancements

* Collect and label Indian / code-mixed recruitment messages and evaluate multilingual encoders (e.g. MuRIL, XLM-R —
  supported via `--model-name`).
* Longer-context transformers or chunked inference to remove the 256-token truncation weakness found above.
* Authorized domain-reputation and company-registry integrations; authentication and roles for multi-user deployment.
* SHAP explanations for tree models (would be added only with the real `shap` library — no fabricated explanations).
