<div align="center">

# FraudShield

**Got a job offer that feels too good? Check it before you pay, share or reply.**

A free fake-job and recruitment-scam checker for job seekers in India.<br>
Works on job adverts, LinkedIn and Naukri links, posters, WhatsApp chats and recruiter profiles, in English, Hindi and Hinglish.

[![tests](https://github.com/Achu226/ai-fake-job/actions/workflows/tests.yml/badge.svg)](https://github.com/Achu226/ai-fake-job/actions/workflows/tests.yml)
![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DistilBERT-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)

[Quick start](#quick-start-windows) · [What it checks](#what-it-checks) · [Results](#how-well-it-works) · [Limits](#know-the-limits) · [Full report](docs/REPORT.md)

</div>

<p align="center"><img src="docs/images/result.png" alt="A fake Amazon job message shown as a five-stop scam route: You are at stop 3 of 5, get off here. Beside it is a scam receipt with a risk of 90 out of 100" width="900"></p>

## What makes it different

Most checkers say "fake" or "real" and stop there. FraudShield shows how the scam works and what to do next.

- **Scam route map.** Shows how far into the scam you are, and what often comes next.
- **Scam receipt.** The "real price" of the job as a picture you can share. It holds no names, contacts or message text.
- **Marked words.** Your own message with the exact risky words marked:

  <img src="docs/images/marked-words.png" alt="A scam message with registration fee, Aadhaar and bank details marked as strong warnings, and no interview and WhatsApp marked as be careful" width="760">

- **"I already paid" help.** Tick what happened and get the steps in order: call 1930, call your bank, lock your Aadhaar, file a complaint.
- **Questions for the recruiter.** When the result is not clear, a polite message that a real recruiter can answer easily.
- **An honest "Needs Review".** When the evidence is thin or the models disagree, it says so.

<details>
<summary>More screenshots</summary>

<p align="center"><img src="docs/images/home.png" alt="FraudShield home page with a paste box and separate buttons to check a job advert or a message" width="900"></p>
<p align="center"><img src="docs/images/already-paid.png" alt="Already paid or shared your details: I paid money is ticked, followed by five ordered steps starting with Call 1930 now" width="900"></p>

</details>

## What it checks

| You have | FraudShield does |
|---|---|
| **Job link** | Tells a real LinkedIn, Naukri or Indeed link from a look-alike such as `linkedln.com`, then scores the job text |
| **Job advert** | Scores it with classical ML and a fine-tuned DistilBERT, plus 20+ readable scam rules |
| **WhatsApp, Telegram or SMS message** | Scores it with a model trained on Indian scam messages. Can import an exported chat |
| **Poster or document** | Reads the text (OCR), decodes QR codes and spots template contacts like `+123-456-7890` |
| **Recruiter profile** | Rates how likely an Instagram, Facebook or Telegram account is fake |
| **"HR from TCS" on Gmail** | Flags 24 big companies when the e-mail or website is not theirs |
| **Many adverts** | Checks up to 2,000 rows from a CSV file |

There is also a [browser extension](extension/) that adds a *Check this job* button to LinkedIn, Naukri, Indeed and other job
sites, a [REST API](api.py), a history of your checks, and a complaint report (PDF) for cybercrime.gov.in.

## Quick start (Windows)

You need Python 3.13 and git.

```powershell
git clone https://github.com/Achu226/ai-fake-job.git
cd ai-fake-job
mkdir data\raw
curl.exe -L -o data\raw\fake_job_postings.csv https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv
.\start.bat
```

`start.bat` installs the packages, offers to train the basic job-advert models (press **Y**, 6 to 9 minutes) and opens
<http://localhost:8501>. Trained models are not in this repo, because they are large. Without them you only get the
rule-based checks, always marked "Needs Review".

**Train the rest for the results below:**

```powershell
.venv\Scripts\python -m src.models.train_message          # Hindi, Hinglish and chat messages (downloads its data)
.venv\Scripts\python scripts\train_transformer.py         # DistilBERT, about 8 minutes on an RTX 4050
```

Both are much faster on an NVIDIA GPU. For that, install the CUDA build of PyTorch first:
`.venv\Scripts\python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu132`

The recruiter-profile model, poster reading (Tesseract), optional local LLM and all settings are in the
[full report](docs/REPORT.md#8-installation-windows-powershell).

## How well it works

Measured on test data the models never saw during training:

| Model | Test set | Precision | Fakes caught |
|---|---|---|---|
| Job adverts (ML + DistilBERT) | 2,554 job postings, 124 fake | 0.88 to 0.92 | 0.72 to 0.75 |
| Scam messages | 234 real Indian messages | 0.89 | 0.87 |

The ranges show two separate training runs. Precision is the share of "fake" flags that were right.

## How it works

1. **Scam rules** look for known tricks (fees, ID requests, no interview, look-alike sites) and quote the exact words.
2. **Models** score the text: classical ML plus DistilBERT for adverts, and a separate Indian model for messages.
3. **The decision** combines both into **Fake**, **Needs Review** or **Genuine**, with a risk score from 0 to 100.

Rules alone can never say "Fake". If strong warning signs and the models disagree, the result is "Needs Review".

## Privacy

- Checks run on your computer. No cloud AI and no account.
- Phone numbers, e-mails and ID numbers are removed before a check is saved.
- One lookup goes online: if you enter a company website, its registration date is looked up. Only the domain name is sent,
  and you can turn this off in Settings.

## Know the limits

- A result is a risk assessment, **not proof**. "Genuine" does not mean guaranteed safe.
- The job-advert models learned from US adverts from 2012 to 2014, so new Indian adverts can look different to them.
- The message model also flags about 27% of genuine messages. Most of these become "Needs Review", not "Fake".
- Tamil, Telugu and other Indian languages are not validated yet and always go to review.

## Project layout

| Folder | What is inside |
|---|---|
| `app.py`, `pages/` | Streamlit app |
| `src/` | Rules, models, decision engine, privacy, database |
| `api.py`, `extension/` | REST API and browser extension |
| `scripts/` | Training and evaluation |
| `tests/` | Automated tests: `.venv\Scripts\python -m pytest` |
| `docs/` | [Full report](docs/REPORT.md) with method, experiments and datasets |

**Lost money to a job scam in India?** Call **1930** now and report it at [cybercrime.gov.in](https://cybercrime.gov.in).

## License

[MIT](LICENSE) for the code. The datasets have their own licenses, listed in the [full report](docs/REPORT.md#7-dataset).
