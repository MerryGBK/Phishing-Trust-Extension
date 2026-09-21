# Phishing Trust Extension — Dataset Preparation & Feature Engineering

Corresponds to Architecture Overview v2, Sections 3.1–3.2, and the
approved proposal's Machine Learning Methodology (Section 2.3) and
Objective O3 (≥10,000 labelled instances, F1 > 0.90 by Week 11).

## Why this order

You cannot train or benchmark any classifier (O3), integrate threat
intelligence meaningfully, or test the backend without a labelled dataset
first — every later phase in the Gantt chart depends on this one. That is
why this is the correct starting point, not the ML training itself.

## Prerequisites

- Python 3.10+ installed on your own laptop (this step needs real internet
  access, so it must run locally — not in any hosted/paid notebook service,
  which also means the commit history and file timestamps on your machine
  are your evidence of authorship).
- `pip install -r requirements.txt`

## Step-by-step

### 1. Download the raw data

```bash
python src/download_data.py
```

This fetches two files into `data/raw/`:

| File | Source | What it is | Why this source |
|---|---|---|---|
| `phishtank_online_valid.csv` | `http://data.phishtank.com/data/online-valid.csv` | Community-verified phishing URLs, updated continuously | Free, no login for the basic feed; used as the phishing source in several papers already in your Literature Tracking sheet (Vrbancic et al., 2020; Zaimi et al., 2024) |
| `tranco_top-1m.csv` | `https://tranco-list.eu/` | Ranked list of popular, legitimate domains | Replaces the discontinued Alexa Top 1M; Tranco (Le Pochat et al., 2019, NDSS) issues a **citable, versioned List ID** for reproducibility — record it for your Methodology chapter |

If the automatic download fails (rate limits, link rotation), the script
prints manual download instructions — follow those instead. **Do this
part yourself, on your own machine** — this is the step that gives you
direct, verifiable evidence that you built the dataset (file creation
dates, your own IP in any registration you do on PhishTank/Tranco, etc.).

### 2. Sanity-check feature extraction on a few URLs

```bash
python src/feature_extraction.py
```

Runs the feature functions on 3 hand-picked test URLs (one legitimate, one
IP-based, one classic phishing pattern) and prints every extracted feature.
Use this to confirm the functions work on your machine before running them
over thousands of rows.

### 3. Build the full labelled dataset

```bash
# Fast dry run first (no WHOIS/SSL - seconds, not minutes)
python src/build_dataset.py --n 5000 --offline

# Full run with WHOIS + SSL lookups (slower - budget 30-90 minutes for n=5000 per class)
python src/build_dataset.py --n 5000
```

`--n 5000` means 5,000 phishing + 5,000 legitimate = **10,000 rows total**,
meeting the O3 target exactly. Increase `--n` later if your models need
more data once you're benchmarking.

Output: `data/processed/dataset.csv` — one row per URL, with columns:

```
url, label, url_length, num_subdomains, is_ip_hostname, uses_shortener,
num_special_chars, has_https, domain, suffix, domain_age_days,
ssl_issuer, ssl_not_before, ssl_not_after, has_valid_ssl
```

`label` is 1 = phishing, 0 = legitimate — this is what your Random
Forest / XGBoost / neural network will predict in the next phase (ML
Model Training, Gantt weeks 7–11).

## Known limitations (put this in Section 2.5 of your report, not hide it)

- WHOIS lookups fail or return no creation date for a meaningful minority
  of domains (privacy-protected registrations, rate limiting). The script
  reports the exact percentage at the end of each run — quote that number.
- SSL handshakes can fail for legitimate reasons (site down, non-standard
  port, geographic blocking) — recorded as `has_valid_ssl = 0`, not
  dropped, so the class distribution stays intact.
- Running WHOIS/SSL over 10,000 URLs sequentially is slow. If needed later,
  this is a natural place to add `concurrent.futures.ThreadPoolExecutor` —
  worth mentioning in your report as a considered optimisation even if you
  don't implement it, it shows engineering awareness.

## What's next

Once `data/processed/dataset.csv` exists and you've eyeballed it (check
class balance, check no column is entirely empty), the next phase per the
Gantt chart is **Feature Engineering refinement + ML Model Training**
(Random Forest, XGBoost, feedforward neural network) — that's a separate
step, ask when you're ready for it.

## Running the automated tests

```bash
pip install -r requirements.txt   # pytest is included
pytest tests/ -v
```

These are unit tests, not end-to-end tests — they cover the pure-logic
parts of the pipeline (feature extraction, category bucketing, risk
scoring, the NLG explanation layer) that don't need a trained model or
live network access, so they run in about a second. Several of them are
direct regression guards for real bugs found during manual testing —
read the docstring at the top of each `tests/test_*.py` file for exactly
which bug each test class is protecting against.

## Running the backend in Docker

The backend is also available as a Docker image — see the Architecture
Overview's Section 2.1 ("backend hosted within a Docker containerised
environment"). This requires Docker Desktop installed locally, and a
`.env` file with your API keys already set up (see the Threat
Intelligence section above) — **and requires the models to already be
trained** (`models/xgboost.joblib` and `models/preprocessor.joblib` must
exist, since the image only serves a model, it doesn't train one).

```bash
docker compose up --build
```

Then the API is reachable at `http://127.0.0.1:8000/docs`, exactly as
when running `uvicorn` directly — Docker just packages the same backend
with its own isolated Python environment, which matters for the
dissertation's Architecture Overview commitment and for reproducibility
(anyone with Docker installed can run the exact same backend without
first working through the Python version / package installation issues
this README's Thonny instructions above had to walk through by hand).

Note: the Docker image deliberately installs `requirements-api.txt`, a
SMALLER set of dependencies than `requirements.txt` — see that file's
own comments for why (short version: the container serves the deployed
XGBoost model, it never retrains a neural network, so TensorFlow isn't
needed inside it, keeping the image significantly smaller).

