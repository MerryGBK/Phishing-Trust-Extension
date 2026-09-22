"""
baseline_comparison.py
-------------------------
Quantifies the central design claim of this project - that combining ML
classification with threat intelligence outperforms either signal alone
- rather than just asserting it. Evaluates three systems on the SAME
subset of the held-out test set:

    1. BLACKLIST-ONLY   - Google Safe Browsing + VirusTotal + PhishTank,
                           with no ML model at all (predicts "phishing"
                           only when a source actually flags the URL;
                           "not flagged" or "no data" both predict
                           "legitimate", matching how a real blacklist
                           tool behaves - it has no opinion on unknown
                           URLs, only a record of known-bad ones).
    2. ML-ONLY          - the trained XGBoost model alone, exactly as
                           evaluated in train_xgboost.py, but restricted
                           to the same subset for a fair comparison.
    3. COMBINED         - this project's actual deployed system
                           (combine_scores() from risk_scoring.py).

WHY ONLY A SUBSET OF THE TEST SET
--------------------------------------
The full test set is 1,500 URLs. VirusTotal's free tier allows 4
requests/minute (500/day) - querying 1,500 URLs live would take over 6
hours and likely exceed the daily quota. This script uses a stratified
random SAMPLE (default 100 URLs, half phishing/half legitimate) instead
- small enough to run in about 25 minutes, large enough to show a clear
trend. This is a standard, documented trade-off when evaluating against
rate-limited third-party APIs, not a methodological shortcut hidden from
the reader - report the exact sample size and its limits in the
dissertation (a 100-URL sample estimates precision/recall with wider
confidence intervals than the full 1,500-row test set used elsewhere).

HOW THE TEST-SET URLS ARE RECOVERED
----------------------------------------
preprocess.py's engineer_features() drops the "url" column before the
train/val/test split (URLs are not a model feature). This script
reproduces the EXACT SAME split (same engineer_features call, same
train_test_split calls, same random_state=42) to get the same row
indices, then looks those indices up in the original dataset.csv (which
still has "url") to recover the URLs belonging to the test set. This
guarantees the sample is drawn from the genuine, untouched held-out set
- not a new, potentially-overlapping-with-training sample.

USAGE
-----
    python src/baseline_comparison.py [--n 100]

Reads:  data/processed/dataset.csv, models/xgboost.joblib,
        models/preprocessor.joblib
Writes: models/baseline_comparison.json
"""

import argparse
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

from preprocess import engineer_features, apply_preprocessor
from threat_intelligence import get_threat_intelligence_score
from risk_scoring import combine_scores

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# VirusTotal's free tier is the binding constraint (4 req/min). A small
# pause between URLs keeps this comfortably under that limit even though
# get_threat_intelligence_score() already parallelises the 3 sources
# for a single URL - the limit is across DIFFERENT URLs over time, not
# within one call.
SECONDS_BETWEEN_URLS = 16


def recover_test_urls():
    """Reproduces preprocess.py's exact split to recover which URLs
    belong to the held-out test set (see module docstring)."""
    df_raw = pd.read_csv(PROCESSED_DIR / "dataset.csv")
    df_engineered = engineer_features(df_raw.copy())
    y = df_engineered["label"]
    X = df_engineered.drop(columns=["label"])

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    _, X_test, _, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )
    test_urls = df_raw.loc[X_test.index, "url"]
    return X_test, y_test, test_urls


def stratified_sample(X_test, y_test, test_urls, n):
    """n/2 phishing + n/2 legitimate, so the small sample keeps the same
    balanced class distribution as the full test set."""
    phish_idx = y_test[y_test == 1].sample(n=n // 2, random_state=42).index
    legit_idx = y_test[y_test == 0].sample(n=n // 2, random_state=42).index
    idx = phish_idx.union(legit_idx)
    return X_test.loc[idx], y_test.loc[idx], test_urls.loc[idx]


def evaluate(y_true, y_pred, label):
    return {
        "system": label,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100,
                         help="Sample size (must be even). Default 100 (~25 min with VirusTotal's rate limit).")
    args = parser.parse_args()

    print("Recovering the held-out test set's URLs ...")
    X_test, y_test, test_urls = recover_test_urls()
    print(f"  Full test set: {len(X_test)} rows")

    X_sample, y_sample, url_sample = stratified_sample(X_test, y_test, test_urls, args.n)
    print(f"  Sampled {len(X_sample)} rows for this comparison "
          f"({(y_sample == 1).sum()} phishing / {(y_sample == 0).sum()} legitimate)")

    preproc = joblib.load(MODELS_DIR / "preprocessor.joblib")
    model = joblib.load(MODELS_DIR / "xgboost.joblib")
    X_sample_enc = apply_preprocessor(X_sample, preproc["fitted"]).reindex(
        columns=preproc["feature_columns"], fill_value=0
    )
    ml_probs = model.predict_proba(X_sample_enc)[:, 1]
    ml_preds = (ml_probs >= 0.5).astype(int)

    print(f"\nQuerying live threat-intelligence APIs for {len(url_sample)} URLs "
          f"(~{SECONDS_BETWEEN_URLS * len(url_sample) / 60:.0f} min, respecting VirusTotal's rate limit) ...")
    blacklist_preds, combined_preds = [], []
    for i, (url, ml_prob) in enumerate(zip(url_sample, ml_probs), 1):
        ti_result = get_threat_intelligence_score(url)
        ti_score = ti_result["score"]

        # Blacklist-only: no ML model consulted at all. No data / not
        # flagged both mean "not predicted as phishing" - a blacklist
        # tool has no opinion on a URL it has no record of.
        blacklist_preds.append(1 if (ti_score is not None and ti_score >= 0.5) else 0)

        combined = combine_scores(ml_prob, ti_score)
        combined_preds.append(1 if combined["risk_level"] == "high_risk" else 0)

        if i % 10 == 0 or i == len(url_sample):
            print(f"  {i}/{len(url_sample)} done")
        if i < len(url_sample):
            time.sleep(SECONDS_BETWEEN_URLS)

    results = [
        evaluate(y_sample, ml_preds, "ML-only (XGBoost)"),
        evaluate(y_sample, blacklist_preds, "Blacklist-only (threat intel)"),
        evaluate(y_sample, combined_preds, "Combined (this project's system)"),
    ]

    print(f"\n{'system':<36} {'precision':>10} {'recall':>10} {'f1':>10}")
    for r in results:
        print(f"{r['system']:<36} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1']:>10.4f}")

    with open(MODELS_DIR / "baseline_comparison.json", "w") as f:
        import json
        json.dump({"sample_size": len(url_sample), "results": results}, f, indent=2)
    print(f"\nSaved -> {MODELS_DIR / 'baseline_comparison.json'}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
