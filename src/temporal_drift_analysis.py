"""
temporal_drift_analysis.py
----------------------------
Implements the temporal drift analysis promised in the proposal's
Section 2.5 (Validity, Reliability, and Generalisability):

    "External validity is limited by the temporal nature of phishing
    datasets; a model trained on historical URLs may underperform
    against novel evasion techniques... a temporal drift analysis will
    be conducted by evaluating model performance on URLs registered
    within the six months prior to submission."

WHAT THIS ACTUALLY TESTS
---------------------------
The held-out test set already contains domain_age_days (WHOIS-derived)
for every URL - no new data collection is needed. This script splits the
test set into two groups by that existing feature:
    - RECENT:      domain registered < 180 days ago (i.e. within
                    approximately six months of data collection)
    - ESTABLISHED: domain registered >= 180 days ago

and evaluates the deployed model (XGBoost) SEPARATELY on each group.

If the model performs meaningfully worse on RECENT domains, that is
direct evidence of temporal drift sensitivity: the model may be relying
on cues (e.g. domain age itself, or correlated signals) that make it
less reliable for the newest, most evasive phishing infrastructure -
precisely the limitation the proposal commits to investigating, and
precisely the kind of adversarial-evasion concern raised by Oest et al.
and Zeng et al. in the Literature Review.

WHY THIS IS A FAIR TEST, NOT CIRCULAR
------------------------------------------
domain_age_days IS one of the model's own input features, so it is fair
to ask: is the model's overall high accuracy propped up by strong
performance on easy, long-established domains, while quietly doing worse
on the newer domains that matter most in practice? Splitting the test
set this way answers exactly that question. It is not circular because
the SPLIT uses domain age only to select which rows to score, not as a
manually-injected shortcut - the model still receives its full normal
feature vector, domain_age_days included, for every prediction.

USAGE
-----
    python src/temporal_drift_analysis.py

Reads:  data/processed/test.csv
        models/xgboost.joblib
Writes: models/temporal_drift_analysis.json
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

RECENT_THRESHOLD_DAYS = 180  # ~6 months, matching the proposal's own wording


def evaluate(model, X, y) -> dict:
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]
    return {
        "n": len(y),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
        "auc_roc": roc_auc_score(y, probs) if len(set(y)) > 1 else None,
    }


def main():
    model_path = MODELS_DIR / "xgboost.joblib"
    test_path = PROCESSED_DIR / "test.csv"
    if not model_path.exists() or not test_path.exists():
        raise SystemExit("Missing models/xgboost.joblib or data/processed/test.csv - "
                          "run preprocess.py and train_xgboost.py first.")

    print("Loading model and test set ...")
    model = joblib.load(model_path)
    test_df = pd.read_csv(test_path)

    y = test_df["label"]
    X = test_df.drop(columns=["label"])

    is_recent = X["domain_age_days"] <= RECENT_THRESHOLD_DAYS
    # domain_age_missing=1 rows were imputed with the training median in
    # preprocess.py, so they are NOT genuinely "recent" - excluding them
    # from the recent group avoids mislabelling unverifiable domains as
    # young ones. They still count in the "established" (i.e.
    # "not-confirmed-recent") group for overall coverage, and are also
    # reported on their own for transparency.
    is_missing = X["domain_age_missing"] == 1
    recent_mask = is_recent & ~is_missing
    established_mask = ~recent_mask

    print(f"\nSplit by domain age (threshold: {RECENT_THRESHOLD_DAYS} days):")
    print(f"  Recent domains (<= {RECENT_THRESHOLD_DAYS} days, verified):  {recent_mask.sum()} rows")
    print(f"  Established / unverified domains:              {established_mask.sum()} rows")
    print(f"  (of which WHOIS-unverified: {is_missing.sum()} rows)")

    recent_metrics = evaluate(model, X[recent_mask], y[recent_mask]) if recent_mask.sum() > 0 else None
    established_metrics = evaluate(model, X[established_mask], y[established_mask]) if established_mask.sum() > 0 else None
    overall_metrics = evaluate(model, X, y)

    print(f"\n{'group':<24} {'n':>6} {'precision':>10} {'recall':>10} {'f1':>10} {'auc_roc':>10}")
    for label, m in [("Overall (full test set)", overall_metrics),
                      ("Recent (<=180 days)", recent_metrics),
                      ("Established/unverified", established_metrics)]:
        if m is None:
            print(f"{label:<24} {'n/a':>6}")
            continue
        auc_str = f"{m['auc_roc']:.4f}" if m["auc_roc"] is not None else "n/a"
        print(f"{label:<24} {m['n']:>6} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f} {auc_str:>10}")

    if recent_metrics and established_metrics:
        f1_gap = established_metrics["f1"] - recent_metrics["f1"]
        print(f"\nF1 gap (established - recent): {f1_gap:+.4f}")
        if f1_gap > 0.05:
            print("  -> Meaningful drop on recent domains: consistent with the temporal "
                  "drift concern in Section 2.5 - discuss in Limitations.")
        elif f1_gap < -0.05:
            print("  -> Model performs BETTER on recent domains than established ones - "
                  "worth investigating why in the Discussion chapter (e.g. recent "
                  "phishing domains may share more obvious lexical tells).")
        else:
            print("  -> No meaningful gap detected: no strong evidence of temporal drift "
                  "sensitivity in this test set. Still worth reporting as a considered, "
                  "tested limitation rather than an assumed one.")

    results = {
        "recent_threshold_days": RECENT_THRESHOLD_DAYS,
        "overall": overall_metrics,
        "recent": recent_metrics,
        "established_or_unverified": established_metrics,
        "whois_unverified_count": int(is_missing.sum()),
    }
    with open(MODELS_DIR / "temporal_drift_analysis.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {MODELS_DIR / 'temporal_drift_analysis.json'}")


if __name__ == "__main__":
    main()
