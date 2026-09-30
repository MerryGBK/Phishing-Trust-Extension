"""
evaluate_child_safe_mode.py
-----------------------------
Measures the effect of the child-safe scoring profile (risk_scoring.py's
CHILD_SAFE_RISK_THRESHOLDS / CHILD_SAFE_BLACKLIST_OVERRIDE_THRESHOLD)
against the EXISTING labelled test set (data/processed/test.csv, the same
held-out split used by train_xgboost.py / xgboost_metrics.json).

WHY THIS IS THE EVALUATION METHOD, NOT A USER STUDY
-------------------------------------------------------
The Ethics Form for this project does not cover recruiting child
participants, and recruiting and observing children to test how a
"child-safe mode" performs would raise consent, safeguarding and data-
protection questions well outside this project's approved scope. This
script instead re-runs the already-trained, already-evaluated XGBoost
model over the same held-out test split used everywhere else in the
project, and compares the standard scoring profile against the
child-safe one on the SAME predictions - i.e. it measures how the
threshold change alone shifts outcomes, not whether a child would
actually behave differently seeing either message. That is a real,
measurable evaluation of the mechanism; it is not a claim about efficacy
with an actual child user, and the Final Report is explicit about that
distinction.

WHAT "FLAGGED" MEANS IN EACH PROFILE
----------------------------------------
Standard profile: a site is "flagged" (i.e. the user is shown something
other than a clean "safe" result) if risk_level is "caution" OR
"high_risk".
Child-safe profile: a site is "flagged" if risk_level is "high_risk"
(there is no "caution" tier - see CHILD_SAFE_RISK_THRESHOLDS).

This makes "flagged" comparable across profiles: it always means "not
shown as a plain safe verdict", regardless of how many risk TIERS each
profile happens to have.

No threat-intelligence signal is available for the offline test rows
(there is no live threat_intel_score for a historical CSV row), so this
evaluation exercises the ML-probability threshold change only - the part
of the child-safe feature that combine_scores() applies unconditionally.
The blacklist-override threshold change is unit-tested directly instead
(see tests/test_risk_scoring.py::TestChildSafeMode) since it needs a
threat_intel_score input the offline dataset doesn't have.

USAGE
-----
    python src/evaluate_child_safe_mode.py
Writes models/child_safe_evaluation.json and prints a summary table.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from risk_scoring import combine_scores

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "processed" / "test.csv"


def _flagged(risk_level: str) -> bool:
    """'Flagged' = not a plain safe verdict, in either profile."""
    return risk_level != "safe"


def main():
    model = joblib.load(MODELS_DIR / "xgboost.joblib")
    df = pd.read_csv(DATA_PATH)

    y_true = df["label"].astype(int)
    X = df.drop(columns=["label"])

    saved_preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    feature_columns = saved_preprocessor["feature_columns"]
    X = X.reindex(columns=feature_columns, fill_value=0)
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    phishing_probabilities = model.predict_proba(X)[:, 1]

    rows = []
    for prob, label in zip(phishing_probabilities, y_true):
        standard = combine_scores(float(prob), threat_intel_score=None, child_safe=False)
        child_safe = combine_scores(float(prob), threat_intel_score=None, child_safe=True)
        rows.append(
            {
                "label": int(label),  # 1 = phishing, 0 = legitimate
                "standard_risk_level": standard["risk_level"],
                "child_safe_risk_level": child_safe["risk_level"],
                "standard_flagged": _flagged(standard["risk_level"]),
                "child_safe_flagged": _flagged(child_safe["risk_level"]),
            }
        )
    results = pd.DataFrame(rows)

    def rates(flagged_col):
        phishing = results[results["label"] == 1]
        legitimate = results[results["label"] == 0]
        # Recall of the "flagged" decision over actual phishing rows
        # (higher is better - fewer phishing sites slip through as
        # "safe"): analogous to recall, but over the flagged/not-flagged
        # decision rather than the raw model prediction.
        phishing_flagged_rate = phishing[flagged_col].mean() if len(phishing) else float("nan")
        # False-positive rate over actual legitimate rows (lower is
        # better - fewer legitimate sites get needlessly flagged):
        legitimate_flagged_rate = legitimate[flagged_col].mean() if len(legitimate) else float("nan")
        return {
            "phishing_sites_flagged_rate": round(float(phishing_flagged_rate), 4),
            "phishing_sites_missed_as_safe_rate": round(float(1 - phishing_flagged_rate), 4),
            "legitimate_sites_flagged_rate": round(float(legitimate_flagged_rate), 4),
            "n_phishing": int(len(phishing)),
            "n_legitimate": int(len(legitimate)),
        }

    summary = {
        "dataset": str(DATA_PATH.relative_to(ROOT)),
        "n_rows": int(len(results)),
        "note": (
            "Offline re-scoring of the existing held-out test split only - "
            "no threat_intel_score (not available for historical CSV rows), "
            "and no real child participants (out of ethical scope). See "
            "module docstring."
        ),
        "standard_profile": rates("standard_flagged"),
        "child_safe_profile": rates("child_safe_flagged"),
    }

    out_path = MODELS_DIR / "child_safe_evaluation.json"
    out_path.write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
