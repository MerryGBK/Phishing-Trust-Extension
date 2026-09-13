"""
explain_shap.py
----------------
Implements the Explainability Layer from Architecture Overview v2, Section
3.4, and Section 2.3 of the proposal's Machine Learning Methodology: SHAP
(SHapley Additive exPlanations) values that show WHY the model scored a
given URL as risky, not just the score itself.

WHY SHAP, AND WHY ON XGBOOST SPECIFICALLY
--------------------------------------------
SHAP is grounded in cooperative game theory (Lundberg & Lee, 2017, already
in your reference list [15]): it fairly distributes a prediction's outcome
across every input feature, answering "how much did each feature push this
specific prediction toward phishing vs legitimate?" - which is a stronger,
more principled explanation than raw feature_importances_ (which only
describes the model's behaviour on average across ALL predictions, not
for one specific URL).

This script explains XGBoost specifically because it was the best-performing
model (highest F1 on the test set) - the one that would actually be
deployed in the browser extension, so it's the one whose decisions need
to be explainable to end users. shap.TreeExplainer is used rather than the
slower, model-agnostic KernelExplainer because it computes EXACT SHAP
values for tree ensembles (Random Forest, XGBoost) in polynomial time,
instead of approximating them - both faster and more precise here.

WHAT THIS PRODUCES
--------------------
1. A global summary plot (bar chart): which features matter most across
   ALL predictions, on average - the "big picture" view for your Results
   chapter.
2. A beeswarm plot: same features, but also showing whether high or low
   values of each feature push predictions toward phishing or legitimate -
   richer than the bar chart, good for your Discussion chapter.
3. Two waterfall plots for INDIVIDUAL predictions (one correctly-classified
   phishing URL, one correctly-classified legitimate URL) - this is the
   closest offline equivalent to what the Chrome extension will eventually
   show the end user: "this specific site was flagged because of X, Y, Z."

USAGE
-----
    python src/explain_shap.py

Reads:  data/processed/test.csv
        models/xgboost.joblib
Writes: models/shap_summary_bar.png
        models/shap_summary_beeswarm.png
        models/shap_example_phishing.png
        models/shap_example_legitimate.png
        models/shap_values.joblib
"""

from pathlib import Path
import builtins

import joblib
import matplotlib
matplotlib.use("Agg")  # headless - saves files directly, no GUI window needed
import matplotlib.pyplot as plt
import pandas as pd
import shap

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# SHAP's TreeExplainer is fast enough to run on the whole test set, but a
# sample is used for the summary plots to keep the figures readable and
# the run quick - 500 rows is plenty to see stable, representative patterns.
SUMMARY_SAMPLE_SIZE = 500


def build_tree_explainer(model):
    """Works around a known shap/XGBoost version-compatibility bug.

    XGBoost always represents its internal base_score parameter as a
    bracket-wrapped scientific-notation string when serialised, e.g.
    "[5E-1]" - this is inherent to how XGBoost stores this field
    internally and reappears every time the model is re-serialised, so it
    cannot be fixed by editing a saved file and reloading it (confirmed:
    that approach was tried and the bracket format returns regardless).

    Some shap versions parse this with a direct scalar conversion:
        self.base_score = float(learner_model_param["base_score"])
    which raises ValueError: could not convert string to float: '[5E-1]'.

    This works around it at the only point that actually matters: while
    shap's TreeExplainer constructor runs, Python's built-in float() is
    temporarily replaced with a version that strips a surrounding
    '[...]' before parsing, then immediately restored via try/finally.
    Every normal numeric string or number still behaves exactly as before -
    only the specific bracket-wrapped case is affected."""
    real_float = builtins.float

    def lenient_float(x, *args, **kwargs):
        if isinstance(x, str) and x.startswith("[") and x.endswith("]"):
            x = x[1:-1]
        return real_float(x, *args, **kwargs)

    builtins.float = lenient_float
    try:
        return shap.TreeExplainer(model)
    except TypeError:
        # A different shap version may use float as a numpy dtype
        # specifier (e.g. np.asarray(x, dtype=float)) rather than calling
        # it on a string - our lenient wrapper is a plain function, not a
        # type, so it cannot serve as a dtype. If that happens, retry with
        # the real float restored; the bracket bug does not occur on that
        # code path in the first place.
        builtins.float = real_float
        return shap.TreeExplainer(model)
    finally:
        builtins.float = real_float


def main():
    model_path = MODELS_DIR / "xgboost.joblib"
    if not model_path.exists():
        raise SystemExit(f"Missing {model_path} - run train_xgboost.py first.")

    print("Loading XGBoost model and test set ...")
    model = joblib.load(model_path)
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    y_test = test_df["label"]
    X_test = test_df.drop(columns=["label"])

    print("Building SHAP TreeExplainer ...")
    explainer = build_tree_explainer(model)

    sample_idx = X_test.sample(n=min(SUMMARY_SAMPLE_SIZE, len(X_test)), random_state=42).index
    X_sample = X_test.loc[sample_idx]

    print(f"Computing SHAP values for {len(X_sample)} test-set rows ...")
    shap_values = explainer(X_sample)

    print("\nSaving global summary plots ...")

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.gcf().set_size_inches(11, 8)
    plt.title("Global feature importance (mean |SHAP value|) - XGBoost")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "shap_summary_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.gcf().set_size_inches(11, 8)
    plt.title("Feature impact direction - XGBoost")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("Saved:")
    print(f"  {MODELS_DIR / 'shap_summary_bar.png'}")
    print(f"  {MODELS_DIR / 'shap_summary_beeswarm.png'}")

    # Individual examples: find one correctly-predicted phishing URL and one
    # correctly-predicted legitimate URL in the sample, to show a concrete
    # "why was THIS site flagged" explanation - the closest offline preview
    # of what the Chrome extension will eventually show a user.
    preds_sample = model.predict(X_sample)
    y_sample = y_test.loc[sample_idx].values

    phishing_correct = [i for i in range(len(X_sample))
                         if preds_sample[i] == 1 and y_sample[i] == 1]
    legit_correct = [i for i in range(len(X_sample))
                      if preds_sample[i] == 0 and y_sample[i] == 0]

    if phishing_correct:
        idx = phishing_correct[0]
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(shap_values[idx], show=False)
        plt.title("Example: correctly-flagged phishing URL")
        plt.tight_layout()
        plt.savefig(MODELS_DIR / "shap_example_phishing.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  {MODELS_DIR / 'shap_example_phishing.png'}")

    if legit_correct:
        idx = legit_correct[0]
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(shap_values[idx], show=False)
        plt.title("Example: correctly-identified legitimate URL")
        plt.tight_layout()
        plt.savefig(MODELS_DIR / "shap_example_legitimate.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  {MODELS_DIR / 'shap_example_legitimate.png'}")

    joblib.dump(
        {"shap_values": shap_values, "sample_index": list(sample_idx)},
        MODELS_DIR / "shap_values.joblib",
    )
    print(f"  {MODELS_DIR / 'shap_values.joblib'}  (raw values, for reuse in the backend later)")

    # Print the global ranking as text too, for quick reference / copying
    # straight into the dissertation without opening the images.
    mean_abs_shap = pd.Series(
        abs(shap_values.values).mean(axis=0), index=X_sample.columns
    ).sort_values(ascending=False)
    print("\nTop 10 features by mean |SHAP value| (global importance):")
    for feat, val in mean_abs_shap.head(10).items():
        print(f"  {feat:<30} {val:.4f}")


if __name__ == "__main__":
    main()
