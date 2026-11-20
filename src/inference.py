"""
inference.py
-------------
The single-URL inference pipeline used by the backend API. Reuses the
EXACT SAME functions as training (feature_extraction.py, preprocess.py,
explain_shap.py) applied to one live URL instead of a 10,000-row batch -
this is deliberate: the backend can never silently drift out of sync
with what the deployed model was actually trained on, because there is
only one implementation of each step, not a duplicated "production
version" that could quietly diverge over time.

Models are loaded ONCE at first use (module-level cache), not on every
request - loading an XGBoost model + SHAP explainer per request would
make the ~2-second response target from Architecture Overview Section
2.1 impossible.

USAGE
-----
    from inference import analyze_url
    result = analyze_url("https://example.com")
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_extraction import extract_all_features
from preprocess import engineer_features, apply_preprocessor
from explain_shap import build_tree_explainer
from risk_scoring import combine_scores
from explanation_text import generate_explanation
from threat_intelligence import get_threat_intelligence_score

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

TOP_FACTORS_COUNT = 5

# Populated on first call to _load_artifacts() - see module docstring for
# why this happens once, not per-request.
_model = None
_feature_columns = None
_fitted_preprocessor = None
_explainer = None


def _load_artifacts():
    global _model, _feature_columns, _fitted_preprocessor, _explainer
    if _model is not None:
        return  # already loaded - reused across requests

    model_path = MODELS_DIR / "xgboost.joblib"
    preprocessor_path = MODELS_DIR / "preprocessor.joblib"
    if not model_path.exists() or not preprocessor_path.exists():
        raise FileNotFoundError(
            "Missing models/xgboost.joblib or models/preprocessor.joblib - "
            "run preprocess.py and train_xgboost.py first."
        )

    _model = joblib.load(model_path)
    saved_preprocessor = joblib.load(preprocessor_path)
    _fitted_preprocessor = saved_preprocessor["fitted"]
    _feature_columns = saved_preprocessor["feature_columns"]
    _explainer = build_tree_explainer(_model)


def _build_feature_row(url: str) -> pd.DataFrame:
    """Runs the same extraction used when building the training dataset
    (WHOIS + SSL lookups included), for exactly one URL."""
    raw = extract_all_features(url, do_network_lookups=True)
    raw["url"] = url  # engineer_features() expects and drops this column,
    # matching the schema build_dataset.py produces (url + extracted
    # features together) - kept here for that reason, not used as a
    # model input itself.
    return pd.DataFrame([raw])


def analyze_url(url: str, child_safe: bool = False) -> dict:
    """Returns a trust score, risk level, and the top SHAP-contributing
    features for a single URL - the same three things the Chrome
    extension will eventually render (Architecture Overview Section 4).

    child_safe forwards to combine_scores() (stricter risk thresholds,
    lower blacklist-override bar) and to generate_explanation() (short,
    plain-language wording instead of the SHAP-derived paragraph). The
    underlying ML prediction, threat-intelligence lookup, and top_factors
    list are unaffected - child_safe only changes how the same evidence
    is thresholded and phrased, not what evidence is gathered."""
    _load_artifacts()

    row_df = _build_feature_row(url)
    engineered = engineer_features(row_df)
    encoded = apply_preprocessor(engineered, _fitted_preprocessor)
    X = encoded.reindex(columns=_feature_columns, fill_value=0)

    # A single-row DataFrame sometimes lets pandas infer 'object' dtype
    # for a column that should be numeric (e.g. when the one value present
    # is None before any other row is around to force a proper float
    # dtype) - something that never shows up when preprocessing a full
    # batch of thousands of rows together. XGBoost requires strictly
    # numeric/bool/category dtypes, so this is coerced explicitly here as
    # a safety net specific to the single-row inference path.
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    phishing_probability = float(_model.predict_proba(X)[0, 1])

    # Threat Intelligence layer (Architecture Overview Section 3.2 / O2).
    # Runs after the ML feature extraction rather than fully in parallel
    # with it, for simplicity - get_threat_intelligence_score() already
    # parallelises its own three external calls internally. Running this
    # concurrently with the WHOIS/SSL feature lookups above would shave
    # more time off the total response, and is a reasonable, named future
    # optimisation rather than something this version needed to do.
    threat_intel_result = get_threat_intelligence_score(url)
    score_info = combine_scores(phishing_probability, threat_intel_result["score"], child_safe=child_safe)

    shap_result = _explainer(X)
    contributions = pd.Series(shap_result.values[0], index=X.columns)
    top_features = contributions.abs().sort_values(ascending=False).head(TOP_FACTORS_COUNT)

    top_factors = [
        {
            "feature": feat,
            "value": float(X.iloc[0][feat]),
            "shap_contribution": round(float(contributions[feat]), 4),
        }
        for feat in top_features.index
    ]

    return {
        "url": url,
        "trust_score": score_info["trust_score"],
        "risk_level": score_info["risk_level"],
        "phishing_probability": round(phishing_probability, 4),
        "threat_intelligence": {
            "used": score_info["used_threat_intelligence"],
            "blacklist_override": score_info["blacklist_override"],
            "sources_available": threat_intel_result["sources_available"],
        },
        "explanation_text": generate_explanation(
            score_info["trust_score"], score_info["risk_level"], top_factors,
            child_safe=child_safe,
            # When WHOIS returned no date, domain_age_days holds the imputed
            # training median, so the text must not describe it as a real age.
            domain_age_known=not bool(X.iloc[0].get("domain_age_missing", 0)),
        ),
        "top_factors": top_factors,
        "child_safe": child_safe,
    }


if __name__ == "__main__":
    # Quick manual check: python src/inference.py <url> [--child-safe]
    args = [a for a in sys.argv[1:] if a != "--child-safe"]
    test_url = args[0] if args else "https://www.google.com"
    child_safe_flag = "--child-safe" in sys.argv[1:]
    import json
    print(json.dumps(analyze_url(test_url, child_safe=child_safe_flag), indent=2))
