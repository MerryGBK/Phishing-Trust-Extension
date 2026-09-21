"""
preprocess.py
-------------
Turns data/processed/dataset.csv (raw features from feature_extraction.py)
into model-ready train/validation/test splits. Corresponds to the start of
Section 2.3 (Machine Learning Methodology) in your proposal.

WHY EACH DECISION IS MADE THIS WAY
-----------------------------------

1. url and domain are DROPPED as model inputs.
   Using the literal domain name as a feature would let the model just
   memorise "this exact domain was phishing in training" instead of
   learning generalisable patterns (URL shape, SSL behaviour, domain age).
   That would inflate your training/test scores while failing completely
   on any phishing site not already in the dataset - a classic data
   leakage mistake. Worth a sentence in your Methodology chapter.

2. ssl_not_before / ssl_not_after (raw date strings) are DROPPED and
   replaced by one engineered feature: ssl_validity_days = how many days
   the certificate is valid for. Phishing infrastructure very often uses
   short-lived, free, automated certificates - the raw dates themselves
   aren't a generalisable pattern, but the *duration* can be.

3. Missing WHOIS data (domain_age_days) is NOT dropped and NOT silently
   filled with 0 (that would look like "brand new domain" - a real
   phishing signal - which would corrupt the data). Instead:
     - a domain_age_missing indicator column (1/0) preserves the fact that
       it was missing (itself informative - many phishing domains hide
       WHOIS data)
     - the actual value is imputed with the TRAINING SET's median, so the
       model still gets a numeric input to work with

4. Categorical columns (suffix, ssl_issuer) are ONE-HOT ENCODED, but only
   for the most frequent categories (top 15), with everything else bucketed
   into "other". Suffix alone has dozens of values (com, org, shop, tk,
   digital, bond, ...) - one-hot encoding every single one would create a
   huge, mostly-empty feature space and let the model overfit to rare
   TLDs seen only once or twice.

5. The fitted encoders (which categories count as "top 15", the median
   used for imputation) are saved to models/preprocessor.joblib. This
   matters for later: the FastAPI backend (O2) must transform a brand-new,
   single incoming URL using the EXACT SAME encoding the models were
   trained on, not re-fit encoders on one row.

6. Split is 70/15/15 (train/val/test), STRATIFIED on label so the 50/50
   class balance is preserved in all three subsets - matching Section 2.3
   of your proposal exactly.

USAGE
-----
    python src/preprocess.py

Reads:  data/processed/dataset.csv
Writes: data/processed/train.csv
        data/processed/val.csv
        data/processed/test.csv
        models/preprocessor.joblib
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TOP_N_CATEGORIES = 15


def parse_ssl_date(value):
    """SSL dates come from Python's ssl module as strings like
    'Aug 10 08:39:49 2026 GMT'. Returns a pandas Timestamp or NaT."""
    if pd.isna(value) or not value:
        return pd.NaT
    try:
        return pd.to_datetime(value, format="%b %d %H:%M:%S %Y %Z", errors="coerce")
    except Exception:
        return pd.NaT


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds ssl_validity_days and domain_age_missing; drops columns that
    should not be model inputs (see module docstring, points 1-2)."""
    df = df.copy()

    not_before = df["ssl_not_before"].apply(parse_ssl_date)
    not_after = df["ssl_not_after"].apply(parse_ssl_date)
    df["ssl_validity_days"] = (not_after - not_before).dt.days

    df["domain_age_missing"] = df["domain_age_days"].isna().astype(int)

    # Clip to plausible real-world ranges. Real certificate/WHOIS data
    # occasionally contains outliers (a certificate with an unusual expiry
    # far in the future, a WHOIS date parsed with the wrong timezone giving
    # a negative age) that don't reflect a genuine signal - they're data
    # errors. Left uncapped, a single extreme value (e.g. ssl_validity_days
    # in the hundreds of thousands) can cause a forward-pass overflow in
    # the neural network, producing NaN loss within the first few epochs -
    # exactly the failure this project hit empirically during training.
    # 0-3650 days (10 years) covers real certificate lifetimes generously.
    # 0-20000 days (~55 years) covers real domain ages generously.
    n_ssl_outliers = ((df["ssl_validity_days"] < 0) | (df["ssl_validity_days"] > 3650)).sum()
    n_age_outliers = ((df["domain_age_days"] < 0) | (df["domain_age_days"] > 20000)).sum()
    if n_ssl_outliers:
        print(f"  [preprocess] clipping {n_ssl_outliers} ssl_validity_days outlier(s) to [0, 3650]")
    if n_age_outliers:
        print(f"  [preprocess] clipping {n_age_outliers} domain_age_days outlier(s) to [0, 20000]")
    df["ssl_validity_days"] = df["ssl_validity_days"].clip(lower=0, upper=3650)
    df["domain_age_days"] = df["domain_age_days"].clip(lower=0, upper=20000)

    # domain_popularity_rank is deliberately EXCLUDED from the deployed
    # feature set, despite being fully implemented in
    # feature_extraction.py and present in the raw dataset. An ablation
    # study (src/ablation_popularity_feature.py) found that including it
    # inflated test-set F1 from ~0.96 to ~0.997 - a gap far outside the
    # range any published phishing-detection result in the Literature
    # Review achieves. Investigation confirmed the cause: this project's
    # legitimate training URLs are themselves sampled from the same
    # Tranco list used to compute the feature, so the model was
    # substantially learning "is this URL absent from Tranco?" - a
    # near-tautological shortcut tied to how the dataset was constructed,
    # not a genuinely generalisable phishing signal. Deploying it would
    # also likely increase false positives in practice: many real,
    # legitimate but less-famous sites (small businesses, regional sites)
    # are absent from any static top-1M snapshot too.
    #
    # The feature is left implemented and documented, not deleted,
    # because (a) it fulfils Architecture Overview's "domain popularity
    # rank" commitment as a properly tested design decision rather than
    # an unexplored gap, and (b) future work could revisit it using a
    # popularity source independent from the one used to construct the
    # training data, removing this specific leakage risk.
    df = df.drop(columns=["domain_popularity_rank"])

    df = df.drop(columns=["url", "domain", "ssl_not_before", "ssl_not_after"])
    return df


def bucket_rare_categories(series: pd.Series, top_categories) -> pd.Series:
    """Any category not in top_categories (learned from the TRAINING set
    only) becomes 'other'. Missing values become 'missing' - its own
    category, not silently merged into 'other'.

    Found via a unit test written after the fact (test_preprocess.py):
    an earlier version only kept 'missing' as its own category when it
    happened to be frequent enough to land in top_categories by chance
    (fit_preprocessor() computes top_categories over the training data
    AFTER filling NaN with 'missing', so a rare-missingness column would
    have its missing rows silently folded into 'other' instead). Since
    missingness itself can be informative (e.g. many phishing domains
    hide WHOIS/SSL data), this now guarantees 'missing' is preserved
    regardless of frequency, matching what the docstring always claimed."""
    filled = series.fillna("missing")
    is_known_or_missing = filled.isin(top_categories) | (filled == "missing")
    return filled.where(is_known_or_missing, "other")


def fit_preprocessor(train_df: pd.DataFrame) -> dict:
    """Learns everything that must come ONLY from the training set:
    which categories are 'top 15', and the median used to impute missing
    domain ages. Reusing these exact values on val/test/production prevents
    information leaking from val/test back into training."""
    suffix_top = train_df["suffix"].value_counts().nlargest(TOP_N_CATEGORIES).index.tolist()
    issuer_top = train_df["ssl_issuer"].fillna("missing").value_counts().nlargest(TOP_N_CATEGORIES).index.tolist()
    age_median = train_df["domain_age_days"].median()

    return {
        "suffix_top": suffix_top,
        "issuer_top": issuer_top,
        "age_median": age_median,
    }


def apply_preprocessor(df: pd.DataFrame, fitted: dict) -> pd.DataFrame:
    """Applies the fitted encoders/imputers to any split (train, val, test,
    or later a single live URL in the backend)."""
    df = df.copy()

    df["domain_age_days"] = df["domain_age_days"].fillna(fitted["age_median"])

    suffix_bucketed = bucket_rare_categories(df["suffix"], fitted["suffix_top"])
    issuer_bucketed = bucket_rare_categories(df["ssl_issuer"], fitted["issuer_top"])

    suffix_dummies = pd.get_dummies(suffix_bucketed, prefix="suffix")
    issuer_dummies = pd.get_dummies(issuer_bucketed, prefix="ssl_issuer")

    # Guarantee every split has identical columns, even if a category
    # happened not to appear in this particular split (e.g. val/test).
    for col in [f"suffix_{c}" for c in fitted["suffix_top"] + ["other"]]:
        if col not in suffix_dummies:
            suffix_dummies[col] = 0
    for col in [f"ssl_issuer_{c}" for c in fitted["issuer_top"] + ["other", "missing"]]:
        if col not in issuer_dummies:
            issuer_dummies[col] = 0

    df = df.drop(columns=["suffix", "ssl_issuer"])
    df = pd.concat([df.reset_index(drop=True),
                     suffix_dummies.reset_index(drop=True),
                     issuer_dummies.reset_index(drop=True)], axis=1)

    df["ssl_validity_days"] = df["ssl_validity_days"].fillna(0)
    return df


def main():
    in_path = PROCESSED_DIR / "dataset.csv"
    if not in_path.exists():
        sys.exit(f"Missing {in_path} - run build_dataset.py first.")

    print(f"Loading {in_path} ...")
    df = pd.read_csv(in_path)
    print(f"Loaded {len(df)} rows, {df['label'].sum()} phishing / {(df['label']==0).sum()} legitimate")

    df = engineer_features(df)

    y = df["label"]
    X = df.drop(columns=["label"])

    # 70/15/15 stratified split: first split off 70% train, then split the
    # remaining 30% evenly into val (15%) and test (15%).
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )
    print(f"\nSplit sizes -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")

    # Fit encoders/imputer on TRAIN ONLY, then apply identically everywhere.
    fitted = fit_preprocessor(X_train)
    X_train_enc = apply_preprocessor(X_train, fitted)
    X_val_enc = apply_preprocessor(X_val, fitted)
    X_test_enc = apply_preprocessor(X_test, fitted)

    # Re-align val/test columns to train's column order exactly (safety net
    # in case pandas produced dummies in a different order).
    X_val_enc = X_val_enc.reindex(columns=X_train_enc.columns, fill_value=0)
    X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)

    train_out = X_train_enc.copy()
    train_out["label"] = y_train.values
    val_out = X_val_enc.copy()
    val_out["label"] = y_val.values
    test_out = X_test_enc.copy()
    test_out["label"] = y_test.values

    train_out.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_out.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_out.to_csv(PROCESSED_DIR / "test.csv", index=False)

    joblib.dump({"fitted": fitted, "feature_columns": list(X_train_enc.columns)},
                MODELS_DIR / "preprocessor.joblib")

    print(f"\nSaved:")
    print(f"  {PROCESSED_DIR / 'train.csv'}  ({train_out.shape[0]} rows x {train_out.shape[1]} cols)")
    print(f"  {PROCESSED_DIR / 'val.csv'}    ({val_out.shape[0]} rows x {val_out.shape[1]} cols)")
    print(f"  {PROCESSED_DIR / 'test.csv'}   ({test_out.shape[0]} rows x {test_out.shape[1]} cols)")
    print(f"  {MODELS_DIR / 'preprocessor.joblib'}")
    print(f"\nClass balance check (should be ~50/50 in each split):")
    print(f"  train: {y_train.mean():.3f}  val: {y_val.mean():.3f}  test: {y_test.mean():.3f}")


if __name__ == "__main__":
    main()
