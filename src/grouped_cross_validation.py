"""
grouped_cross_validation.py
---------------------------
Checks whether the reported performance depends on URLs from the same
registered domain appearing in both the training and the test data.

The main experiments use a stratified 70/15/15 split of rows. A domain can
then appear on both sides of the split (for example www.example.com in
training and shop.example.com in testing), which could let the model
recognise the domain rather than learn general phishing patterns.

Here the whole dataset is split with StratifiedGroupKFold, grouping by
registered domain, so every domain falls entirely inside one fold. The
encoders are re-fitted on each training fold, exactly as preprocess.py
does for the main split, and XGBoost uses the same settings as
cross_validation.py. The results are reported next to the ordinary
(row-level) stratified 5-fold result for comparison.

Usage:
    python src/grouped_cross_validation.py

Reads:  data/processed/dataset.csv
Writes: models/grouped_cross_validation_results.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from preprocess import engineer_features, fit_preprocessor, apply_preprocessor  # noqa: E402

N_FOLDS = 5


def registered_domain(row) -> str:
    dom, suf = str(row["domain"]).lower(), str(row["suffix"]).lower()
    return f"{dom}.{suf}" if suf and suf != "nan" else dom


def run(df, y, splits):
    scores = {"precision": [], "recall": [], "f1": [], "roc_auc": []}
    for tr, te in splits:
        X_tr, X_te = df.iloc[tr].drop(columns=["label"]), df.iloc[te].drop(columns=["label"])
        fitted = fit_preprocessor(X_tr)
        A = apply_preprocessor(X_tr, fitted)
        B = apply_preprocessor(X_te, fitted).reindex(columns=A.columns, fill_value=0)
        A = A.apply(pd.to_numeric, errors="coerce").fillna(0)
        B = B.apply(pd.to_numeric, errors="coerce").fillna(0)
        model = XGBClassifier(n_estimators=300, max_depth=7, learning_rate=0.20,
                              eval_metric="logloss", random_state=42, n_jobs=-1)
        model.fit(A, y.iloc[tr])
        p = model.predict_proba(B)[:, 1]
        pred = (p >= 0.5).astype(int)
        yt = y.iloc[te]
        scores["precision"].append(precision_score(yt, pred))
        scores["recall"].append(recall_score(yt, pred))
        scores["f1"].append(f1_score(yt, pred))
        scores["roc_auc"].append(roc_auc_score(yt, p))
    return {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "per_fold": [float(x) for x in v]}
            for k, v in scores.items()}


def main():
    raw = pd.read_csv(ROOT / "data" / "processed" / "dataset.csv")
    groups = raw.apply(registered_domain, axis=1)
    df = engineer_features(raw.copy())
    y = df["label"]

    shared = (raw.assign(g=groups).groupby("g")["label"].count() > 1).sum()
    print(f"{len(raw)} rows, {groups.nunique()} registered domains, {shared} domains with more than one URL")

    row_splits = StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(df, y)
    grp_splits = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=42).split(df, y, groups)

    out = {"n_folds": N_FOLDS, "rows": int(len(raw)), "registered_domains": int(groups.nunique()),
           "domains_with_multiple_urls": int(shared),
           "row_level_stratified": run(df, y, row_splits),
           "domain_grouped": run(df, y, grp_splits)}
    for name in ("row_level_stratified", "domain_grouped"):
        m = out[name]
        print(f"{name:<22} F1 {m['f1']['mean']:.4f} (sd {m['f1']['std']:.4f})  "
              f"precision {m['precision']['mean']:.4f}  recall {m['recall']['mean']:.4f}  "
              f"ROC-AUC {m['roc_auc']['mean']:.4f}")
    (ROOT / "models" / "grouped_cross_validation_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
