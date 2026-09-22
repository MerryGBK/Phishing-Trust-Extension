"""
cross_validation.py
----------------------
Adds a statistical robustness check alongside the single train/val/test
split used everywhere else in this project. A single held-out test set
(as used in train_xgboost.py etc.) gives one F1 number - it can't
distinguish "the model is genuinely this good" from "this particular
70/15/15 split happened to be a favourable one". 5-fold stratified
cross-validation on the TRAINING set answers that: it reports a MEAN and
STANDARD DEVIATION across 5 different train/validate partitions, so a
small std (tight spread) is evidence the reported performance is stable
and not a lucky split, while a large std would itself be an important,
honest finding.

WHY THIS RUNS ON data/processed/train.csv, NOT THE HELD-OUT TEST SET
--------------------------------------------------------------------------
The test set (test.csv) must stay completely untouched for the single,
final, already-reported evaluation (per this project's documented
methodology: "models compared on the untouched test set only once").
Cross-validation here runs entirely within the training data, giving an
independent robustness signal without touching that held-out set again.

USAGE
-----
    python src/cross_validation.py

Reads:  data/processed/train.csv
Writes: models/cross_validation_results.json
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

N_FOLDS = 5


def main():
    train_path = PROCESSED_DIR / "train.csv"
    if not train_path.exists():
        raise SystemExit(f"Missing {train_path} - run preprocess.py first.")

    df = pd.read_csv(train_path)
    y = df["label"]
    X = df.drop(columns=["label"])
    print(f"Loaded {len(X)} training rows for {N_FOLDS}-fold cross-validation ...")

    # Same hyperparameters as the 'aggressive' config selected by
    # train_xgboost.py's validation-set comparison, for a like-for-like
    # robustness check of the model actually deployed - not a fresh
    # hyperparameter search (that already happened once, on val.csv;
    # repeating it inside each CV fold would be a much longer-running,
    # different kind of experiment).
    model = XGBClassifier(
        n_estimators=300, max_depth=7, learning_rate=0.20,
        subsample=1.0, colsample_bytree=1.0,
        eval_metric="logloss", random_state=42, n_jobs=-1,
    )

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    scoring = ["precision", "recall", "f1", "roc_auc"]
    scores = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=1)

    print(f"\n{'metric':<12} {'mean':>8} {'std':>8}   per-fold values")
    summary = {}
    for metric in scoring:
        key = f"test_{metric}"
        values = scores[key]
        mean, std = values.mean(), values.std()
        summary[metric] = {"mean": float(mean), "std": float(std), "per_fold": values.tolist()}
        formatted = ", ".join(f"{v:.4f}" for v in values)
        print(f"{metric:<12} {mean:>8.4f} {std:>8.4f}   [{formatted}]")

    f1_std = summary["f1"]["std"]
    print(f"\nInterpretation: an F1 standard deviation of {f1_std:.4f} across "
          f"{N_FOLDS} folds", end=" ")
    if f1_std < 0.01:
        print("is very tight - strong evidence the single train/val/test split's "
              "reported F1 reflects genuine, stable model performance rather than a "
              "favourable split.")
    elif f1_std < 0.03:
        print("is reasonably tight - the single-split F1 is a fair estimate, with "
              "some normal fold-to-fold variation worth acknowledging.")
    else:
        print("shows meaningful spread - worth reporting honestly as evidence the "
              "single-split F1 alone should be read with some caution.")

    with open(MODELS_DIR / "cross_validation_results.json", "w") as f:
        json.dump({"n_folds": N_FOLDS, "metrics": summary}, f, indent=2)
    print(f"\nSaved -> {MODELS_DIR / 'cross_validation_results.json'}")


if __name__ == "__main__":
    main()
