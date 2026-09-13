"""
train_xgboost.py
-----------------
Trains and evaluates the second classifier required by Objective O3:
an XGBoost gradient-boosting model.

WHY XGBOOST, AND HOW IT DIFFERS FROM RANDOM FOREST
----------------------------------------------------
Random Forest builds many trees independently and averages them.
XGBoost builds trees SEQUENTIALLY - each new tree specifically corrects
the mistakes of the ones before it (gradient boosting). This usually
squeezes out extra accuracy on tabular data like this dataset, at the
cost of being more prone to overfitting if left unchecked - which is
exactly what early stopping (below) is for.

EARLY STOPPING (a technique Random Forest doesn't have/need)
---------------------------------------------------------------
XGBoost keeps adding trees until told to stop. Left unchecked with
n_estimators=1000, it would keep fitting the training set more and more
closely long after it stops generalising to new data. early_stopping_rounds
watches the VALIDATION set's performance after every tree added; if it
hasn't improved for that many rounds in a row, training stops and the
best-performing iteration is kept - not the last one. This is a standard,
citable technique (Chen & Guestrin, 2016, the original XGBoost paper) and
directly prevents overfitting without you having to guess the "right"
number of trees by hand.

METHODOLOGY NOTE (same discipline as train_random_forest.py):
    Hyperparameter configurations are compared on the VALIDATION set only
    (which also drives early stopping for each). The winning configuration
    is evaluated exactly once on the untouched TEST set.

USAGE
-----
    python src/train_xgboost.py

Reads:  data/processed/train.csv, val.csv, test.csv
Writes: models/xgboost.joblib
        models/xgboost_metrics.json
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix,
)

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# max_depth: shallower trees than Random Forest is typical for boosting -
#   each tree only needs to fix small residual errors, not learn everything.
# learning_rate: how much each new tree's correction counts. Lower = more
#   cautious, needs more trees but generalises better; higher = faster but
#   risks overshooting.
# subsample / colsample_bytree: each tree trains on a random subset of
#   rows/columns - like Random Forest's randomness, but applied on top of
#   boosting to reduce overfitting further.
CANDIDATE_CONFIGS = [
    {"name": "conservative", "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8},
    {"name": "balanced",     "max_depth": 5, "learning_rate": 0.10, "subsample": 0.8, "colsample_bytree": 0.8},
    {"name": "aggressive",   "max_depth": 7, "learning_rate": 0.20, "subsample": 1.0, "colsample_bytree": 1.0},
]

N_ESTIMATORS_CAP = 500       # upper bound - early stopping decides the real number
EARLY_STOPPING_ROUNDS = 20


def load_split(name: str):
    df = pd.read_csv(PROCESSED_DIR / f"{name}.csv")
    y = df["label"]
    X = df.drop(columns=["label"])
    return X, y


def evaluate(model, X, y) -> dict:
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]
    return {
        "precision": precision_score(y, preds),
        "recall": recall_score(y, preds),
        "f1": f1_score(y, preds),
        "auc_roc": roc_auc_score(y, probs),
    }


def main():
    print("Loading train/val/test splits ...")
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")
    print(f"  train: {len(X_train)}  val: {len(X_val)}  test: {len(X_test)}")

    print("\nComparing hyperparameter configurations on the VALIDATION set")
    print("(each trained with early stopping - watch how many trees each actually uses):")
    print(f"{'config':<14} {'trees used':>10} {'precision':>10} {'recall':>10} {'f1':>10} {'auc_roc':>10}")

    results = []
    for cfg in CANDIDATE_CONFIGS:
        model = XGBClassifier(
            n_estimators=N_ESTIMATORS_CAP,
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            subsample=cfg["subsample"],
            colsample_bytree=cfg["colsample_bytree"],
            eval_metric="logloss",
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        val_metrics = evaluate(model, X_val, y_val)
        trees_used = model.best_iteration + 1 if model.best_iteration is not None else N_ESTIMATORS_CAP
        results.append((cfg, model, val_metrics, trees_used))
        print(f"{cfg['name']:<14} {trees_used:>10} {val_metrics['precision']:>10.4f} "
              f"{val_metrics['recall']:>10.4f} {val_metrics['f1']:>10.4f} "
              f"{val_metrics['auc_roc']:>10.4f}")

    best_cfg, best_model, best_val_metrics, best_trees = max(results, key=lambda r: r[2]["f1"])
    print(f"\nBest configuration by validation F1: '{best_cfg['name']}' "
          f"(F1={best_val_metrics['f1']:.4f}, used {best_trees} trees before early stopping)")

    print("\nFinal, one-time evaluation on the held-out TEST set:")
    test_metrics = evaluate(best_model, X_test, y_test)
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    preds_test = best_model.predict(X_test)
    print("\nClassification report (test set):")
    print(classification_report(y_test, preds_test, target_names=["legitimate", "phishing"]))

    cm = confusion_matrix(y_test, preds_test)
    print("Confusion matrix (test set) - rows=actual, cols=predicted:")
    print(f"                 predicted legit   predicted phishing")
    print(f"  actual legit        {cm[0][0]:>6}              {cm[0][1]:>6}")
    print(f"  actual phishing     {cm[1][0]:>6}              {cm[1][1]:>6}")

    importances = pd.Series(best_model.feature_importances_, index=X_train.columns)
    top_features = importances.sort_values(ascending=False).head(10)
    print("\nTop 10 most important features:")
    for feat, score in top_features.items():
        print(f"  {feat:<30} {score:.4f}")

    joblib.dump(best_model, MODELS_DIR / "xgboost.joblib")

    metrics_record = {
        "model": "xgboost",
        "best_config": {**best_cfg, "trees_used": int(best_trees)},
        "validation_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "top_features": top_features.to_dict(),
    }
    with open(MODELS_DIR / "xgboost_metrics.json", "w") as f:
        json.dump(metrics_record, f, indent=2)

    print(f"\nSaved model -> {MODELS_DIR / 'xgboost.joblib'}")
    print(f"Saved metrics -> {MODELS_DIR / 'xgboost_metrics.json'}")

    target = 0.90
    status = "MEETS" if test_metrics["f1"] >= target else "BELOW"
    print(f"\nO3 target check: F1 > {target} on test set -> "
          f"{test_metrics['f1']:.4f} ({status} target)")

    # Side-by-side comparison with Random Forest, if it's already been run.
    rf_path = MODELS_DIR / "random_forest_metrics.json"
    if rf_path.exists():
        with open(rf_path) as f:
            rf = json.load(f)
        print("\n--- Comparison so far (test set) ---")
        print(f"{'model':<15} {'precision':>10} {'recall':>10} {'f1':>10} {'auc_roc':>10}")
        rf_m = rf["test_metrics"]
        print(f"{'random_forest':<15} {rf_m['precision']:>10.4f} {rf_m['recall']:>10.4f} "
              f"{rf_m['f1']:>10.4f} {rf_m['auc_roc']:>10.4f}")
        print(f"{'xgboost':<15} {test_metrics['precision']:>10.4f} {test_metrics['recall']:>10.4f} "
              f"{test_metrics['f1']:>10.4f} {test_metrics['auc_roc']:>10.4f}")


if __name__ == "__main__":
    main()
