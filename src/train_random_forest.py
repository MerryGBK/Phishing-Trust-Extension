"""
train_random_forest.py
-----------------------
Trains and evaluates the first of the three classifiers required by
Objective O3: a Random Forest ensemble.

WHY RANDOM FOREST FIRST
------------------------
It's the right baseline to start with, not because it's simplest to code,
but methodologically: it needs no feature scaling, handles the mix of
numeric and one-hot columns from preprocess.py natively, trains in
seconds even on 7,000 rows, and gives you feature_importances_ "for free"
- a first look at which features matter before you do the heavier SHAP
analysis later. If Random Forest already scores well, that tells you the
problem is largely solvable with tree-based splits on your engineered
features - useful context when you interpret XGBoost and the neural
network afterwards.

METHODOLOGY NOTE (put this in your report - it demonstrates you understand
train/val/test discipline, not just "ran a model"):
    - Several hyperparameter configurations are compared using the
      VALIDATION set only.
    - The best configuration is then evaluated EXACTLY ONCE on the TEST
      set, which nothing above this point has touched.
    - This avoids the common mistake of "tuning on the test set", which
      quietly leaks test information into your model choices and makes
      your reported performance look better than it would be on truly
      unseen data.

USAGE
-----
    python src/train_random_forest.py

Reads:  data/processed/train.csv, val.csv, test.csv
Writes: models/random_forest.joblib
        models/random_forest_metrics.json
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix,
)

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Candidate configurations to compare on the validation set.
# n_estimators: number of trees - more trees = more stable predictions but
#   slower to train; 300 is a common, solid default for tabular data this size.
# max_depth: caps how deep each tree can grow. None (unlimited) risks
#   overfitting - trees that perfectly memorise training rows. Limiting
#   depth forces the model to learn general patterns instead.
# min_samples_leaf: minimum rows required in a leaf node - another
#   overfitting guard, higher values = smoother, less memorised decisions.
CANDIDATE_CONFIGS = [
    {"name": "shallow",  "n_estimators": 200, "max_depth": 8,    "min_samples_leaf": 5},
    {"name": "medium",   "n_estimators": 300, "max_depth": 16,   "min_samples_leaf": 2},
    {"name": "deep",     "n_estimators": 300, "max_depth": None, "min_samples_leaf": 1},
]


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

    print("\nComparing hyperparameter configurations on the VALIDATION set:")
    print(f"{'config':<10} {'precision':>10} {'recall':>10} {'f1':>10} {'auc_roc':>10}")

    results = []
    for cfg in CANDIDATE_CONFIGS:
        model = RandomForestClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        val_metrics = evaluate(model, X_val, y_val)
        results.append((cfg, model, val_metrics))
        print(f"{cfg['name']:<10} {val_metrics['precision']:>10.4f} "
              f"{val_metrics['recall']:>10.4f} {val_metrics['f1']:>10.4f} "
              f"{val_metrics['auc_roc']:>10.4f}")

    # Select the configuration with the best validation F1 score.
    # F1 (not accuracy) is the right selection metric here because it
    # balances precision and recall - relevant since a phishing detector
    # that misses real threats (low recall) or wrongly flags legitimate
    # sites (low precision) is equally bad in different ways.
    best_cfg, best_model, best_val_metrics = max(results, key=lambda r: r[2]["f1"])
    print(f"\nBest configuration by validation F1: '{best_cfg['name']}' "
          f"(F1={best_val_metrics['f1']:.4f})")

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

    joblib.dump(best_model, MODELS_DIR / "random_forest.joblib")

    metrics_record = {
        "model": "random_forest",
        "best_config": best_cfg,
        "validation_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "top_features": top_features.to_dict(),
    }
    with open(MODELS_DIR / "random_forest_metrics.json", "w") as f:
        json.dump(metrics_record, f, indent=2)

    print(f"\nSaved model -> {MODELS_DIR / 'random_forest.joblib'}")
    print(f"Saved metrics -> {MODELS_DIR / 'random_forest_metrics.json'}")

    target = 0.90
    status = "MEETS" if test_metrics["f1"] >= target else "BELOW"
    print(f"\nO3 target check: F1 > {target} on test set -> "
          f"{test_metrics['f1']:.4f} ({status} target)")


if __name__ == "__main__":
    main()
