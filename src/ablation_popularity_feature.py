"""
ablation_popularity_feature.py
---------------------------------
Diagnostic script, not part of the main pipeline. Tests a specific
hypothesis raised BEFORE domain_popularity_rank was added (see its
docstring in feature_extraction.py): because legitimate training URLs
are themselves sampled from the same Tranco list used to compute this
feature, the model may be learning "is this URL absent from Tranco?" as
a near-tautological shortcut rather than a genuinely generalisable
phishing signal - which would explain suspiciously high test-set scores
(F1 > 0.997, only 3-4 errors out of 1500) that no result in the
Literature Review comes close to.

This re-trains XGBoost on the EXACT SAME already-preprocessed
train/val/test splits, with domain_popularity_rank removed, using the
same methodology (validation-set config comparison, one-time test
evaluation) as train_xgboost.py - just skip re-running the slow full
pipeline (build_dataset.py, preprocess.py) since the splits already
exist on disk.

USAGE
-----
    python src/ablation_popularity_feature.py

Reads:  data/processed/train.csv, val.csv, test.csv (already built)
Writes: models/ablation_no_popularity_metrics.json
        Prints a side-by-side comparison with the WITH-popularity result
        already saved in models/xgboost_metrics.json
"""

import json
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

DROP_COLUMN = "domain_popularity_rank"


def load_split(name: str, drop_col: str):
    df = pd.read_csv(PROCESSED_DIR / f"{name}.csv")
    y = df["label"]
    X = df.drop(columns=["label", drop_col])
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
    print(f"Loading train/val/test splits, dropping '{DROP_COLUMN}' ...")
    X_train, y_train = load_split("train", DROP_COLUMN)
    X_val, y_val = load_split("val", DROP_COLUMN)
    X_test, y_test = load_split("test", DROP_COLUMN)
    print(f"  train: {len(X_train)}  val: {len(X_val)}  test: {len(X_test)}  "
          f"({X_train.shape[1]} features, was {X_train.shape[1]+1} with the column)")

    # Same aggressive config that won for the WITH-popularity model, for
    # a fair like-for-like comparison rather than re-searching hyperparameters.
    model = XGBClassifier(
        n_estimators=500, max_depth=7, learning_rate=0.20,
        subsample=1.0, colsample_bytree=1.0,
        eval_metric="logloss", early_stopping_rounds=20,
        random_state=42, n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    test_metrics = evaluate(model, X_test, y_test)
    print(f"\nWITHOUT {DROP_COLUMN} - test set results:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    importances = pd.Series(model.feature_importances_, index=X_train.columns)
    top_features = importances.sort_values(ascending=False).head(10)
    print(f"\nTop 10 features WITHOUT {DROP_COLUMN}:")
    for feat, score in top_features.items():
        print(f"  {feat:<30} {score:.4f}")

    with open(MODELS_DIR / "ablation_no_popularity_metrics.json", "w") as f:
        json.dump({"test_metrics": test_metrics, "top_features": top_features.to_dict()}, f, indent=2)

    with_pop_path = MODELS_DIR / "xgboost_metrics.json"
    if with_pop_path.exists():
        with open(with_pop_path) as f:
            with_pop = json.load(f)["test_metrics"]
        print(f"\n{'metric':<12} {'WITH popularity':>16} {'WITHOUT popularity':>19} {'gap':>10}")
        for k in ["precision", "recall", "f1", "auc_roc"]:
            gap = with_pop[k] - test_metrics[k]
            print(f"{k:<12} {with_pop[k]:>16.4f} {test_metrics[k]:>19.4f} {gap:>+10.4f}")
        print(f"\nSaved -> {MODELS_DIR / 'ablation_no_popularity_metrics.json'}")

        if with_pop["f1"] - test_metrics["f1"] > 0.02:
            print("\nInterpretation: removing domain_popularity_rank causes a real drop in "
                  "measured performance. This is consistent with the construction-bias "
                  "hypothesis - the WITH-popularity scores are likely inflated by the "
                  "dataset's construction rather than reflecting genuinely stronger "
                  "phishing detection. Recommend reporting BOTH results in the "
                  "dissertation and discussing this explicitly as a limitation/finding.")
        else:
            print("\nInterpretation: little change without the feature. Its earlier "
                  "dominance in feature importance may still be a construction artefact "
                  "even if removing it doesn't hurt performance much - other features "
                  "are likely compensating. Still worth discussing in the Discussion chapter.")


if __name__ == "__main__":
    main()
