"""
train_neural_network.py
------------------------
Trains and evaluates the third classifier required by Objective O3: a
shallow feedforward neural network (TensorFlow/Keras), as specified in
Section 2.3 of the proposal.

WHY THIS MODEL BEHAVES DIFFERENTLY FROM THE OTHER TWO
--------------------------------------------------------
Random Forest and XGBoost both split on raw feature values directly and
don't care about their scale (a tree can split on "domain_age_days > 30"
whether domain_age_days ranges 0-10 or 0-10,000). A neural network is
different: it learns by gradient descent, multiplying inputs by weights
and adjusting them - a feature ranging into the thousands (domain_age_days)
would dominate a feature ranging 0/1 (has_https) purely because of scale,
not because it's more informative. This is why STANDARDISATION (below) is
required here specifically, and wasn't needed for the previous two models.

STANDARDISATION
----------------
Every numeric column is rescaled to mean 0, standard deviation 1, using
StandardScaler FIT ON THE TRAINING SET ONLY, then applied unchanged to
val/test (and later, in the backend, to a single live URL). Fitting the
scaler on train+val+test together would leak information about the test
set's distribution into training - the same leakage principle as
preprocess.py's category encoding.

ARCHITECTURE
------------
Kept deliberately "shallow", matching the proposal's own wording -
this dataset (7,000 training rows, ~40 engineered features) doesn't need
or benefit from a deep network; a large model would simply memorise the
training set. Dropout layers randomly disable a fraction of neurons
during training as a regularisation technique - it forces the network to
not rely too heavily on any single feature pathway, similar in spirit to
Random Forest's per-tree feature randomness.

EARLY STOPPING
---------------
Same principle as XGBoost's early stopping: training halts once the
VALIDATION loss stops improving for a set number of epochs, and the best-
performing weights (not the last ones) are restored - preventing the
network from over-training on the training set.

METHODOLOGY NOTE (same discipline as the other two scripts):
    A few architectures are compared on the VALIDATION set. The winner is
    evaluated exactly once on the untouched TEST set.

USAGE
-----
    python src/train_neural_network.py

Reads:  data/processed/train.csv, val.csv, test.csv
Writes: models/neural_network.keras
        models/nn_scaler.joblib
        models/neural_network_metrics.json
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix,
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

tf.random.set_seed(42)

# Each config: hidden layer sizes (a "shallow" stack - 1-2 hidden layers)
# and a dropout rate. More units / more layers = more capacity to overfit
# on a dataset this size, which is exactly why these stay small.
CANDIDATE_CONFIGS = [
    {"name": "small",  "hidden_layers": [32],      "dropout": 0.2},
    {"name": "medium",  "hidden_layers": [64, 32],  "dropout": 0.3},
    {"name": "wider",   "hidden_layers": [128, 64], "dropout": 0.4},
]

EPOCHS_CAP = 100
EARLY_STOPPING_PATIENCE = 10


def load_split(name: str):
    df = pd.read_csv(PROCESSED_DIR / f"{name}.csv")
    y = df["label"].values
    X = df.drop(columns=["label"])
    return X, y


def build_model(input_dim: int, hidden_layers, dropout: float) -> keras.Model:
    model = keras.Sequential(name="phishing_trust_nn")
    model.add(layers.Input(shape=(input_dim,)))
    for units in hidden_layers:
        model.add(layers.Dense(units, activation="relu"))
        model.add(layers.Dropout(dropout))
    model.add(layers.Dense(1, activation="sigmoid"))
    # clipnorm caps how large a single gradient update can be. Without it,
    # an unlucky combination of weight initialisation + a confidently wrong
    # early prediction can produce a huge gradient, which produces a huge
    # weight update, which produces an even huger gradient next step - a
    # runaway feedback loop ("exploding gradients") that turns the loss
    # into NaN within a few batches and never recovers. This is a standard,
    # citable safeguard (Pascanu et al., 2013) for exactly this failure mode.
    optimizer = keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"])
    return model


def evaluate(model, X, y):
    """Returns None (instead of raising) if the model's predictions contain
    NaN - which happens if training diverged for this particular config.
    Returning None lets the comparison loop skip this config and continue,
    rather than crashing the whole script over one bad configuration."""
    probs = model.predict(X, verbose=0).flatten()
    if np.isnan(probs).any():
        return None
    preds = (probs >= 0.5).astype(int)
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

    print("\nStandardising features (fit on TRAIN only) ...")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # Defensive check: even with the outlier clipping now done in
    # preprocess.py, this guards against any future extreme value slipping
    # through and silently causing the training divergence this project
    # hit empirically. Values are clipped rather than dropped, since
    # dropping rows here would misalign X and y.
    for arr_name, arr in [("train", X_train_s), ("val", X_val_s), ("test", X_test_s)]:
        n_bad = (~np.isfinite(arr)).sum()
        if n_bad:
            print(f"  [warning] {n_bad} non-finite value(s) found in {arr_name} after scaling - clipping to +/-10")
    X_train_s = np.nan_to_num(X_train_s, nan=0.0, posinf=10.0, neginf=-10.0)
    X_val_s = np.nan_to_num(X_val_s, nan=0.0, posinf=10.0, neginf=-10.0)
    X_test_s = np.nan_to_num(X_test_s, nan=0.0, posinf=10.0, neginf=-10.0)

    print("\nComparing architectures on the VALIDATION set")
    print("(each trained with early stopping - watch how many epochs each actually uses):")
    print(f"{'config':<10} {'epochs used':>12} {'precision':>10} {'recall':>10} {'f1':>10} {'auc_roc':>10}")

    results = []
    for cfg in CANDIDATE_CONFIGS:
        model = build_model(X_train_s.shape[1], cfg["hidden_layers"], cfg["dropout"])
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True
        )
        terminate_on_nan = keras.callbacks.TerminateOnNaN()
        history = model.fit(
            X_train_s, y_train,
            validation_data=(X_val_s, y_val),
            epochs=EPOCHS_CAP,
            batch_size=32,
            callbacks=[early_stop, terminate_on_nan],
            verbose=0,
        )
        epochs_used = len(history.history["loss"])
        val_metrics = evaluate(model, X_val_s, y_val)
        if val_metrics is None:
            print(f"{cfg['name']:<10} {epochs_used:>12}   training diverged (NaN loss) - skipped")
            continue
        results.append((cfg, model, val_metrics, epochs_used))
        print(f"{cfg['name']:<10} {epochs_used:>12} {val_metrics['precision']:>10.4f} "
              f"{val_metrics['recall']:>10.4f} {val_metrics['f1']:>10.4f} "
              f"{val_metrics['auc_roc']:>10.4f}")

    if not results:
        sys_exit_msg = ("All configurations diverged - this is unusual. "
                         "Check for extreme/unbounded values in the engineered "
                         "features (e.g. ssl_validity_days) before re-running.")
        raise SystemExit(sys_exit_msg)

    best_cfg, best_model, best_val_metrics, best_epochs = max(results, key=lambda r: r[2]["f1"])
    print(f"\nBest configuration by validation F1: '{best_cfg['name']}' "
          f"(F1={best_val_metrics['f1']:.4f}, trained for {best_epochs} epochs)")

    print("\nFinal, one-time evaluation on the held-out TEST set:")
    test_metrics = evaluate(best_model, X_test_s, y_test)
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    probs_test = best_model.predict(X_test_s, verbose=0).flatten()
    preds_test = (probs_test >= 0.5).astype(int)
    print("\nClassification report (test set):")
    print(classification_report(y_test, preds_test, target_names=["legitimate", "phishing"]))

    cm = confusion_matrix(y_test, preds_test)
    print("Confusion matrix (test set) - rows=actual, cols=predicted:")
    print(f"                 predicted legit   predicted phishing")
    print(f"  actual legit        {cm[0][0]:>6}              {cm[0][1]:>6}")
    print(f"  actual phishing     {cm[1][0]:>6}              {cm[1][1]:>6}")

    best_model.save(MODELS_DIR / "neural_network.keras")
    joblib.dump(scaler, MODELS_DIR / "nn_scaler.joblib")

    metrics_record = {
        "model": "neural_network",
        "best_config": {**best_cfg, "epochs_used": int(best_epochs)},
        "validation_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }
    with open(MODELS_DIR / "neural_network_metrics.json", "w") as f:
        json.dump(metrics_record, f, indent=2)

    print(f"\nSaved model -> {MODELS_DIR / 'neural_network.keras'}")
    print(f"Saved scaler -> {MODELS_DIR / 'nn_scaler.joblib'}")
    print(f"Saved metrics -> {MODELS_DIR / 'neural_network_metrics.json'}")

    target = 0.90
    status = "MEETS" if test_metrics["f1"] >= target else "BELOW"
    print(f"\nO3 target check: F1 > {target} on test set -> "
          f"{test_metrics['f1']:.4f} ({status} target)")

    print("\n--- Full comparison across all three models (test set) ---")
    print(f"{'model':<15} {'precision':>10} {'recall':>10} {'f1':>10} {'auc_roc':>10}")
    all_rows = [("neural_network", test_metrics)]
    for name, fname in [("random_forest", "random_forest_metrics.json"),
                         ("xgboost", "xgboost_metrics.json")]:
        path = MODELS_DIR / fname
        if path.exists():
            with open(path) as f:
                all_rows.append((name, json.load(f)["test_metrics"]))
    for name, m in sorted(all_rows, key=lambda r: -r[1]["f1"]):
        print(f"{name:<15} {m['precision']:>10.4f} {m['recall']:>10.4f} "
              f"{m['f1']:>10.4f} {m['auc_roc']:>10.4f}")


if __name__ == "__main__":
    main()
