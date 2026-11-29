"""Recomputes the Section 5.9 figures from the saved scored URLs, without any network access.
Usage: python src/recompute_external_metrics.py"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "processed" / "external_validation_scored.csv")
pred = (df["p"] >= 0.5).astype(int)
y = df["label"]
tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
precision = tp / (tp + fp); recall = tp / (tp + fn)
print(f"n={len(df)}  phishing={int(y.sum())}  legitimate={int((y == 0).sum())}")
print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
print(f"precision={precision:.4f} recall={recall:.4f} f1={2*precision*recall/(precision+recall):.4f} "
      f"false_positive_rate={fp/(fp+tn):.4f}")
