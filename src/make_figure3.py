"""Saves a SHAP waterfall plot for one URL, using the same steps as inference.py.
Run from the project root:
    python3 src/make_figure3.py https://lksdtq-zucw-lg6l6-906-bit.pages.dev/
Writes models/shap_example_phishing_new.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

import inference
from preprocess import engineer_features, apply_preprocessor

url = sys.argv[1] if len(sys.argv) > 1 else "https://lksdtq-zucw-lg6l6-906-bit.pages.dev/"
inference._load_artifacts()
row = inference._build_feature_row(url)
X = apply_preprocessor(engineer_features(row), inference._fitted_preprocessor)
X = X.reindex(columns=inference._feature_columns, fill_value=0)
X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

values = inference._explainer(X)
plt.figure(figsize=(10, 6))
shap.plots.waterfall(values[0], show=False)
plt.title("Example: correctly-flagged phishing URL")
plt.tight_layout()
out = Path(__file__).resolve().parent.parent / "models" / "shap_example_phishing_new.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print("Saved ->", out)
print("Row values:", X.iloc[0][X.iloc[0] != 0].to_dict())
