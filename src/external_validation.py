"""
external_validation.py
----------------------
Tests the deployed XGBoost model on URLs that played no part in building
the training dataset, to check whether it generalises beyond the
PhishTank/Tranco construction it was trained on.

Sources (none of them used to build data/processed/dataset.csv):
  - Phishing: the OpenPhish community feed (a different phishing source
    from PhishTank), plus, if supplied, a fresh PhishTank download
    filtered to URLs submitted AFTER the training snapshot was taken.
  - Legitimate: the Majestic Million list (a different popularity list
    from Tranco), excluding every domain already in the training data.

Any URL or domain that appears in the training dataset is removed first.
Only the ML model is scored here (no threat-intelligence APIs), so the
result measures the classifier itself.

Usage (needs internet, WHOIS and SSL lookups, so run it on your own machine):
    python src/external_validation.py --n 300
    python src/external_validation.py --n 300 --phishtank-new data/raw/phishtank_new.csv

Writes models/external_validation_results.json.
"""
import argparse
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import tldextract

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import inference  # noqa: E402
from preprocess import engineer_features, apply_preprocessor  # noqa: E402

OPENPHISH_URL = "https://openphish.com/feed.txt"
MAJESTIC_URL = "https://downloads.majestic.com/majestic_million.csv"
TRAINING_SNAPSHOT = "2026-09-09"  # submission date of the newest row in the training PhishTank file


def registered_domain(url: str) -> str:
    ext = tldextract.extract(url)
    return f"{ext.domain}.{ext.suffix}".lower() if ext.suffix else ext.domain.lower()


def training_exclusions():
    df = pd.read_csv(ROOT / "data" / "processed" / "dataset.csv", usecols=["url"])
    urls = set(df["url"].str.lower())
    domains = {registered_domain(u) for u in df["url"]}
    return urls, domains


def load_phishing(n, seen_urls, seen_domains, phishtank_new=None, rng=None):
    frames = []
    feed = requests.get(OPENPHISH_URL, timeout=30).text.split()
    frames.append(pd.DataFrame({"url": feed, "source": "OpenPhish"}))
    if phishtank_new:
        pt = pd.read_csv(phishtank_new)
        pt = pt[pt["submission_time"] > TRAINING_SNAPSHOT]
        frames.append(pd.DataFrame({"url": pt["url"], "source": "PhishTank (after training snapshot)"}))
    df = pd.concat(frames, ignore_index=True).drop_duplicates("url")
    df = df[~df["url"].str.lower().isin(seen_urls)]
    df = df[~df["url"].map(registered_domain).isin(seen_domains)]
    return df.sample(n=min(n, len(df)), random_state=7)


def load_legitimate(n, seen_domains, rng):
    raw = requests.get(MAJESTIC_URL, timeout=120).content
    mm = pd.read_csv(io.BytesIO(raw), usecols=["Domain"])
    mm = mm[~mm["Domain"].str.lower().isin(seen_domains)]
    sample = mm.sample(n=min(n, len(mm)), random_state=7)["Domain"].tolist()
    # Same subdomain mix as build_dataset.py, so the comparison with the
    # main test set is like for like.
    roll = rng.rand(len(sample))
    subs = rng.choice(["mail", "shop", "blog", "support", "m", "news", "app"], size=len(sample))
    urls = []
    for i, dom in enumerate(sample):
        if roll[i] < 0.55:
            urls.append(f"https://www.{dom}")
        elif roll[i] < 0.65:
            urls.append(f"https://{subs[i]}.{dom}")
        else:
            urls.append(f"https://{dom}")
    return pd.DataFrame({"url": urls, "source": "Majestic Million"})


def ml_probability(url):
    row = inference._build_feature_row(url)
    X = apply_preprocessor(engineer_features(row), inference._fitted_preprocessor)
    X = X.reindex(columns=inference._feature_columns, fill_value=0)
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    return float(inference._model.predict_proba(X)[0, 1])


def metrics(y, p, threshold=0.5):
    y = np.asarray(y); pred = (np.asarray(p) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"n": int(len(y)), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "false_positive_rate": round(fp / (fp + tn), 4) if fp + tn else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="URLs per class")
    ap.add_argument("--phishtank-new", default=None, help="optional fresh PhishTank CSV")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    rng = np.random.RandomState(7)
    seen_urls, seen_domains = training_exclusions()
    phish = load_phishing(args.n, seen_urls, seen_domains, args.phishtank_new, rng).assign(label=1)
    legit = load_legitimate(args.n, seen_domains, rng).assign(label=0)
    data = pd.concat([phish, legit], ignore_index=True)
    print(f"Scoring {len(phish)} phishing and {len(legit)} legitimate URLs...")

    inference._load_artifacts()  # load once, before the worker threads start
    probs, failed, first_error = {}, 0, None
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(ml_probability, u): u for u in data["url"]}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                probs[futs[f]] = f.result()
            except Exception as e:
                failed += 1
                first_error = first_error or f"{futs[f]}: {e!r}"
            if k % 50 == 0:
                print(f"  {k}/{len(data)}")
    data["p"] = data["url"].map(probs)
    data = data.dropna(subset=["p"])

    out = {"overall": metrics(data["label"], data["p"]),
           "by_source": {s: metrics(g["label"], g["p"]) for s, g in data.groupby("source")},
           "failed_lookups": failed,
           "first_error": first_error,
           "note": "ML model only; URLs and domains present in the training dataset were excluded."}
    (ROOT / "models" / "external_validation_results.json").write_text(json.dumps(out, indent=2))
    data.to_csv(ROOT / "data" / "processed" / "external_validation_scored.csv", index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
