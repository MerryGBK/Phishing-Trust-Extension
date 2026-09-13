"""
build_dataset.py
-----------------
Combines the two raw sources into one labelled, feature-engineered CSV
ready for model training (Section 2.3 of your proposal / Architecture
Overview 3.3).

Steps:
    1. Load PhishTank CSV        -> label = 1 (phishing)
    2. Load Tranco top-N domains -> label = 0 (legitimate)
    3. Balance the two classes (equal counts, to avoid the model just
       learning "predict the majority class")
    4. Run feature_extraction.py over every URL
    5. Save to data/processed/dataset.csv

USAGE
-----
    python src/download_data.py          # once, to populate data/raw/
    python src/build_dataset.py --n 5000 --offline   # fast first pass
    python src/build_dataset.py --n 5000              # full pass with WHOIS/SSL

--offline skips the slow WHOIS/SSL network calls so you can check the
pipeline works end-to-end in seconds before committing to a slow run.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_extraction import extract_all_features

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_phishing_urls(n: int) -> pd.DataFrame:
    path = RAW_DIR / "phishtank_online_valid.csv"
    if not path.exists():
        sys.exit(f"Missing {path} - run 'python src/download_data.py' first.")
    df = pd.read_csv(path, usecols=["url"])
    df = df.rename(columns={"url": "url"})
    df["label"] = 1
    return df.sample(n=min(n, len(df)), random_state=42).reset_index(drop=True)


def load_legitimate_urls(n: int) -> pd.DataFrame:
    path = RAW_DIR / "tranco_top-1m.csv"
    if not path.exists():
        sys.exit(f"Missing {path} - run 'python src/download_data.py' first.")
    # Tranco format: rank,domain (no header)
    df = pd.read_csv(path, names=["rank", "domain"])
    df["url"] = "https://" + df["domain"]
    df["label"] = 0
    return df.sample(n=min(n, len(df)), random_state=42).reset_index(drop=True)[["url", "label"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5000,
                         help="Number of URLs PER CLASS (total dataset = 2*n)")
    parser.add_argument("--offline", action="store_true",
                         help="Skip WHOIS/SSL network lookups for a fast dry run")
    args = parser.parse_args()

    print(f"Loading {args.n} phishing URLs from PhishTank ...")
    phishing = load_phishing_urls(args.n)
    print(f"Loading {args.n} legitimate URLs from Tranco ...")
    legit = load_legitimate_urls(args.n)

    combined = pd.concat([phishing, legit], ignore_index=True)
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    print(f"\nCombined dataset: {len(combined)} rows "
          f"({combined['label'].sum()} phishing / {(combined['label'] == 0).sum()} legitimate)")

    print(f"\nExtracting features (network lookups {'OFF' if args.offline else 'ON'}) ...")
    records = []
    for url in tqdm(combined["url"], desc="Feature extraction"):
        try:
            feats = extract_all_features(url, do_network_lookups=not args.offline)
        except Exception as e:
            feats = {"error": str(e)}
        records.append(feats)

    features_df = pd.DataFrame(records)
    final_df = pd.concat([combined.reset_index(drop=True), features_df], axis=1)

    out_path = PROCESSED_DIR / "dataset.csv"
    final_df.to_csv(out_path, index=False)
    print(f"\nSaved {len(final_df)} rows x {len(final_df.columns)} columns -> {out_path}")
    print("\nClass balance:")
    print(final_df["label"].value_counts())
    if not args.offline:
        missing_age = final_df["domain_age_days"].isna().sum()
        missing_ssl = (final_df["has_valid_ssl"] == 0).sum()
        print(f"\nWHOIS lookups with no result: {missing_age}/{len(final_df)} "
              f"({missing_age/len(final_df)*100:.1f}%) - expected, document in Section 2.5")
        print(f"SSL handshakes that failed: {missing_ssl}/{len(final_df)} "
              f"({missing_ssl/len(final_df)*100:.1f}%)")


if __name__ == "__main__":
    main()
