"""
download_data.py
-----------------
Downloads the two raw source files needed to build the labelled dataset:

1. PhishTank  -> confirmed PHISHING URLs (community-verified, free, no login
   required for the basic CSV feed).
   Source: http://data.phishtank.com/data/online-valid.csv
   Cited in the literature review as the dataset source used by several
   benchmarked studies (e.g. Vrbancic et al., 2020; Zaimi et al., 2024).

2. Tranco     -> a ranked list of LEGITIMATE, popular domains, used as the
   negative (benign) class.
   Tranco was deliberately chosen over the old "Alexa Top 1M" list because
   Alexa was discontinued in 2022 and its rankings were shown to be
   manipulable. Tranco (Le Pochat et al., 2019, NDSS) was built specifically
   to fix this and produces a citable, versioned "List ID" for every
   download - which you should record for your Methodology chapter, e.g.:
   "Tranco list ID: <ID>, retrieved <date>, available at https://tranco-list.eu/list/<ID>"

USAGE
-----
Run this file directly from the project root on YOUR OWN machine (it needs
real internet access - it will not work inside a sandboxed environment):

    python src/download_data.py

It writes two files into data/raw/:
    data/raw/phishtank_online_valid.csv
    data/raw/tranco_top-1m.csv

If the automatic Tranco download fails (their download links rotate), just
download it manually - see the printed instructions below.
"""

import sys
import zipfile
import io
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

PHISHTANK_URL = "http://data.phishtank.com/data/online-valid.csv"
TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"


def download_phishtank():
    out_path = RAW_DIR / "phishtank_online_valid.csv"
    print(f"[1/2] Downloading PhishTank verified phishing URLs -> {out_path}")
    try:
        resp = requests.get(PHISHTANK_URL, timeout=30, headers={"User-Agent": "phishing-trust-extension/1.0"})
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        print(f"      Done: {out_path.stat().st_size / 1024:.1f} KB")
    except Exception as e:
        print(f"      Automatic download failed: {e}")
        print("      Manual fallback:")
        print("        1. Go to https://www.phishtank.com/developer_info.php")
        print("        2. Download the 'online-valid.csv' feed")
        print(f"        3. Save it to {out_path}")


def download_tranco():
    out_path = RAW_DIR / "tranco_top-1m.csv"
    print(f"[2/2] Downloading Tranco top-1M legitimate domain list -> {out_path}")
    try:
        resp = requests.get(TRANCO_URL, timeout=30, headers={"User-Agent": "phishing-trust-extension/1.0"})
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            name = zf.namelist()[0]
            with zf.open(name) as f:
                out_path.write_bytes(f.read())
        print(f"      Done: {out_path.stat().st_size / 1024:.1f} KB")
    except Exception as e:
        print(f"      Automatic download failed: {e}")
        print("      Manual fallback (recommended - gives you a citable List ID):")
        print("        1. Go to https://tranco-list.eu/")
        print("        2. Click 'List creation' -> generate/download a fresh Top 1M list")
        print("        3. Note the List ID shown on the page (cite it in your dissertation)")
        print(f"        4. Save the CSV to {out_path}")


if __name__ == "__main__":
    print("Downloading raw data sources into data/raw/ ...\n")
    download_phishtank()
    print()
    download_tranco()
    print("\nDone. Next step: python src/build_dataset.py")
