"""
measure_latency.py
------------------
Measures how long the running backend takes to answer /analyze, to test
the project's real-time target of a response within about 2 seconds
(Section 4.1).

Start the backend first in another terminal:
    python3 -m uvicorn src.api:app --port 8000
Then run:
    python3 src/measure_latency.py

It sends 30 requests (30 different, well-known legitimate websites, so no
suspicious hosts are contacted) one after another and records the time of
each full request, including WHOIS, SSL and any threat-intelligence calls
the backend makes. A second pass repeats the same URLs, which shows the
effect of any caching. Results are written to models/latency_results.json.
"""
import json
import statistics
import time
from pathlib import Path

import requests

API = "http://127.0.0.1:8000/analyze"
ROOT = Path(__file__).resolve().parent.parent

URLS = [
    "https://www.bbc.co.uk", "https://www.gov.uk", "https://www.wikipedia.org", "https://www.github.com",
    "https://www.uwtsd.ac.uk", "https://www.nhs.uk", "https://www.amazon.co.uk", "https://www.python.org",
    "https://www.mozilla.org", "https://www.theguardian.com", "https://www.microsoft.com", "https://www.apple.com",
    "https://www.ox.ac.uk", "https://www.cam.ac.uk", "https://www.w3.org", "https://www.ieee.org",
    "https://www.acm.org", "https://www.nature.com", "https://www.reuters.com", "https://www.bbc.com",
    "https://www.metoffice.gov.uk", "https://www.tesco.com", "https://www.ebay.co.uk", "https://www.stackoverflow.com",
    "https://www.linkedin.com", "https://www.youtube.com", "https://www.cardiff.ac.uk", "https://www.swansea.ac.uk",
    "https://www.ncsc.gov.uk", "https://www.which.co.uk",
]


def pct(values, p):
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def run_pass(label):
    times, ti_available, errors = [], 0, 0
    for url in URLS:
        t0 = time.perf_counter()
        try:
            r = requests.post(API, json={"url": url}, timeout=60)
            dt = time.perf_counter() - t0
            r.raise_for_status()
            body = r.json()
            ti = body.get("threat_intelligence") or {}
            if ti.get("sources_available", 0) > 0:
                ti_available += 1
            times.append(dt)
            print(f"  {label}  {dt:6.2f} s  {url}")
        except Exception as e:
            errors += 1
            print(f"  {label}  ERROR  {url}: {e}")
    summary = {
        "requests": len(URLS), "errors": errors,
        "mean_s": round(statistics.mean(times), 3), "median_s": round(statistics.median(times), 3),
        "p95_s": round(pct(times, 95), 3), "max_s": round(max(times), 3), "min_s": round(min(times), 3),
        "within_2s": sum(t <= 2.0 for t in times),
        "responses_with_threat_intel": ti_available,
        "per_request_s": [round(t, 3) for t in times],
    }
    return summary


def main():
    try:
        requests.get(API.replace("/analyze", "/health"), timeout=5).raise_for_status()
    except Exception:
        raise SystemExit("The backend is not running. Start it with: python3 -m uvicorn src.api:app --port 8000")
    print("First pass (no cache):")
    first = run_pass("pass 1")
    print("Second pass (same URLs):")
    second = run_pass("pass 2")
    out = {"first_pass": first, "second_pass": second,
           "note": "End-to-end /analyze time measured from the client on the developer's laptop."}
    (ROOT / "models" / "latency_results.json").write_text(json.dumps(out, indent=2))
    for name, s in (("First pass", first), ("Second pass", second)):
        print(f"\n{name}: mean {s['mean_s']} s, median {s['median_s']} s, 95th percentile {s['p95_s']} s, "
              f"max {s['max_s']} s, {s['within_2s']}/{s['requests']} within 2 s, errors {s['errors']}")


if __name__ == "__main__":
    main()
