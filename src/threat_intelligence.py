"""
threat_intelligence.py
------------------------
The second analytical layer described in Architecture Overview v2,
Section 3.2 ("Threat Intelligence Aggregation Module") and required by
Objective O2 ("completing integration with Google Safe Browsing,
VirusTotal, and PhishTank APIs"). Queries three independent, external
reputation services for a given URL and combines their verdicts into a
single 0-1 threat-intelligence score, which risk_scoring.py then blends
with the ML model's own prediction.

WHY THREE SOURCES, QUERIED IN PARALLEL
------------------------------------------
No single blacklist is complete or fast enough on its own - Oest et al.
(already in the Literature Review) found phishing sites remain
operational for a median of eleven hours before blacklist inclusion.
Aggregating three independent sources compensates for any one source's
blind spots. They are queried CONCURRENTLY (via ThreadPoolExecutor, not
one after another) specifically because the proposal's Architecture
Overview commits to a ~2-second total response time - three sequential
API calls at ~1-2s each would blow that budget on their own, before the
ML/SHAP work even starts.

WHY EACH FAILS GRACEFULLY, NOT LOUDLY
------------------------------------------
Every one of these three calls can legitimately fail in normal operation
- a missing/unset API key (this module is meant to work even before a
developer has signed up for keys), a free-tier rate limit, a network
timeout, or the source simply never having seen this URL before. None of
these are bugs; they are the expected reality of depending on free,
third-party services. Each check function therefore returns an
"available" flag alongside its verdict, and the aggregation step below
only combines the sources that actually answered - never crashing the
whole trust assessment because one of three external services was
slow or unreachable.

API KEYS
--------
Read from environment variables (via a local .env file, never
committed - see .env.example and .gitignore) so the real keys never
reach a public GitHub repository, consistent with the Ethical/Legal/Risk
section of the proposal ("API keys will be kept private and not
committed to any public repository"):
    GOOGLE_SAFE_BROWSING_API_KEY
    VIRUSTOTAL_API_KEY
    PHISHTANK_APP_KEY (optional - PhishTank's basic check works without one)

If a key is missing, that source is simply skipped (available=False) -
the system still works end-to-end on the other sources plus the ML
model, degrading gracefully rather than failing outright.

USAGE
-----
    from threat_intelligence import get_threat_intelligence_score
    result = get_threat_intelligence_score("https://example.com")
    # result["score"] is 0-1 (or None if no source answered), plus a
    # per-source breakdown for the explanation layer.
"""

import base64
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from dotenv import load_dotenv

load_dotenv()  # reads a local .env file if present - see .env.example

GOOGLE_SAFE_BROWSING_API_KEY = os.environ.get("GOOGLE_SAFE_BROWSING_API_KEY", "")
VIRUSTOTAL_API_KEY = os.environ.get("VIRUSTOTAL_API_KEY", "")
PHISHTANK_APP_KEY = os.environ.get("PHISHTANK_APP_KEY", "")

REQUEST_TIMEOUT = 4  # seconds - keeps the ~2s-per-source budget realistic
                      # across 3 parallel calls without one slow source
                      # stalling the whole /analyze request indefinitely


def check_google_safe_browsing(url: str) -> dict:
    """Google Safe Browsing Lookup API v4. An EMPTY 'matches' response
    means Google has no record of this URL being unsafe - not proof of
    safety, just the absence of a known-bad flag (the same limitation
    every blacklist-based tool has, as discussed in the Literature
    Review)."""
    if not GOOGLE_SAFE_BROWSING_API_KEY:
        return {"source": "google_safe_browsing", "available": False, "flagged": None}

    endpoint = f"https://safebrowsing.googleapis.com/v4/threatMatches:find?key={GOOGLE_SAFE_BROWSING_API_KEY}"
    payload = {
        "client": {"clientId": "phishing-trust-extension", "clientVersion": "0.1.0"},
        "threatInfo": {
            "threatTypes": ["MALWARE", "SOCIAL_ENGINEERING", "UNWANTED_SOFTWARE", "POTENTIALLY_HARMFUL_APPLICATION"],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": url}],
        },
    }
    try:
        resp = requests.post(endpoint, json=payload, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        matches = resp.json().get("matches", [])
        return {"source": "google_safe_browsing", "available": True, "flagged": len(matches) > 0}
    except requests.RequestException:
        return {"source": "google_safe_browsing", "available": False, "flagged": None}


def check_virustotal(url: str) -> dict:
    """VirusTotal aggregates verdicts from dozens of individual antivirus
    / URL-scanning engines. This queries VirusTotal's EXISTING report for
    the URL (a fast lookup) rather than submitting a fresh scan and
    polling for results, which can take 15+ seconds - far outside this
    project's real-time budget. If VirusTotal has never seen this exact
    URL before, it simply won't have a report yet; that's recorded as
    unavailable, not as "safe"."""
    if not VIRUSTOTAL_API_KEY:
        return {"source": "virustotal", "available": False, "malicious_ratio": None}

    # VirusTotal identifies a URL by the URL-safe base64 of the URL
    # string, with trailing '=' padding stripped, per their API docs.
    url_id = base64.urlsafe_b64encode(url.encode()).decode().strip("=")
    endpoint = f"https://www.virustotal.com/api/v3/urls/{url_id}"
    headers = {"x-apikey": VIRUSTOTAL_API_KEY}
    try:
        resp = requests.get(endpoint, headers=headers, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 404:
            # VirusTotal has no report for this URL yet - not an error,
            # just no data. A production system might submit it for
            # scanning here for NEXT time, but that's outside this
            # request's real-time budget.
            return {"source": "virustotal", "available": False, "malicious_ratio": None}
        resp.raise_for_status()
        stats = resp.json()["data"]["attributes"]["last_analysis_stats"]
        total = sum(stats.values())
        malicious = stats.get("malicious", 0) + stats.get("suspicious", 0)
        ratio = (malicious / total) if total else None
        return {"source": "virustotal", "available": ratio is not None, "malicious_ratio": ratio}
    except (requests.RequestException, KeyError):
        return {"source": "virustotal", "available": False, "malicious_ratio": None}


def check_phishtank(url: str) -> dict:
    """PhishTank's community-verified phishing database - the same
    source used to build the training dataset (build_dataset.py), now
    queried live for real-time checks. An app key raises the rate limit
    but isn't required for basic use."""
    endpoint = "https://checkurl.phishtank.com/checkurl/"
    payload = {"url": url, "format": "json"}
    if PHISHTANK_APP_KEY:
        payload["app_key"] = PHISHTANK_APP_KEY
    try:
        resp = requests.post(endpoint, data=payload, timeout=REQUEST_TIMEOUT,
                              headers={"User-Agent": "phishing-trust-extension/0.1.0"})
        resp.raise_for_status()
        results = resp.json().get("results", {})
        in_database = bool(results.get("in_database"))
        verified_phish = bool(results.get("valid")) if in_database else False
        return {"source": "phishtank", "available": True, "verified_phish": verified_phish}
    except (requests.RequestException, ValueError):
        return {"source": "phishtank", "available": False, "verified_phish": None}


def get_threat_intelligence_score(url: str) -> dict:
    """Runs all three checks concurrently and aggregates them into a
    single 0-1 threat_intel score (1 = strong consensus of malicious,
    0 = strong consensus of clean, None = no source had data).

    AGGREGATION LOGIC: each available source contributes a 0-1 sub-score
    (Google/PhishTank are binary flags; VirusTotal contributes its
    actual malicious-engine ratio, which is more granular). The overall
    score is the plain average of whichever sources answered - unweighted,
    because there is no principled basis from this project's evidence for
    trusting one source's judgement over another's; a future iteration
    with more data could learn per-source weights instead."""
    checks = [check_google_safe_browsing, check_virustotal, check_phishtank]
    breakdown = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(check, url) for check in checks]
        for future in as_completed(futures):
            breakdown.append(future.result())

    sub_scores = []
    for result in breakdown:
        if not result["available"]:
            continue
        if result["source"] == "google_safe_browsing":
            sub_scores.append(1.0 if result["flagged"] else 0.0)
        elif result["source"] == "virustotal":
            sub_scores.append(result["malicious_ratio"])
        elif result["source"] == "phishtank":
            sub_scores.append(1.0 if result["verified_phish"] else 0.0)

    overall_score = sum(sub_scores) / len(sub_scores) if sub_scores else None

    return {
        "score": overall_score,
        "sources_available": len(sub_scores),
        "breakdown": breakdown,
    }


if __name__ == "__main__":
    # Quick manual check: python src/threat_intelligence.py <url>
    import sys
    import json
    test_url = sys.argv[1] if len(sys.argv) > 1 else "https://www.google.com"
    print(json.dumps(get_threat_intelligence_score(test_url), indent=2))
