"""
risk_scoring.py
-----------------
Converts a raw model probability into the normalised 0-100 trust score
and categorical risk level described in Architecture Overview v2,
Section 3.5 (Risk Aggregation / Scoring Engine) and Section 4 (System
Output).

WHY THIS IS ITS OWN MODULE, NOT INLINE IN THE API
----------------------------------------------------
Per the Architecture Overview, the final score is meant to combine THREE
signal sources - URL/domain features, threat intelligence, and ML
classification - not the ML model's probability alone. Threat
Intelligence Integration (Google Safe Browsing, VirusTotal, PhishTank) is
the NEXT phase on the Gantt chart, not this one - it hasn't been built
yet. Keeping the scoring logic in its own module, with an explicit (for
now unused) slot for a threat-intelligence signal, means that next phase
can plug in without changing the API endpoint or the ML pipeline at all -
only combine_scores() needs to change. This is a deliberate design
decision worth mentioning in the Methodology chapter: it shows the
architecture was planned for the integration that comes next, not
bolted on reactively.
"""

from typing import Optional

# Thresholds are intentionally simple and adjustable in one place. They
# were not tuned against a labelled "how risky does this feel to a human"
# dataset (no such data exists) - they follow the natural three-tier
# split implied by the proposal's own wording ("safe / caution / high
# risk" in Architecture Overview Section 4). Document this as a design
# choice, not an empirically optimised parameter, if asked.
RISK_THRESHOLDS = [
    (80, "safe"),
    (50, "caution"),
    (0, "high_risk"),
]


def score_from_ml_probability(phishing_probability: float) -> int:
    """Maps the model's P(phishing) onto a 0-100 TRUST score, where 100 =
    certainly legitimate and 0 = certainly phishing (the inverse of the
    model's own output, since the model predicts risk but the product
    communicates trust)."""
    trust = (1 - phishing_probability) * 100
    return round(max(0, min(100, trust)))


def risk_level_from_score(trust_score: int) -> str:
    for threshold, label in RISK_THRESHOLDS:
        if trust_score >= threshold:
            return label
    return "high_risk"


def combine_scores(ml_probability: float, threat_intel_score: Optional[float] = None) -> dict:
    """Single entry point the API calls. threat_intel_score is reserved
    for the next project phase: a 0-1 risk score aggregated from Google
    Safe Browsing / VirusTotal / PhishTank. When it's wired in, this
    function - and only this function - will change to combine both
    signals (e.g. a weighted average); nothing calling combine_scores()
    needs to know that happened."""
    if threat_intel_score is not None:
        raise NotImplementedError(
            "Threat intelligence integration is a later Gantt phase - "
            "not yet implemented. Pass only ml_probability for now."
        )

    trust_score = score_from_ml_probability(ml_probability)
    return {
        "trust_score": trust_score,
        "risk_level": risk_level_from_score(trust_score),
    }
