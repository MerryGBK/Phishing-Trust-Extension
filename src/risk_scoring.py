"""
risk_scoring.py
-----------------
Converts the ML model's prediction - now combined with the threat
intelligence aggregation module (threat_intelligence.py) - into the
normalised 0-100 trust score and categorical risk level described in
Architecture Overview v2, Section 3.5 (Risk Aggregation / Scoring
Engine) and Section 4 (System Output).

WHY THIS IS ITS OWN MODULE, NOT INLINE IN THE API
----------------------------------------------------
Per the Architecture Overview, the final score combines THREE signal
sources - URL/domain features, threat intelligence, and ML
classification. Keeping the combination logic in one place means the
API endpoint and the ML pipeline never needed to change when threat
intelligence was wired in later - only this module did, exactly as
planned when the threat_intel_score parameter was first added as an
unused placeholder.

HOW THE TWO SIGNALS ARE COMBINED
------------------------------------
A simple weighted average: 60% ML model, 40% threat intelligence, used
only when at least one threat-intelligence source actually returned data
(see threat_intelligence.py - sources fail gracefully and often will
have nothing to say about a brand-new or low-traffic URL). When no
threat-intelligence source is available, the score falls back to the ML
model alone - exactly the original single-signal behaviour.

The 60/40 split is a deliberate, simple, fully explainable choice, not
an empirically tuned parameter (there was no labelled "correct" blend
ratio to tune against). It leans on the ML model because it has a
directly measured accuracy on a held-out test set (Section 2.3 /
train_xgboost.py); the threat-intelligence layer, in contrast, draws on
external services whose accuracy for THIS project's URL population was
not separately benchmarked, so it is weighted as strong corroborating
evidence rather than the deciding signal. A natural extension - not
implemented here - would be an override rule where a very high-
confidence blacklist hit (e.g. Google Safe Browsing flagging the exact
URL) forces a high-risk verdict regardless of the ML score, since a
curated blacklist match is closer to ground truth than a statistical
prediction; worth naming as future work in the Discussion chapter.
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

# CHILD-SAFE MODE
# ----------------
# An optional, stricter scoring profile added after the interim proposal,
# aimed at a younger/less experienced end user who cannot be expected to
# weigh a "caution" verdict sensibly themselves. Rather than a separate
# model or a separate pipeline, child-safe mode narrows the SAME 0-100
# trust score onto tighter bands: the "safe" band shrinks from >=80 to
# >=90, and everything that would ordinarily read as "caution" (50-89) is
# collapsed into "high_risk" once the score drops below 90. This
# deliberately trades recall of genuinely-fine sites for a much lower
# tolerance of ambiguous ones - "when unsure, block" - which is the
# opposite trade-off to the standard profile and is why it is a separate,
# opt-in threshold table rather than a change to RISK_THRESHOLDS itself.
#
# This band was not tuned against a labelled "how risky does this feel to
# a child" dataset either - no such data exists, and collecting it from
# real children raises exactly the ethical/consent problems noted in the
# project's Ethics Form, so it is not attempted here. The 90/0 split is a
# deliberate design choice (make the "safe" band meaningfully narrower,
# remove the middle tier entirely), evaluated only by re-running it over
# the existing labelled test set (see evaluate_child_safe_mode.py) to
# confirm it behaves as intended - not validated with real child users.
CHILD_SAFE_RISK_THRESHOLDS = [
    (90, "safe"),
    (0, "high_risk"),
]

ML_WEIGHT = 0.6
THREAT_INTEL_WEIGHT = 0.4

# A near-certain blacklist hit (e.g. Google Safe Browsing directly
# flagging this exact URL, or a verified PhishTank entry) is closer to
# ground truth than a statistical model's uncertainty. Discovered during
# manual testing: a 60/40 weighted blend alone let a confirmed blacklist
# hit be diluted down to only "caution" when the ML model happened to
# score the same URL as low-risk (e.g. ml=0.05, threat_intel=1.0 blended
# to just 57/100) - understating a genuinely confirmed threat. This
# override ensures a sufficiently confident external verdict cannot be
# talked down by the ML side of the blend.
BLACKLIST_OVERRIDE_THRESHOLD = 0.9
BLACKLIST_OVERRIDE_TRUST_SCORE = 5

# Child-safe mode also lowers the bar for the blacklist override itself:
# a merely MODERATE external suspicion (e.g. one of three threat-intel
# sources raising a flag, rather than a confirmed consensus hit) is
# treated as disqualifying rather than just "worth weighing in". This is
# the same "when unsure, block" principle applied to the threat-intel
# side of combine_scores(), not only the ML side.
CHILD_SAFE_BLACKLIST_OVERRIDE_THRESHOLD = 0.6


def score_from_ml_probability(phishing_probability: float) -> int:
    """Maps a P(phishing) value onto a 0-100 TRUST score, where 100 =
    certainly legitimate and 0 = certainly phishing (the inverse of the
    model's own output, since the model predicts risk but the product
    communicates trust)."""
    trust = (1 - phishing_probability) * 100
    return round(max(0, min(100, trust)))


def risk_level_from_score(trust_score: int, child_safe: bool = False) -> str:
    thresholds = CHILD_SAFE_RISK_THRESHOLDS if child_safe else RISK_THRESHOLDS
    for threshold, label in thresholds:
        if trust_score >= threshold:
            return label
    return "high_risk"


def combine_scores(
    ml_probability: float,
    threat_intel_score: Optional[float] = None,
    child_safe: bool = False,
) -> dict:
    """Single entry point the API calls.

    threat_intel_score is the 0-1 output of
    threat_intelligence.get_threat_intelligence_score() - 1 meaning
    strong consensus of malicious, 0 strong consensus of clean, or None
    if no external source had data for this URL (in which case this
    function behaves exactly as it did before threat intelligence was
    added: ML score only).

    child_safe switches to the stricter CHILD_SAFE_RISK_THRESHOLDS band
    and the lower CHILD_SAFE_BLACKLIST_OVERRIDE_THRESHOLD (see module
    docstring above). It changes only which thresholds are applied to the
    same underlying combined_probability - the blending logic itself
    (max of the ML score and the weighted blend, never diluting a
    confident ML detection) is identical in both modes."""
    override_threshold = (
        CHILD_SAFE_BLACKLIST_OVERRIDE_THRESHOLD if child_safe else BLACKLIST_OVERRIDE_THRESHOLD
    )
    if threat_intel_score is not None and threat_intel_score >= override_threshold:
        return {
            "trust_score": BLACKLIST_OVERRIDE_TRUST_SCORE,
            "risk_level": risk_level_from_score(BLACKLIST_OVERRIDE_TRUST_SCORE, child_safe),
            "used_threat_intelligence": True,
            "blacklist_override": True,
        }

    if threat_intel_score is None:
        combined_probability = ml_probability
    else:
        weighted_blend = (ML_WEIGHT * ml_probability) + (THREAT_INTEL_WEIGHT * threat_intel_score)
        # Found via baseline_comparison.py: a plain weighted average let a
        # LOW threat-intel score (the common case - most phishing sites
        # simply aren't blacklisted yet, per Oest et al.'s ~11-hour lag
        # finding in the Literature Review) dilute a CORRECT, confident ML
        # detection down toward "safe" - measured as a real recall drop
        # (0.96 ML-only -> 0.90 combined) on a 100-URL sample. "Not
        # flagged" is absence of evidence, not evidence of absence, so it
        # should never be allowed to override a stronger ML signal in the
        # cautious direction. Taking the max means threat intelligence can
        # still raise the risk estimate (when it's more suspicious than
        # ML alone - the moderate-suspicion case still works exactly as
        # before), but can never lower it below the ML model's own
        # judgement.
        combined_probability = max(ml_probability, weighted_blend)

    trust_score = score_from_ml_probability(combined_probability)
    return {
        "trust_score": trust_score,
        "risk_level": risk_level_from_score(trust_score, child_safe),
        "used_threat_intelligence": threat_intel_score is not None,
        "blacklist_override": False,
    }
