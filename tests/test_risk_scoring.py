"""
test_risk_scoring.py
----------------------
Unit tests for src/risk_scoring.py - the score combination and
blacklist-override logic. These tests are a direct regression guard for
the bug found during manual testing: a 60/40 weighted blend alone let a
confirmed blacklist hit be diluted to only "caution" when the ML model
scored the same URL as low-risk. test_blacklist_override_forces_high_risk
below is exactly that scenario, pinned so it can never silently regress.

Run: pytest tests/ -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from risk_scoring import (
    score_from_ml_probability,
    risk_level_from_score,
    combine_scores,
)


class TestScoreFromMlProbability:
    def test_zero_phishing_probability_gives_max_trust(self):
        assert score_from_ml_probability(0.0) == 100

    def test_certain_phishing_gives_zero_trust(self):
        assert score_from_ml_probability(1.0) == 0

    def test_mid_probability_gives_mid_trust(self):
        assert score_from_ml_probability(0.5) == 50

    def test_output_never_exceeds_bounds(self):
        # Defensive check even though a well-formed classifier probability
        # should never fall outside [0, 1].
        assert 0 <= score_from_ml_probability(-0.1) <= 100
        assert 0 <= score_from_ml_probability(1.1) <= 100


class TestRiskLevelFromScore:
    def test_high_score_is_safe(self):
        assert risk_level_from_score(95) == "safe"

    def test_boundary_80_is_safe(self):
        assert risk_level_from_score(80) == "safe"

    def test_just_below_80_is_caution(self):
        assert risk_level_from_score(79) == "caution"

    def test_boundary_50_is_caution(self):
        assert risk_level_from_score(50) == "caution"

    def test_low_score_is_high_risk(self):
        assert risk_level_from_score(10) == "high_risk"

    def test_zero_is_high_risk(self):
        assert risk_level_from_score(0) == "high_risk"


class TestCombineScores:
    def test_no_threat_intel_falls_back_to_ml_only(self):
        result = combine_scores(ml_probability=0.1, threat_intel_score=None)
        assert result["used_threat_intelligence"] is False
        assert result["trust_score"] == score_from_ml_probability(0.1)

    def test_agreeing_signals_stay_safe(self):
        result = combine_scores(ml_probability=0.05, threat_intel_score=0.0)
        assert result["risk_level"] == "safe"
        assert result["used_threat_intelligence"] is True

    def test_blacklist_override_forces_high_risk(self):
        """Regression guard: a near-certain blacklist hit must force
        high_risk EVEN IF the ML model alone was confident the site was
        safe. This is exactly the bug found in manual testing (ML=0.05,
        threat_intel=1.0 previously blended down to only 'caution')."""
        result = combine_scores(ml_probability=0.05, threat_intel_score=1.0)
        assert result["risk_level"] == "high_risk"
        assert result["blacklist_override"] is True
        assert result["trust_score"] <= 10

    def test_moderate_threat_intel_does_not_trigger_override(self):
        result = combine_scores(ml_probability=0.1, threat_intel_score=0.5)
        assert result["blacklist_override"] is False

    def test_low_threat_intel_never_dilutes_confident_ml_detection(self):
        """Regression guard for a real bug found via baseline_comparison.py:
        a plain weighted average let a 'not flagged' threat-intel reading
        (the common case for not-yet-blacklisted phishing) pull a
        confident, correct ML phishing detection down toward 'safe',
        measurably hurting recall (0.96 -> 0.90 on a 100-URL sample).
        Threat intelligence may raise the risk estimate but must never
        lower it below what the ML model alone determined."""
        ml_only = combine_scores(ml_probability=0.9, threat_intel_score=None)
        combined = combine_scores(ml_probability=0.9, threat_intel_score=0.0)
        assert combined["trust_score"] <= ml_only["trust_score"]
        assert combined["risk_level"] == "high_risk"

    def test_moderate_threat_intel_can_still_increase_caution(self):
        """The fix must not break the other direction: a threat-intel
        score more suspicious than the ML model alone should still be
        able to raise the risk estimate."""
        ml_only = combine_scores(ml_probability=0.1, threat_intel_score=None)
        combined = combine_scores(ml_probability=0.1, threat_intel_score=0.6)
        assert combined["trust_score"] < ml_only["trust_score"]

    def test_both_high_risk_agree(self):
        result = combine_scores(ml_probability=0.95, threat_intel_score=0.9)
        assert result["risk_level"] == "high_risk"


class TestChildSafeMode:
    """child_safe=False (the default, used by every test above this
    class) must be completely unaffected by these thresholds existing -
    that is what all the tests above already pin. These tests cover the
    stricter, opt-in child_safe=True profile added for the child-safe
    feature: a narrower 'safe' band (>=90, vs the standard >=80), no
    middle 'caution' tier at all, and a lower blacklist-override bar."""

    def test_default_is_not_child_safe(self):
        # A score that is comfortably "safe" under the standard profile...
        result = combine_scores(ml_probability=0.15, threat_intel_score=None)
        assert result["risk_level"] == "safe"

    def test_score_that_is_safe_normally_is_high_risk_in_child_safe_mode(self):
        # ...but the same score/probability is NOT enough to be "safe"
        # under the stricter child-safe threshold (score_from_ml_probability
        # (0.15) == 85, which is >= 80 but < 90).
        result = combine_scores(ml_probability=0.15, threat_intel_score=None, child_safe=True)
        assert result["risk_level"] == "high_risk"

    def test_child_safe_has_no_caution_tier(self):
        for probability in (0.05, 0.15, 0.25, 0.45):
            result = combine_scores(ml_probability=probability, child_safe=True)
            assert result["risk_level"] in ("safe", "high_risk")

    def test_child_safe_boundary_90_is_safe(self):
        assert risk_level_from_score(90, child_safe=True) == "safe"

    def test_child_safe_just_below_90_is_high_risk(self):
        assert risk_level_from_score(89, child_safe=True) == "high_risk"

    def test_non_child_safe_boundary_90_still_just_safe_as_before(self):
        # Regression guard: adding CHILD_SAFE_RISK_THRESHOLDS must not
        # change the standard RISK_THRESHOLDS behaviour at all.
        assert risk_level_from_score(90, child_safe=False) == "safe"
        assert risk_level_from_score(79, child_safe=False) == "caution"

    def test_child_safe_blacklist_override_triggers_at_lower_threshold(self):
        # 0.7 would NOT trigger the standard 0.9 override, but must
        # trigger the child-safe 0.6 override.
        standard = combine_scores(ml_probability=0.05, threat_intel_score=0.7, child_safe=False)
        child_safe = combine_scores(ml_probability=0.05, threat_intel_score=0.7, child_safe=True)
        assert standard["blacklist_override"] is False
        assert child_safe["blacklist_override"] is True
        assert child_safe["risk_level"] == "high_risk"

    def test_child_safe_override_result_is_still_high_risk_not_safe(self):
        result = combine_scores(ml_probability=0.05, threat_intel_score=1.0, child_safe=True)
        assert result["risk_level"] == "high_risk"
        assert result["blacklist_override"] is True


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
