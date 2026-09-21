"""
test_explanation_text.py
--------------------------
Unit tests for src/explanation_text.py - the rule-based NLG layer. The
tests in TestNoSelfContradiction are a direct regression guard for a
real bug found during manual testing: an early version could describe a
29-year-old domain as "newly registered" because sentence wording was
picked from the raw SHAP sign rather than the actual data value. These
tests assert the fixed invariant - a domain's age-based wording must
always match its actual age - so this specific failure mode can never
silently return.

Run: pytest tests/ -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from explanation_text import generate_explanation


def factor(feature, value, shap_contribution):
    return {"feature": feature, "value": value, "shap_contribution": shap_contribution}


class TestNoSelfContradiction:
    def test_old_domain_never_called_newly_registered(self):
        """The exact bug scenario found in testing: an old domain (29
        years) with a positive (risk-leaning) SHAP contribution must
        still be described using 'established'/'trustworthy' wording,
        never 'newly registered' - regardless of what the raw SHAP sign
        says, because the sentence text is derived from the actual data
        value, not the sign (see explanation_text.py's module docstring)."""
        factors = [factor("domain_age_days", 10591, shap_contribution=1.8827)]
        text = generate_explanation(81, "safe", factors)
        assert "newly registered" not in text.lower()
        assert "established" in text.lower() or "trustworthy" in text.lower()

    def test_young_domain_never_called_established(self):
        """The mirror case: a genuinely young domain must never be
        described as established, even if its SHAP contribution happens
        to be negative for this particular prediction."""
        factors = [factor("domain_age_days", 10, shap_contribution=-0.5)]
        text = generate_explanation(20, "high_risk", factors)
        assert "established" not in text.lower()

    def test_long_url_never_called_short_and_simple(self):
        factors = [factor("url_length", 90, shap_contribution=-1.0)]
        text = generate_explanation(30, "high_risk", factors)
        assert "short and simple" not in text.lower()

    def test_short_url_never_called_unusually_long(self):
        factors = [factor("url_length", 15, shap_contribution=1.0)]
        text = generate_explanation(70, "safe", factors)
        assert "unusually long" not in text.lower()


class TestBasicOutput:
    def test_empty_factors_still_returns_opener(self):
        text = generate_explanation(90, "safe", [])
        assert len(text) > 0
        assert "trustworthy" in text.lower()

    def test_unknown_feature_name_does_not_crash(self):
        factors = [factor("some_未知_feature_xyz", 1, shap_contribution=1.0)]
        text = generate_explanation(50, "caution", factors)
        assert isinstance(text, str)

    def test_high_risk_opener_used_for_high_risk_verdict(self):
        factors = [factor("has_https", 0, shap_contribution=4.0)]
        text = generate_explanation(5, "high_risk", factors)
        assert "phishing" in text.lower()

    def test_returns_string_for_all_risk_levels(self):
        for level in ("safe", "caution", "high_risk"):
            text = generate_explanation(50, level, [])
            assert isinstance(text, str) and len(text) > 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
