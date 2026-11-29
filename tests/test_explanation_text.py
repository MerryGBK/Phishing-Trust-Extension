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


class TestExample41Regression:
    """Example 4.1 of the report: high_risk verdict whose top factors are
    all reassuring. The text must name the real driver (url_length) and
    must not present an imputed domain age as a real one."""

    FACTORS = [
        factor("url_length", 44.0, 5.1632),
        factor("suffix_dev", 1.0, 2.4994),
        factor("domain_age_days", 4689.0, 0.5476),
        factor("ssl_issuer_Google Trust Services", 1.0, 0.2973),
        factor("suffix_other", 0.0, 0.2523),
    ]

    def test_names_strongest_driver_when_nothing_agrees_with_verdict(self):
        text = generate_explanation(0, "high_risk", self.FACTORS, domain_age_known=False)
        assert "length of the web address" in text
        assert "main contributing factors" not in text

    def test_imputed_age_is_never_stated_as_real(self):
        text = generate_explanation(0, "high_risk", self.FACTORS, domain_age_known=False)
        assert "13 years" not in text
        assert "established" not in text.lower()

    def test_known_age_still_described_normally(self):
        factors = [factor("domain_age_days", 10591, 1.8827)]
        text = generate_explanation(81, "safe", factors, domain_age_known=True)
        assert "established" in text.lower() or "trustworthy" in text.lower()


class TestChildSafeExplanations:
    """child_safe=True must return the short, plain-language message path
    (_CHILD_OPENERS), not a trimmed version of the normal SHAP-derived
    paragraph - see explanation_text.py's module docstring for why."""

    def test_child_safe_safe_message_is_short_and_plain(self):
        factors = [factor("domain_age_days", 10591, shap_contribution=1.8827)]
        text = generate_explanation(95, "safe", factors, child_safe=True)
        assert text == ("No strong signs of phishing were found. "
                        "Always ask a trusted adult before sharing personal information.")

    def test_child_safe_high_risk_includes_concrete_instruction(self):
        factors = [factor("has_https", 0, shap_contribution=4.0)]
        text = generate_explanation(5, "high_risk", factors, child_safe=True)
        assert "not safe" in text.lower()
        assert "tell a parent or guardian" in text.lower()
        assert "password" in text.lower()

    def test_child_safe_ignores_top_factors_content(self):
        # The child-safe message must not leak SHAP/technical vocabulary
        # regardless of which factors are passed in.
        factors = [
            factor("ssl_issuer_DigiCert", 1, shap_contribution=-0.5),
            factor("num_subdomains", 4, shap_contribution=1.2),
        ]
        text = generate_explanation(20, "high_risk", factors, child_safe=True)
        assert "subdomain" not in text.lower()
        assert "ssl" not in text.lower()
        assert "digicert" not in text.lower()

    def test_child_safe_with_no_factors_still_returns_message(self):
        text = generate_explanation(95, "safe", [], child_safe=True)
        assert isinstance(text, str) and len(text) > 0

    def test_non_child_safe_call_is_unaffected(self):
        # Regression guard: adding the child_safe branch must not change
        # default (child_safe=False) behaviour at all.
        factors = [factor("domain_age_days", 10591, shap_contribution=1.8827)]
        text = generate_explanation(81, "safe", factors)
        assert "established" in text.lower() or "trustworthy" in text.lower()
        assert text != "This website looks safe to use."


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


class TestShapSignConsistency:
    def test_standard_tld_with_positive_shap_is_not_called_reassuring(self):
        from explanation_text import generate_explanation
        factors = [
            {"feature": "url_length", "value": 44.0, "shap_contribution": 5.16},
            {"feature": "suffix_dev", "value": 1.0, "shap_contribution": 2.50},
        ]
        text = generate_explanation(0, "high_risk", factors)
        assert "point the other way" not in text
        assert ".dev" in text and "raised the risk score" in text

    def test_reassuring_sentence_with_opposite_shap_sign_is_dropped(self):
        from explanation_text import generate_explanation
        factors = [
            {"feature": "url_length", "value": 44.0, "shap_contribution": 5.16},
            {"feature": "ssl_issuer_Google Trust Services", "value": 1.0, "shap_contribution": 0.30},
        ]
        text = generate_explanation(0, "high_risk", factors)
        assert "widely recognised certificate authority" not in text
