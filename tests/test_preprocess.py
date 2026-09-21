"""
test_preprocess.py
--------------------
Unit tests for src/preprocess.py - category bucketing and the outlier
clipping added after the neural network divergence bug (see
build_dataset.py / train_neural_network.py history: an unclipped
ssl_validity_days or domain_age_days outlier could cause NaN loss during
training). test_engineer_features_clips_outliers is a direct regression
guard for that fix.

Run: pytest tests/ -v
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from preprocess import bucket_rare_categories, engineer_features


class TestBucketRareCategories:
    def test_known_category_kept_as_is(self):
        series = pd.Series(["com", "org", "com"])
        result = bucket_rare_categories(series, top_categories=["com", "org"])
        assert list(result) == ["com", "org", "com"]

    def test_unknown_category_becomes_other(self):
        series = pd.Series(["com", "xyz"])
        result = bucket_rare_categories(series, top_categories=["com"])
        assert list(result) == ["com", "other"]

    def test_missing_value_becomes_missing_not_other(self):
        series = pd.Series(["com", None])
        result = bucket_rare_categories(series, top_categories=["com"])
        assert list(result) == ["com", "missing"]


class TestEngineerFeatures:
    def _make_row(self, **overrides):
        base = {
            "url": "https://example.com",
            "domain": "example.com",
            "suffix": "com",
            "url_length": 20,
            "num_subdomains": 0,
            "is_ip_hostname": 0,
            "uses_shortener": 0,
            "num_special_chars": 1,
            "has_https": 1,
            "domain_age_days": 1000,
            "domain_popularity_rank": 500,  # present in real data (feature_extraction.py
                                             # always sets this key); engineer_features()
                                             # drops it again immediately - see that
                                             # function's docstring for the ablation
                                             # study that led to its exclusion.
            "ssl_issuer": "Let's Encrypt",
            "ssl_not_before": "Aug 10 08:39:49 2026 GMT",
            "ssl_not_after": "Nov  2 08:39:48 2026 GMT",
            "has_valid_ssl": 1.0,
        }
        base.update(overrides)
        return pd.DataFrame([base])

    def test_drops_columns_that_should_not_be_model_inputs(self):
        df = engineer_features(self._make_row())
        for col in ("url", "domain", "ssl_not_before", "ssl_not_after"):
            assert col not in df.columns

    def test_adds_engineered_columns(self):
        df = engineer_features(self._make_row())
        assert "ssl_validity_days" in df.columns
        assert "domain_age_missing" in df.columns

    def test_domain_age_missing_flag_set_correctly(self):
        df_present = engineer_features(self._make_row(domain_age_days=1000))
        df_missing = engineer_features(self._make_row(domain_age_days=None))
        assert df_present["domain_age_missing"].iloc[0] == 0
        assert df_missing["domain_age_missing"].iloc[0] == 1

    def test_engineer_features_clips_outliers(self):
        """Regression guard for the neural-network NaN-loss bug: an
        absurd domain_age_days value (WHOIS parsing artefact) must be
        clipped to the documented plausible range, not passed through
        unchanged to the model."""
        df = engineer_features(self._make_row(domain_age_days=500_000))
        assert df["domain_age_days"].iloc[0] <= 20_000

    def test_domain_popularity_rank_excluded_from_deployed_features(self):
        """Regression guard for the ablation-study decision: this feature
        is fully computed by feature_extraction.py but deliberately
        excluded here due to confirmed construction-bias data leakage
        (see engineer_features()'s docstring). If a future change
        accidentally lets it back in, this test will catch it."""
        df = engineer_features(self._make_row())
        assert "domain_popularity_rank" not in df.columns

    def test_negative_domain_age_clipped_to_zero(self):
        df = engineer_features(self._make_row(domain_age_days=-50))
        assert df["domain_age_days"].iloc[0] >= 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
