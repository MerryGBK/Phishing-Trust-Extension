"""
test_feature_extraction.py
----------------------------
Unit tests for src/feature_extraction.py. Covers only the OFFLINE
lexical features (extract_lexical_features, is_ip_address) - the
WHOIS/SSL functions require live network calls and are exercised
manually (feature_extraction.py's own __main__ block) rather than in
this automated suite, so these tests run instantly and don't depend on
network availability or third-party rate limits.

Run: pytest tests/ -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from feature_extraction import is_ip_address, extract_lexical_features, UNRANKED_POPULARITY


class TestIsIpAddress:
    def test_valid_ipv4_is_detected(self):
        assert is_ip_address("192.168.1.1") is True

    def test_domain_name_is_not_ip(self):
        assert is_ip_address("www.google.com") is False

    def test_empty_string_is_not_ip(self):
        assert is_ip_address("") is False

    def test_malformed_ip_like_string_is_not_ip(self):
        # Regression guard: a domain that merely CONTAINS digits/dots in
        # an IP-like shape but isn't a valid address shouldn't false-positive.
        assert is_ip_address("999.999.999.999") is False


class TestExtractLexicalFeatures:
    def test_basic_https_url(self):
        f = extract_lexical_features("https://www.example.com")
        assert f["has_https"] == 1
        assert f["is_ip_hostname"] == 0
        assert f["domain"] == "example.com"
        assert f["suffix"] == "com"
        assert f["num_subdomains"] == 1  # "www"

    def test_bare_domain_has_no_subdomains(self):
        f = extract_lexical_features("https://example.com")
        assert f["num_subdomains"] == 0

    def test_http_scheme_is_not_https(self):
        f = extract_lexical_features("http://example.com")
        assert f["has_https"] == 0

    def test_ip_based_url_flagged(self):
        f = extract_lexical_features("http://192.168.1.1/login")
        assert f["is_ip_hostname"] == 1

    def test_known_shortener_domain_flagged(self):
        f = extract_lexical_features("https://bit.ly/abc123")
        assert f["uses_shortener"] == 1

    def test_shortener_used_as_subdomain_still_flagged(self):
        # Regression guard for the fix that catches shorteners even when
        # embedded as a subdomain rather than the exact registered domain
        # (e.g. "sub.bit.ly").
        f = extract_lexical_features("https://sub.bit.ly/xyz")
        assert f["uses_shortener"] == 1

    def test_ordinary_domain_not_flagged_as_shortener(self):
        f = extract_lexical_features("https://example.com")
        assert f["uses_shortener"] == 0

    def test_url_length_matches_actual_string_length(self):
        url = "https://example.com/some/path?query=1"
        f = extract_lexical_features(url)
        assert f["url_length"] == len(url)

    def test_html_entity_decoded_before_measuring(self):
        # Regression guard for the PhishTank HTML-escaping fix: '&amp;'
        # must be counted as a single '&', not measured as 5 characters.
        escaped = "https://example.com/?a=1&amp;b=2"
        decoded_length = len("https://example.com/?a=1&b=2")
        f = extract_lexical_features(escaped)
        assert f["url_length"] == decoded_length

    def test_case_insensitive_shortener_detection(self):
        f = extract_lexical_features("https://Bit.LY/abc")
        assert f["uses_shortener"] == 1

    def test_special_character_count(self):
        f = extract_lexical_features("https://example.com/a-b_c.d?e=f&g=h")
        # Every one of -, _, ., ?, =, & is in SPECIAL_CHARS; just check
        # it's counting something sensible, not the exact literal count,
        # so this test doesn't silently break if SPECIAL_CHARS is tuned.
        assert f["num_special_chars"] > 0

    def test_popularity_rank_key_always_present(self):
        # Whether or not a real Tranco snapshot is available in this test
        # environment, every feature dict must include this key - inference.py
        # and preprocess.py both assume it exists unconditionally.
        f = extract_lexical_features("https://example.com")
        assert "domain_popularity_rank" in f
        assert isinstance(f["domain_popularity_rank"], int)

    def test_unranked_domain_gets_sentinel_value(self):
        # A domain that (almost certainly) isn't in any real top-1M list.
        f = extract_lexical_features("https://this-domain-should-not-exist-anywhere-xyz123.test")
        assert f["domain_popularity_rank"] == UNRANKED_POPULARITY


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
