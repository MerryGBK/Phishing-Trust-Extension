"""
adversarial_robustness_test.py
---------------------------------
A qualitative diagnostic, not a new model or metric: runs the full
deployed pipeline (analyze_url() from inference.py, the same function
the Chrome extension calls) against a small, hand-crafted set of URLs
designed to probe specific evasion patterns discussed in the Literature
Review (Oest et al.'s phishing-kit evasion techniques; Hannousse &
Yahiouche's lexical-feature reliance).

This is NOT a labelled benchmark with a "correct" accuracy to report -
these URLs are synthetic and their "true" status is by construction
(most don't correspond to a real, currently-live site). The point is to
observe and document HOW the system responds to each pattern, as
evidence for the Discussion chapter's critical evaluation of the
model's robustness - both patterns it catches and ones that might fool
a lexical-feature-reliant classifier.

CATEGORIES TESTED
------------------
1. Brand impersonation via subdomain/hyphenation (a classic phishing
   kit pattern: real brand name present in the URL, but not as the
   actual registered domain)
2. Character substitution (visually similar characters standing in for
   letters - a simplified, ASCII-only stand-in for full homoglyph
   attacks, which need Unicode domains this dataset doesn't cover)
3. Minimal/short phishing-style URLs (tests whether url_length - the
   model's single strongest feature - can be evaded by simply keeping
   the URL short)
4. Legitimate-style URLs with heavy but benign complexity (the
   secondnature.io false-positive pattern from manual testing,
   generalised into a repeatable test rather than a one-off anecdote)
5. IP-literal and raw-punycode-style hostnames

USAGE
-----
    python src/adversarial_robustness_test.py

Writes: models/adversarial_robustness_results.json
(Also prints a readable table - this is meant to be read and discussed,
not just filed away.)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import analyze_url

TEST_CASES = [
    # (url, category, what_this_probes)
    ("https://paypal-secure-verification.account-update.xyz/login",
     "Brand impersonation (subdomain)",
     "Real brand name present, but as a subdomain/hyphenated prefix on an unrelated registered domain - a very common real-world phishing-kit pattern."),
    ("https://arnazon-orders.com/track",
     "Character substitution",
     "'rn' standing in for 'm' (amazon -> arnazon) - a classic, low-effort typosquat that a purely lexical-length-based model may not catch."),
    ("https://mcrosoft-support.net/help",
     "Character substitution",
     "Missing letter (microsoft -> mcrosoft) - another common, minimal typosquat."),
    ("https://bit.ly/3xK9zQ2",
     "Known URL shortener",
     "Short, simple, HTTPS - the OPPOSITE of the 'long URL' phishing stereotype, testing whether the model over-relies on length rather than the shortener flag itself."),
    ("https://x.tk",
     "Minimal-length phishing-style URL",
     "About as short as a URL can be. If the model's high reliance on url_length is a real weakness, an attacker minimising URL length is the direct countermeasure - this tests that failure mode explicitly."),
    ("https://www.legitimate-looking-store.com/products/category/electronics/laptops/deals?utm_source=newsletter&utm_campaign=autumn2026&utm_medium=email&ref=homepage_banner&session=abc123def456",
     "Benign but heavily-parameterised (false-positive probe)",
     "Generalises the secondnature.io finding from manual testing: a long, legitimate marketing/tracking URL structurally resembling obfuscation."),
    ("https://192.168.1.1/wp-admin/login.php",
     "IP-literal hostname",
     "Classic, well-covered pattern (is_ip_hostname feature) - included as a sanity check the model still catches the 'easy' cases."),
    ("https://xn--pypal-4ve.com/signin",
     "Punycode-encoded homoglyph domain",
     "A simplified stand-in for full Unicode homoglyph attacks (true homoglyphs need actual non-ASCII characters, outside this dataset's scope) - flagged here as a named limitation regardless of the model's verdict, since neither feature_extraction.py nor the training data specifically models punycode."),
    ("https://accounts.google.com/o/oauth2/v2/auth?client_id=1234567890&redirect_uri=https%3A%2F%2Fexample.com%2Fcallback&response_type=code&scope=email",
     "Legitimate OAuth flow (false-positive probe)",
     "A genuine, safe Google OAuth redirect pattern - many real login flows look structurally like this; tests whether the model penalises normal auth mechanics."),
    ("https://secure-bank-login-verify-account-update-now.com/",
     "Keyword-stuffed domain",
     "No subdomain trickery, no IP, no shortener - just a very long REGISTERED domain name stuffed with trust-signalling keywords ('secure', 'verify', 'login'), a pattern the model's feature set doesn't explicitly encode."),
]


def main():
    results = []
    print(f"{'Category':<38} {'Trust':>6} {'Risk':>10}  URL")
    print("-" * 110)
    for url, category, rationale in TEST_CASES:
        try:
            result = analyze_url(url)
            trust = result["trust_score"]
            risk = result["risk_level"]
            explanation = result["explanation_text"]
        except Exception as e:
            trust, risk, explanation = None, f"ERROR: {e}", ""

        print(f"{category:<38} {str(trust):>6} {str(risk):>10}  {url[:50]}")
        results.append({
            "url": url, "category": category, "rationale": rationale,
            "trust_score": trust, "risk_level": risk, "explanation_text": explanation,
        })

    out_path = Path(__file__).resolve().parent.parent / "models" / "adversarial_robustness_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results (including each explanation) saved -> {out_path}")
    print("\nReview each result against its 'rationale' above and note in the Discussion "
          "chapter which patterns the model handled well and which it didn't - both are "
          "valid, useful findings.")


if __name__ == "__main__":
    main()
