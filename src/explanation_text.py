"""
explanation_text.py
--------------------
A rule-based Natural Language Generation (NLG) layer that translates the
top SHAP-contributing features (already computed in inference.py) into a
short, plain-English paragraph - the kind of explanation a non-technical
end user actually wants ("this site is risky because it's brand new and
has no valid certificate"), not a bullet list of raw feature names.

WHY RULE-BASED, NOT AN EXTERNAL LLM CALL
--------------------------------------------
Sending the SHAP output to an external AI API (e.g. calling out to a
hosted language model) was considered and rejected for this project:
    - It would require an API key, per-request cost, and a live internet
      connection - undermining the "real-time, self-contained" design
      goal in Architecture Overview Section 2.1, and adding a new,
      unpredictable point of failure to the ~2-second response target.
    - It would make the explanation NON-DETERMINISTIC - the same input
      could produce different wording on different runs, which is hard
      to defend, test, or reason about, and sits awkwardly inside a
      project whose whole premise is explainability.
    - It would add an unrelated privacy consideration (sending the
      visited URL to a further third party) on top of the ones already
      documented in the proposal's Ethical/Legal/Risk section.

Instead, this module uses a fixed set of sentence templates - one per
feature. This is fully deterministic and fully explainable: every
sentence in the output can be traced back to an exact rule in this file.

WHY EACH TEMPLATE RETURNS ITS OWN POLARITY, RATHER THAN TRUSTING THE RAW
SHAP SIGN
------------------------------------------------------------------------
An earlier version picked each sentence's wording from the feature's raw
SHAP contribution sign directly (positive -> "risk" phrasing, negative ->
"legitimate" phrasing). This produced sentences that could be internally
contradictory: SHAP values are a LOCAL attribution for one specific
prediction, and can occasionally show a well-established, decades-old
domain with a (small, positive) risk-increasing contribution - an
artefact of how the model weighed it for that one row, not a claim that
old domains are risky. Wording chosen purely from that sign produced
sentences like "the domain has existed for 29 years, and newly
registered domains are disproportionately used for phishing" - true
individually, contradictory together.

Every template below instead returns (text, polarity): the TEXT is
always derived from the actual data value alone, so it is always
factually coherent on its own; POLARITY (+1 leans risky, -1 leans
legitimate, 0 neutral) reflects what the sentence itself plainly says.
generate_explanation() groups sentences by this self-declared polarity
against the overall verdict - never by the raw SHAP sign - so a sentence
can never be labelled as supporting a conclusion it doesn't actually
support.

CHILD-SAFE MODE
---------------
generate_explanation() takes an optional child_safe flag. When set, it
returns a much shorter, plain-language message instead of the normal
SHAP-derived paragraph: one short sentence plus, for "high_risk" only, a
single concrete instruction ("Don't type in any passwords or personal
information. Tell a parent or guardian."). This is a genuinely different
text path (_CHILD_OPENERS below), not a truncated version of the adult
explanation - the adult sentences ("the SSL certificate is issued by
DigiCert" and similar) assume vocabulary and context a child audience
cannot be assumed to have, so shortening them by cutting words would
still leave language they are not equipped to interpret. Which SHAP
factors were behind the verdict is still available to a curious parent
via the normal (non-child-safe) explanation and the "Technical details"
list in the popup; child-safe mode simply doesn't lead with it.

USAGE
-----
    from explanation_text import generate_explanation
    text = generate_explanation(trust_score, risk_level, top_factors)
    child_text = generate_explanation(trust_score, risk_level, top_factors, child_safe=True)
"""


def _format_days(days: float) -> str:
    days = int(days)
    if days >= 365:
        years = days / 365
        return f"about {years:.0f} year{'s' if years >= 1.5 else ''}"
    return f"{days} day{'s' if days != 1 else ''}"


def _url_length(value, contribution):
    n = int(value)
    if n >= 60:
        return (f"the web address is unusually long ({n} characters), a pattern "
                 "often used to hide or disguise the real destination"), 1
    if n <= 30:
        return (f"the web address is short and simple ({n} characters), typical "
                 "of an established, easy-to-remember address"), -1
    return f"the web address is a moderate length ({n} characters)", 0


def _domain_age_days(value, contribution):
    age = _format_days(value)
    days = int(value)
    if days < 180:
        return (f"the domain was registered quite recently ({age} ago), and "
                 "newly registered domains are disproportionately used for phishing"), 1
    return (f"the domain has existed for {age}, which is typical of an "
             "established, trustworthy site"), -1


def _domain_age_missing(value, contribution):
    if value >= 0.5:
        return ("the domain's registration date could not be verified, which "
                 "can happen when ownership details are deliberately hidden"), 1
    return None, 0


def _num_subdomains(value, contribution):
    n = int(value)
    if n == 0:
        return ("the address has no subdomains (just the plain domain name), "
                 "a simple structure typical of a direct, legitimate address"), -1
    if n == 1:
        return ("the address uses a single subdomain (e.g. 'www'), which is "
                 "normal for most legitimate sites"), -1
    return (f"the address uses {n} subdomains, a structure sometimes used to "
             "make a fake address look more official"), 1


def _uses_shortener(value, contribution):
    if value >= 0.5:
        return ("the link uses a URL-shortening service, which can be used to "
                 "disguise the true destination"), 1
    return None, 0


def _has_https(value, contribution):
    if value < 0.5:
        return ("the connection is not secured with HTTPS, which is unusual "
                 "for a legitimate modern website"), 1
    return ("the connection uses a secure HTTPS connection, consistent with "
             "standard practice"), -1


def _has_valid_ssl(value, contribution):
    if value < 0.5:
        return "no valid SSL certificate could be confirmed for this site", 1
    return "the site presents a valid SSL certificate", -1


def _ssl_validity_days(value, contribution):
    days = int(value)
    if days == 0:
        return None, 0  # no certificate seen at all - has_valid_ssl already covers this
    if days < 30:
        return (f"the SSL certificate is valid for an unusually short period "
                 f"({days} days), typical of low-cost, automated certificates "
                 "common in throwaway phishing infrastructure"), 1
    return (f"the SSL certificate has a standard validity period ({days} days)"), -1


def _num_special_chars(value, contribution):
    n = int(value)
    if n >= 5:
        return (f"the URL contains {n} special characters, often used to "
                 "disguise or imitate a legitimate address"), 1
    return None, 0


def _suffix(feature_name, value, contribution):
    tld = feature_name.replace("suffix_", "")
    if tld in ("other", "missing"):
        return None, 0
    # A small, illustrative set of TLDs disproportionately seen in the
    # collected phishing data (see SHAP top-features analysis) - not an
    # exhaustive or authoritative list, just enough to make the sentence
    # meaningful without overclaiming.
    risky_tlds = {"tk", "ml", "ga", "cf", "gq", "xyz", "top", "click", "shop", "site"}
    if tld in risky_tlds:
        return (f"the domain ending (.{tld}) is one seen more often on "
                 "disposable or malicious sites than on established ones"), 1
    if contribution > 0:
        # A standard ending can still push this particular prediction towards
        # phishing; say so rather than calling it reassuring.
        return f"the domain ending (.{tld}) raised the risk score for this site", 1
    return f"the domain ending (.{tld}) is a common, standard top-level domain", -1


def _ssl_issuer(feature_name, value, contribution):
    if value < 0.5:
        return None, 0  # this row isn't actually using this issuer
    issuer = feature_name.replace("ssl_issuer_", "")
    if issuer in ("other", "missing"):
        return None, 0
    if contribution > 0:
        return f"the SSL certificate issuer ({issuer}) raised the risk score for this site", 1
    return (f"the SSL certificate is issued by {issuer}, a widely recognised "
             "certificate authority"), -1


# Maps a feature name to a function(value, contribution) -> (str | None, int).
# The returned int is the sentence's own polarity (+1 risky, -1 legitimate,
# 0 neutral) - see module docstring for why this is self-declared rather
# than taken from the raw SHAP sign.
def _domain_popularity_rank(value, contribution):
    rank = int(value)
    if rank >= 1_000_001:  # UNRANKED_POPULARITY sentinel from feature_extraction.py
        return ("this domain does not appear among the top 1 million most-visited "
                 "sites worldwide, which is common for both brand-new legitimate "
                 "sites and for phishing domains"), 1
    if rank <= 100_000:
        return (f"this domain ranks among the top {rank:,} most-visited sites "
                 "worldwide, strongly consistent with a well-known, legitimate site"), -1
    return (f"this domain ranks around #{rank:,} among the most-visited sites "
             "worldwide - present on the list, but not especially prominent"), -1


_TEMPLATES = {
    "url_length": _url_length,
    "domain_age_days": _domain_age_days,
    "domain_age_missing": _domain_age_missing,
    "num_subdomains": _num_subdomains,
    "uses_shortener": _uses_shortener,
    "has_https": _has_https,
    "has_valid_ssl": _has_valid_ssl,
    "ssl_validity_days": _ssl_validity_days,
    "num_special_chars": _num_special_chars,
    "domain_popularity_rank": _domain_popularity_rank,
}

MAX_SENTENCES = 3

_OPENERS = {
    "safe": "This site looks trustworthy overall.",
    "caution": "This site shows a mix of signals and deserves a second look.",
    "high_risk": "This site shows several signs commonly associated with phishing.",
}

# Child-safe mode's own message set - see the module docstring's
# "CHILD-SAFE MODE" section for why this is a separate, purpose-written
# set of sentences rather than a shortened version of _OPENERS above.
# child_safe combine_scores() only ever produces "safe" or "high_risk"
# (CHILD_SAFE_RISK_THRESHOLDS has no middle tier), but "caution" is kept
# here too so this function degrades sensibly if ever called with
# child_safe=True and a non-child-safe risk_level.
_CHILD_OPENERS = {
    "safe": "No strong signs of phishing were found. Always ask a trusted adult before sharing personal information.",
    "caution": "This website might not be safe. Ask a parent or guardian before using it.",
    "high_risk": "This website is not safe.",
}

_CHILD_HIGH_RISK_INSTRUCTION = (
    "Don't type in your name, password, or any other personal information. "
    "Tell a parent or guardian."
)


def _sentence_for_factor(factor: dict):
    name = factor["feature"]
    value = factor["value"]
    contribution = factor["shap_contribution"]

    if name in _TEMPLATES:
        return _TEMPLATES[name](value, contribution)
    if name.startswith("suffix_"):
        return _suffix(name, value, contribution)
    if name.startswith("ssl_issuer_"):
        return _ssl_issuer(name, value, contribution)
    return None, 0


_FACTOR_LABELS = {
    "url_length": "the length of the web address",
    "num_subdomains": "the number of subdomains",
    "uses_shortener": "the use of a URL-shortening service",
    "has_https": "whether the connection uses HTTPS",
    "has_valid_ssl": "whether a valid SSL certificate was found",
    "ssl_validity_days": "the validity period of the SSL certificate",
    "num_special_chars": "the number of special characters in the address",
    "domain_age_days": "the age of the domain",
    "domain_age_missing": "the missing domain registration date",
}


def _label_for_factor(factor: dict) -> str:
    name = factor["feature"]
    if name in _FACTOR_LABELS:
        return _FACTOR_LABELS[name]
    if name.startswith("suffix_"):
        return f"the domain ending (.{name.replace('suffix_', '')})"
    if name.startswith("ssl_issuer_"):
        return "the SSL certificate issuer"
    return name.replace("_", " ")


def generate_explanation(
    trust_score: int,
    risk_level: str,
    top_factors: list,
    child_safe: bool = False,
    domain_age_known: bool = True,
) -> str:
    """Builds a short paragraph: one opening sentence set by risk_level,
    followed by up to MAX_SENTENCES clauses drawn from the top SHAP
    factors (already sorted by magnitude by inference.py).

    Sentences whose OWN polarity agrees with the overall verdict (e.g. a
    risk-leaning sentence when the site was flagged high_risk) are used
    as the main supporting reasons. A sentence that leans the other way
    is still real and worth surfacing, but is phrased as an explicit,
    self-consistent caveat rather than mixed in as if it were
    straightforward supporting evidence.

    domain_age_known=False means the domain age was NOT retrieved (WHOIS
    failed) and domain_age_days holds an imputed median, not a real age.
    The age sentence is then dropped, so the text never presents an
    imputed number as the real age of the domain.

    child_safe=True skips all of the above and returns the short,
    plain-language _CHILD_OPENERS message instead (plus one concrete
    instruction for "high_risk"), deliberately leaving out the
    SHAP-derived technical reasoning - see the module docstring.
    """
    if child_safe:
        opener = _CHILD_OPENERS.get(risk_level, "This website could not be checked.")
        if risk_level == "high_risk":
            return f"{opener} {_CHILD_HIGH_RISK_INSTRUCTION}"
        return opener

    verdict_wants_positive = risk_level != "safe"

    agreeing, disagreeing = [], []
    for factor in top_factors:
        if factor["feature"] == "domain_age_days" and not domain_age_known:
            continue
        sentence, polarity = _sentence_for_factor(factor)
        if not sentence or polarity == 0:
            continue
        # Never describe a factor as pointing one way when its SHAP value
        # pushed this prediction the other way.
        contribution = factor.get("shap_contribution", 0)
        if contribution and (contribution > 0) != (polarity > 0):
            continue
        supports_verdict = (polarity > 0) == verdict_wants_positive
        (agreeing if supports_verdict else disagreeing).append(sentence)

    if not domain_age_known:
        missing_sentence, missing_polarity = _domain_age_missing(1.0, 0.0)
        if (missing_polarity > 0) == verdict_wants_positive:
            agreeing.insert(0, missing_sentence)
        else:
            disagreeing.insert(0, missing_sentence)

    # If the single strongest SHAP driver has no polarised sentence of its
    # own (e.g. url_length in the neutral 30-60 range), it would silently
    # vanish from the text. Name it so the explanation never omits the
    # factor that moved the score most.
    usable = [f for f in top_factors
              if not (f["feature"] == "domain_age_days" and not domain_age_known)]
    if usable and risk_level != "safe":
        top_sentence, top_polarity = _sentence_for_factor(usable[0])
        if not top_sentence or top_polarity == 0:
            agreeing.insert(0, f"the model weighed {_label_for_factor(usable[0])} "
                               "most heavily in this score")

    opener = _OPENERS.get(risk_level, "")

    clauses = agreeing[:MAX_SENTENCES]

    if not clauses:
        # None of the top factors points the same way as the verdict. Say
        # so plainly and name the strongest SHAP driver, instead of listing
        # reassuring factors as if they were the reasons for the verdict.
        usable = [f for f in top_factors
                  if not (f["feature"] == "domain_age_days" and not domain_age_known)]
        if not usable or risk_level == "safe":
            fallback = disagreeing[:MAX_SENTENCES]
            if not fallback:
                return opener
            return f"{opener} The main contributing factors were: " + "; and ".join(fallback) + "."
        driver = _label_for_factor(usable[0])
        body = f"The model's score was driven mainly by {driver}."
        if disagreeing:
            body += (" Most other visible factors look ordinary on their own ("
                     + "; and ".join(disagreeing[:2])
                     + "), so the verdict rests on the combination rather than on one obvious warning sign.")
        return f"{opener} {body}"

    body = "This is because " + "; and ".join(clauses) + "."
    result = f"{opener} {body}"

    if disagreeing and len(clauses) < MAX_SENTENCES:
        result += f" One factor did point the other way: {disagreeing[0]}."

    return result
