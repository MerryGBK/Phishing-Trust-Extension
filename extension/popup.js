/**
 * popup.js
 * --------
 * Runs when the user opens the extension popup. Reads the URL of the
 * currently active tab, sends it to the local FastAPI backend's
 * /analyze endpoint, and renders the trust score, risk level, and
 * SHAP-based explanation - the same three outputs specified in
 * Architecture Overview v2, Section 4 (System Output).
 *
 * WHY A MANUAL-TRIGGER POPUP, NOT AN ALWAYS-ON BACKGROUND SCRIPT
 * ------------------------------------------------------------------
 * A background service worker that re-analyses every page automatically
 * on every navigation was considered, but rejected for this stage of the
 * project: it would fire a WHOIS + SSL lookup (the backend's slowest
 * step) on every single page load across every open tab, which risks
 * hitting third-party rate limits quickly during normal browsing and
 * makes the extension's behaviour harder to demo/debug predictably.
 * The popup-based design gives the same real-time, explainable
 * assessment on demand - satisfying O4 - while keeping the analysis
 * scope to exactly what the user is currently looking at. An always-on
 * background variant (with a coloured toolbar badge per tab) is a
 * natural future extension, not a limitation of the architecture itself.
 *
 * WHY 'activeTab' PERMISSION ONLY
 * ----------------------------------
 * The manifest requests only the 'activeTab' permission - the URL is
 * read solely when the user opens the popup, not continuously in the
 * background. This is a deliberate minimal-permission choice consistent
 * with the proposal's GDPR/privacy stance (Section 2.4): the extension
 * never has standing access to browsing history. The 'storage'
 * permission (added for the child-safe toggle below) only ever holds a
 * single boolean on the local device - it is not synced and does not
 * expand what the extension can read about the user's browsing.
 *
 * CHILD-SAFE TOGGLE
 * -------------------
 * The toggle's state is persisted with chrome.storage.local (not just an
 * in-memory variable) so it survives the popup being closed and reopened
 * - a parent/child is expected to set it once, not every time they check
 * a site. It defaults to OFF: the extension is a general-purpose trust
 * checker first, and child-safe mode is an opt-in, stricter profile
 * layered on top (see risk_scoring.py / explanation_text.py), not the
 * default experience.
 */

const BACKEND_URL = "http://127.0.0.1:8000/analyze";
const CHILD_SAFE_STORAGE_KEY = "childSafeMode";

// Translates raw model feature names into short, human-readable phrases.
// Anything not in this map falls back to the raw name (still readable,
// just less polished) - so adding a new engineered feature later never
// breaks the popup, it just shows an unlabelled entry until this map is
// updated to describe it.
const FEATURE_LABELS = {
  url_length: "Length of the URL",
  num_subdomains: "Number of subdomains",
  is_ip_hostname: "Site address is a raw IP, not a domain name",
  uses_shortener: "Uses a URL-shortening service",
  num_special_chars: "Number of special characters in the URL",
  has_https: "Uses a secure (HTTPS) connection",
  domain_age_days: "How long ago the domain was registered",
  domain_age_missing: "Domain registration date could not be verified",
  has_valid_ssl: "Has a valid SSL certificate",
  ssl_validity_days: "SSL certificate validity period",
};

function humanizeFeature(name) {
  if (FEATURE_LABELS[name]) return FEATURE_LABELS[name];
  if (name.startsWith("suffix_")) {
    return `Domain ending: .${name.replace("suffix_", "")}`;
  }
  if (name.startsWith("ssl_issuer_")) {
    return `SSL certificate issuer: ${name.replace("ssl_issuer_", "")}`;
  }
  return name.replace(/_/g, " ");
}

function showState(name) {
  for (const id of ["state-loading", "state-error", "state-result"]) {
    document.getElementById(id).classList.toggle("hidden", id !== name);
  }
}

function renderResult(result) {
  const badge = document.getElementById("risk-badge");
  const label = document.getElementById("risk-label");
  badge.className = `risk-badge ${result.risk_level}`;
  label.textContent = result.risk_level.replace("_", " ");

  document.getElementById("score-number").textContent = result.trust_score;
  document.getElementById("url-display").textContent = result.url;
  document.getElementById("explanation-text").textContent = result.explanation_text;

  document.querySelector(".app").classList.toggle("child-safe", !!result.child_safe);

  // The SHAP "Technical details" list assumes vocabulary (SSL issuers,
  // subdomain counts) that child-safe mode's plain-language explanation
  // deliberately avoids leading with - showing it anyway alongside a
  // "This website is not safe" message would undercut the simpler
  // message with a wall of jargon. It stays available the moment the
  // toggle is switched back off.
  const factorsSection = document.getElementById("factors-section");
  factorsSection.classList.toggle("hidden", !!result.child_safe);
  if (!result.child_safe) {
    const list = document.getElementById("factors-list");
    list.innerHTML = "";
    for (const factor of result.top_factors) {
      const increasesRisk = factor.shap_contribution > 0;
      const li = document.createElement("li");
      li.className = "factor-item";
      li.innerHTML = `
        <span class="factor-arrow ${increasesRisk ? "increases" : "decreases"}">
          ${increasesRisk ? "\u25B2" : "\u25BC"}
        </span>
        <span class="factor-text">${humanizeFeature(factor.feature)}</span>
      `;
      list.appendChild(li);
    }
  }

  showState("state-result");

  const tiStatus = document.getElementById("ti-status");
  const ti = result.threat_intelligence;
  if (ti.blacklist_override) {
    tiStatus.textContent = "⚠ Confirmed on an external threat-intelligence blacklist";
  } else if (ti.used) {
    tiStatus.textContent = `Cross-checked against ${ti.sources_available} threat-intelligence source${ti.sources_available !== 1 ? "s" : ""}`;
  } else {
    tiStatus.textContent = "Threat-intelligence sources unavailable for this check - based on ML analysis only";
  }
}

function renderError(message) {
  document.getElementById("error-message").textContent = message;
  showState("state-error");
}

async function getChildSafeMode() {
  try {
    const stored = await chrome.storage.local.get(CHILD_SAFE_STORAGE_KEY);
    return !!stored[CHILD_SAFE_STORAGE_KEY];
  } catch (e) {
    // chrome.storage unavailable (shouldn't happen with the permission
    // granted, but fail safe to the default OFF rather than throwing).
    return false;
  }
}

async function setChildSafeMode(enabled) {
  try {
    await chrome.storage.local.set({ [CHILD_SAFE_STORAGE_KEY]: enabled });
  } catch (e) {
    // Best-effort persistence only - the toggle still works for the
    // current popup session even if storage write fails.
  }
}

async function analyzeCurrentTab() {
  showState("state-loading");

  let tab;
  try {
    [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  } catch (e) {
    renderError("Could not read the current tab.");
    return;
  }

  if (!tab || !tab.url || !tab.url.startsWith("http")) {
    renderError("This type of page (e.g. a browser settings page) can't be analysed.");
    return;
  }

  const childSafe = await getChildSafeMode();

  try {
    const response = await fetch(BACKEND_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: tab.url, child_safe: childSafe }),
    });

    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      const detail = Array.isArray(body.detail)
        ? body.detail[0]?.msg
        : body.detail;
      renderError(detail || `Backend returned an error (${response.status}).`);
      return;
    }

    const result = await response.json();
    renderResult(result);
  } catch (e) {
    renderError(
      "Couldn't reach the local backend. Is it running at " + BACKEND_URL + "?"
    );
  }
}

async function initChildSafeToggle() {
  const toggle = document.getElementById("child-safe-toggle");
  toggle.checked = await getChildSafeMode();
  toggle.addEventListener("change", async () => {
    await setChildSafeMode(toggle.checked);
    // Re-run the analysis immediately so switching the toggle updates the
    // currently-shown result rather than only affecting the next check.
    analyzeCurrentTab();
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initChildSafeToggle();
  analyzeCurrentTab();
});
