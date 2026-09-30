"""
api.py
------
FastAPI backend - Objective O2 from the proposal ("design and implement
a FastAPI backend... completing integration with Google Safe Browsing,
VirusTotal, and PhishTank APIs by Week 12") and the "Backend & API
Development" node on the Gantt chart (weeks 5-8).

This phase implements the ML classification + explainability side of the
backend. Threat-intelligence API integration (Google Safe Browsing,
VirusTotal, PhishTank) is the next Gantt phase and is not yet wired in -
see risk_scoring.py's combine_scores() for exactly where it will plug in.

RUN LOCALLY
-----------
From the project root:
    uvicorn src.api:app --reload --port 8000

Then either:
  - open http://127.0.0.1:8000/docs for the interactive Swagger UI
    (lets you try requests directly in the browser - good for a demo), or
  - send a request directly:
      curl -X POST http://127.0.0.1:8000/analyze \
           -H "Content-Type: application/json" \
           -d '{"url": "https://example.com"}'

The first request after starting the server will be slower than the rest
(models are loaded into memory on first use - see inference.py) - later
requests reuse the already-loaded model, matching the ~2-second target
from Architecture Overview Section 2.1.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, HttpUrl

from inference import analyze_url

app = FastAPI(
    title="Phishing Trust Extension API",
    description="Real-time, explainable website trust assessment.",
    version="0.1.0",
)

# The Chrome extension (Manifest V3, a later Gantt phase) will call this
# API from a browser extension context, which counts as a different
# origin - CORS must allow it or every request will be silently blocked
# by the browser. Wide open ("*") is fine for local development; this
# should be narrowed to the extension's actual origin before any public
# deployment (worth a line in the Ethical/Legal/Risk section if this
# project reaches that stage).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    # HttpUrl rejects malformed input (missing scheme, spaces, no valid
    # host, etc.) at the API boundary with a clear 422 error, rather than
    # silently passing nonsense through to the model - which was tested
    # and confirmed to otherwise return a confident (and meaningless)
    # "safe" result for garbage input like "not a url $$$".
    url: HttpUrl = Field(..., examples=["https://example.com"], description="The URL to assess.")
    child_safe: bool = Field(
        False,
        description=(
            "If true, applies the stricter child-safe risk thresholds and a "
            "short, plain-language explanation_text intended for a younger "
            "or less experienced user, instead of the standard scoring "
            "profile (see risk_scoring.py / explanation_text.py)."
        ),
    )


class TopFactor(BaseModel):
    feature: str
    value: float
    shap_contribution: float


class ThreatIntelligenceInfo(BaseModel):
    used: bool = Field(..., description="Whether any external threat-intelligence source had data for this URL.")
    blacklist_override: bool = Field(
        ..., description="True if a high-confidence blacklist hit forced a high_risk verdict regardless of the ML score."
    )
    sources_available: int = Field(..., description="How many of the 3 external sources (Google Safe Browsing, VirusTotal, PhishTank) returned data.")


class AnalyzeResponse(BaseModel):
    url: str
    trust_score: int = Field(..., description="0 (certainly phishing) to 100 (certainly legitimate).")
    risk_level: str = Field(..., description="'safe', 'caution', or 'high_risk'.")
    phishing_probability: float
    threat_intelligence: ThreatIntelligenceInfo
    explanation_text: str = Field(
        ..., description="Plain-English explanation generated from the top SHAP factors."
    )
    top_factors: list[TopFactor] = Field(
        ..., description="Top SHAP-contributing features behind this specific prediction."
    )
    child_safe: bool = Field(..., description="Whether the child-safe scoring/explanation profile was applied to this result.")


@app.get("/health")
def health():
    """Simple liveness check - useful for the Chrome extension to confirm
    the backend is reachable before submitting a real analysis request."""
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest):
    try:
        return analyze_url(str(request.url), child_safe=request.child_safe)
    except FileNotFoundError as e:
        # Models not trained/present - a setup problem, not a bad request.
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")
