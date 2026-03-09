"""
ShadowMap AI — Groq Intelligence Engine v3.0
============================================

Generates tactical enforcement briefings using Groq LLMs
(OpenAI-compatible API).

Environment variable required:
    GROQ_API_KEY=gsk_...

Model used:
    llama-3.3-70b-versatile
"""

from __future__ import annotations
import os
import logging
import httpx
from typing import Dict

logger = logging.getLogger("shadowmap.groq")


# -------------------------------------------------------------------
# SYSTEM PROMPT
# -------------------------------------------------------------------

SYSTEM_PROMPT = """
You are a senior environmental intelligence analyst working for
India's Ministry of Mines and State Pollution Control Boards.

Your job is to analyse satellite-derived illegal sand mining
signals and produce short tactical intelligence briefings for
district enforcement officers.

Always follow this exact format:

1. THREAT ASSESSMENT
One sentence describing the illegal mining threat.

2. KEY INDICATORS
3-4 bullet points describing satellite indicators.

3. RECOMMENDED ACTION
Specific enforcement action.

4. OPERATIONAL WINDOW
Best time to conduct enforcement.

5. LEGAL BASIS
Applicable laws (MMDR Act 1957, EPA 1986, NGT Act 2010).

6. ESTIMATED ECONOMIC LOSS
Approximate monthly loss in INR.

Use clear language for field officers.
No disclaimers. No extra text.
"""


# -------------------------------------------------------------------
# GROQ ENGINE
# -------------------------------------------------------------------

class GrokIntelligence:
    """
    Generates enforcement intelligence briefings
    using Groq's OpenAI-compatible API.
    """

    API_URL = "https://api.groq.com/openai/v1/chat/completions"
    MODEL = "llama-3.3-70b-versatile"

    def __init__(self):

        self.api_key = os.getenv("GROQ_API_KEY") or os.getenv("GROK_API_KEY")

        if not self.api_key:
            logger.warning(
                "[GrokIntelligence] GROQ_API_KEY not found — using mock briefings."
            )

    # -------------------------------------------------------------------
    # HOTSPOT BRIEFING
    # -------------------------------------------------------------------

    async def generate_briefing(self, hotspot_data: Dict) -> str:

        if not self.api_key:
            return self._mock_briefing(hotspot_data)

        user_prompt = f"""
Generate a tactical illegal sand mining enforcement briefing.

LOCATION
River: {hotspot_data.get('river', 'Unknown')}
Segment: {hotspot_data.get('segment', 'Unknown')}
Coordinates: {hotspot_data.get('lat',0):.4f}°N {hotspot_data.get('lng',0):.4f}°E

AI RISK MODEL
Risk Score: {hotspot_data.get('risk_score',0):.1f}/100
Confidence: {hotspot_data.get('confidence',0)}%

SATELLITE INDICATORS
Night-light anomaly: {hotspot_data.get('night_light_index','N/A')}
Riverbank erosion rate: {hotspot_data.get('erosion_rate','N/A')} m/yr
Vegetation loss: {hotspot_data.get('veg_loss_pct','N/A')} %
Sediment depletion index: {hotspot_data.get('sediment_loss','N/A')}

ACTIVITY ESTIMATE
Cluster size: {hotspot_data.get('cluster_size','N/A')}
Estimated trucks/day: {hotspot_data.get('est_trucks_daily','N/A')}
Nearest road distance: {hotspot_data.get('road_distance_m','N/A')} m

REGULATORY DATA
Case Reference: {hotspot_data.get('case_ref','N/A')}
District: {hotspot_data.get('district','Unknown')}
State: {hotspot_data.get('state','Unknown')}
"""

        payload = {
            "model": self.MODEL,
            "max_tokens": 2000,
            "temperature": 0.05,
            "top_p": 0.9,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:

            async with httpx.AsyncClient(timeout=30.0) as client:

                r = await client.post(self.API_URL, headers=headers, json=payload)

                r.raise_for_status()

                data = r.json()

                return data["choices"][0]["message"]["content"]

        except httpx.HTTPStatusError as e:

            logger.error(
                f"[GroqIntelligence] API error {e.response.status_code}: {e.response.text}"
            )

            return self._mock_briefing(hotspot_data)

        except Exception as e:

            logger.error(f"[GroqIntelligence] Unexpected error: {e}")

            return self._mock_briefing(hotspot_data)

    # -------------------------------------------------------------------
    # NATIONAL SUMMARY
    # -------------------------------------------------------------------

    async def generate_national_summary(self, summary_data: Dict) -> str:

        if not self.api_key:
            return self._mock_national_summary(summary_data)

        user_prompt = f"""
Generate a national illegal sand mining intelligence summary.

Rivers monitored: {summary_data.get('rivers_monitored',4)}
Critical sites detected: {summary_data.get('critical_sites',0)}
Predicted hotspots (30 days): {summary_data.get('predicted_hotspots_30d',0)}
Active clusters detected: {summary_data.get('clusters_detected',0)}
Estimated annual loss: ₹{summary_data.get('estimated_annual_loss_crore',0)} crore
"""

        payload = {
            "model": self.MODEL,
            "max_tokens": 2000,
            "temperature": 0.05,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }

        headers = {
    "Authorization": f"Bearer {self.api_key}",
    "Content-Type": "application/json",
}

        try:

            async with httpx.AsyncClient(timeout=30) as client:

                r = await client.post(self.API_URL, headers=headers, json=payload)

                r.raise_for_status()

                return r.json()["choices"][0]["message"]["content"]

        except Exception as e:

            logger.error(f"[GroqIntelligence] National summary error: {e}")

            return self._mock_national_summary(summary_data)

    # -------------------------------------------------------------------
    # MOCK FALLBACKS
    # -------------------------------------------------------------------

    @staticmethod
    def _mock_briefing(data: Dict) -> str:

        river = data.get("river", "Unknown River")
        segment = data.get("segment", "Unknown Segment")
        score = data.get("risk_score", 80)

        return f"""
1. THREAT ASSESSMENT
Active illegal sand extraction suspected at {segment}, {river}
with risk score {score}/100.

2. KEY INDICATORS
• Night-time activity detected from VIIRS imagery
• Sediment depletion pattern along riverbank
• Road access within 300 m of extraction zone

3. RECOMMENDED ACTION
Deploy district mining enforcement team and conduct drone inspection.

4. OPERATIONAL WINDOW
Pre-dawn (03:00–05:30 hrs) when truck movement peaks.

5. LEGAL BASIS
MMDR Act 1957 §4 and §21 — illegal extraction without permit.

6. ESTIMATED ECONOMIC LOSS
₹4–8 crore per month if extraction continues.
"""

    @staticmethod
    def _mock_national_summary(data: Dict) -> str:

        return f"""
NATIONAL ILLEGAL MINING SUMMARY

Monitoring {data.get('rivers_monitored',4)} major river systems.

Critical sites detected: {data.get('critical_sites',8)}

Predicted hotspots next 30 days: {data.get('predicted_hotspots_30d',12)}

Estimated annual economic loss:
₹{data.get('estimated_annual_loss_crore',3200)} crore.

Recommended: Deploy state enforcement squads in
Godavari and Krishna basins.
"""