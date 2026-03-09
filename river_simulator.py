"""
ShadowMap AI — River Collapse Simulator  v2.0
===============================================
Physics-based differential equation model for predicting river morphological
collapse timelines caused by illegal sand mining.

Model Overview
--------------
Based on the Lane (1955) equilibrium equation and Schumm (1963) channel
morphology relationships, adapted for Indian river conditions.

Key variables
-------------
- W(t) : river width in metres
- D(t) : thalweg depth in metres  
- S(t) : sediment load (relative, dimensionless)
- V(t) : vegetation cover fraction (0–1)
- Q(t) : discharge proxy (normalized)

Differential equations (simplified)
-------------------------------------
dW/dt = -k_w * E(t) * (1 - V(t))       [width narrows with erosion + veg loss]
dD/dt = +k_d * E(t) - k_s * S(t)       [depth deepens with erosion, fills with sediment]
dS/dt = k_e * E(t) - k_r * S(t) * Q(t) [sediment accumulates, flushed by discharge]
dV/dt = -k_v * E(t) * (1 - V(t))       [vegetation lost faster at banks]

Where E(t) = erosion rate as function of mining intensity

Output
------
12-month projection with:
- river_width_m       : channel width (m)
- thalweg_depth_m     : centre-line depth (m)
- sediment_load       : relative sediment (0–1)
- vegetation_cover    : fraction (0–1)
- flood_risk          : HIGH / MODERATE / LOW
- bridge_risk_score   : 0–100
- collapse_month      : predicted month of critical threshold breach
"""

from __future__ import annotations
import math
from typing import Dict, List, Optional


# ── Physical constants (calibrated to Indian peninsular rivers) ───────────────

K_W = 0.018   # Width erosion coefficient (m/yr per unit E)
K_D = 0.009   # Depth change coefficient
K_S = 0.012   # Sediment accumulation coefficient
K_R = 0.008   # Sediment flushing coefficient
K_V = 0.015   # Vegetation loss coefficient
K_E = 0.020   # Erosion-to-sediment transfer coefficient

CRITICAL_WIDTH  = 30.0    # metres — channel width below which bridge risk is HIGH
CRITICAL_DEPTH  = 1.2     # metres — depth above which flood risk increases
CRITICAL_SEDIMENT = 0.70  # fraction — above this sediment load = severe impact


# ═══════════════════════════════════════════════════════════════════════════════

def simulate_river(
    width: float,
    erosion: float,
    sediment: float,
    depth: float = 3.5,
    vegetation: float = 0.65,
    discharge_factor: float = 1.0,
    months: int = 12,
) -> List[Dict]:
    """
    Run the physics-based river collapse simulation.

    Parameters
    ----------
    width         : initial river width (metres)
    erosion       : current erosion rate (m/year)
    sediment      : current sediment loss relative score (0–1)
    depth         : initial thalweg depth (metres)
    vegetation    : initial vegetation cover fraction (0–1)
    discharge_factor : monsoon/dry season factor (1.0 = average)
    months        : simulation horizon in months

    Returns
    -------
    List of monthly state dicts.
    """
    W = float(width)
    D = float(depth)
    S = float(sediment)
    V = float(vegetation)
    E = float(erosion)         # erosion in m/year → m/month
    Q = float(discharge_factor)

    # Convert annual erosion rate to monthly
    E_monthly = E / 12.0

    # Seasonal discharge pattern (Indian rivers — low Dec–May, high Jun–Nov)
    SEASONAL_Q = [0.60, 0.55, 0.60, 0.70, 0.80, 1.40,
                  1.80, 1.90, 1.70, 1.30, 0.90, 0.70]

    timeline = []
    collapse_month: Optional[int] = None

    for month in range(months):
        q_seasonal = Q * SEASONAL_Q[month % 12]

        # Differential updates (Euler integration, Δt = 1 month)
        dW = -K_W * E_monthly * (1 - V) * W / max(W, 1)
        dD = +K_D * E_monthly - K_S * S
        dS = +K_E * E_monthly - K_R * S * q_seasonal
        dV = -K_V * E_monthly * V

        W = max(5.0,  W + dW)
        D = max(0.3,  D + dD)
        S = max(0.0,  min(1.0, S + dS))
        V = max(0.02, min(1.0, V + dV))

        # Derived indicators
        flood_flag   = D > CRITICAL_DEPTH or S > CRITICAL_SEDIMENT
        bridge_risk  = min(100, max(0, int(
            (1 - W / max(width, 1)) * 60 +     # width reduction factor
            S * 25 +                            # sediment contribution
            (D - depth) / max(depth, 0.1) * 15  # depth change
        )))
        flood_risk   = "HIGH" if flood_flag and bridge_risk > 60 else \
                       "MODERATE" if flood_flag else "LOW"

        # Collapse detection: < 40% of original width or sediment > 80%
        if collapse_month is None:
            if W < 0.40 * width or S > 0.80:
                collapse_month = month

        timeline.append({
            "month":              month,
            "month_label":        _month_label(month),
            "river_width_m":      round(W, 2),
            "thalweg_depth_m":    round(D, 2),
            "sediment_load":      round(S, 3),
            "vegetation_cover":   round(V, 3),
            "flood_risk":         flood_risk,
            "bridge_risk_score":  bridge_risk,
            "width_reduction_pct": round((1 - W / max(width, 1)) * 100, 1),
            "ecosystem_damage_pct": round((1 - V) * 100, 1),
            "discharge_factor":   round(q_seasonal, 2),
        })

    return timeline


def simulate_with_intervention(
    width: float,
    erosion: float,
    sediment: float,
    intervention_month: int = 3,
    months: int = 12,
) -> Dict:
    """
    Compare two scenarios: BAU (business-as-usual) vs. intervention
    (enforcement at intervention_month reduces erosion by 80%).
    """
    bau          = simulate_river(width, erosion, sediment, months=months)
    erosion_post = erosion * 0.20   # 80% reduction after raid

    # Build intervention scenario
    pre   = simulate_river(width, erosion, sediment, months=intervention_month)
    state = pre[-1] if pre else {}
    post  = simulate_river(
        width=state.get("river_width_m", width),
        erosion=erosion_post,
        sediment=state.get("sediment_load", sediment),
        depth=state.get("thalweg_depth_m", 3.5),
        vegetation=state.get("vegetation_cover", 0.65),
        months=months - intervention_month,
    )
    intervention_series = pre + post

    return {
        "bau_scenario":           bau,
        "intervention_scenario":  intervention_series,
        "intervention_month":     intervention_month,
        "width_saved_m":          round(bau[-1]["river_width_m"] - intervention_series[-1]["river_width_m"], 2) * -1,
        "bridge_risk_reduction":  bau[-1]["bridge_risk_score"] - intervention_series[-1]["bridge_risk_score"],
        "vegetation_saved_pct":   round((intervention_series[-1]["vegetation_cover"] - bau[-1]["vegetation_cover"]) * 100, 1),
        "recommendation":         f"Enforcement at month {intervention_month} reduces bridge risk by "
                                  f"{bau[-1]['bridge_risk_score'] - intervention_series[-1]['bridge_risk_score']} points.",
    }


def assess_collapse_risk(
    width: float,
    erosion: float,
    sediment: float,
) -> Dict:
    """
    Quick collapse risk assessment returning key metrics and alerts.
    Used by the /river/predict-collapse API endpoint.
    """
    timeline = simulate_river(width, erosion, sediment, months=24)

    collapse_month = next(
        (t["month"] for t in timeline if t["river_width_m"] < 0.4 * width or t["sediment_load"] > 0.8),
        None,
    )

    peak_bridge_risk = max(t["bridge_risk_score"] for t in timeline)
    final            = timeline[-1]

    severity = (
        "CRITICAL" if collapse_month and collapse_month < 6  else
        "HIGH"     if collapse_month and collapse_month < 12 else
        "MODERATE" if peak_bridge_risk > 55                  else "LOW"
    )

    return {
        "severity":            severity,
        "collapse_month":      collapse_month,
        "collapse_label":      _month_label(collapse_month) if collapse_month else "None predicted",
        "peak_bridge_risk":    peak_bridge_risk,
        "final_width_m":       final["river_width_m"],
        "final_sediment":      final["sediment_load"],
        "flood_risk_6mo":      timeline[5]["flood_risk"] if len(timeline) > 5 else "N/A",
        "width_loss_pct":      round((1 - final["river_width_m"] / max(width, 1)) * 100, 1),
        "infrastructure_at_risk": _infrastructure_alert(peak_bridge_risk, collapse_month),
        "timeline_12mo":       timeline[:12],
    }


# ── Private helpers ────────────────────────────────────────────────────────────

def _month_label(month: Optional[int]) -> str:
    if month is None:
        return "N/A"
    MONTHS = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]
    import datetime as dt
    base = dt.datetime.utcnow()
    idx  = (base.month - 1 + month) % 12
    yr   = base.year + (base.month - 1 + month) // 12
    return f"{MONTHS[idx]} {yr}"


def _infrastructure_alert(bridge_risk: int, collapse_month: Optional[int]) -> List[str]:
    alerts = []
    if bridge_risk > 70:
        alerts.append("⚠ Bridge / weir foundations at risk — structural survey recommended")
    if bridge_risk > 50:
        alerts.append("⚠ Irrigation canal intake may be compromised by sediment shift")
    if collapse_month and collapse_month < 6:
        alerts.append("🚨 Critical channel narrowing predicted within 6 months")
    if not alerts:
        alerts.append("✓ No immediate infrastructure threat identified")
    return alerts
