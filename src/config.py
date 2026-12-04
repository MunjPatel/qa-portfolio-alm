from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CACHE = ROOT / "data" / "cache"
OUTPUTS = ROOT / "outputs"

# Public liquid proxies for a multi-asset book (ETF tickers)
ASSETS = {
    "US_EQUITY": "SPY",
    "INTL_EQUITY": "ACWX",
    "US_IG_CREDIT": "LQD",
    "US_HY_CREDIT": "HYG",
    "US_TREASURY": "IEF",
    "REAL_ESTATE": "VNQ",
}

# Strategic weights (sum=1) — liability-aware tilt: more IG/Treasury than 60/40
STRATEGIC_W = {
    "US_EQUITY": 0.28,
    "INTL_EQUITY": 0.10,
    "US_IG_CREDIT": 0.22,
    "US_HY_CREDIT": 0.08,
    "US_TREASURY": 0.25,
    "REAL_ESTATE": 0.07,
}

# Simple liability: level annuity-like cashflows (annual), discounted at constant rate
LIABILITY_ANNUAL = 8.0  # $mm per year
LIABILITY_YEARS = 15
DISC_RATE = 0.045
N_SCENARIOS = 500
HORIZON_YEARS = 5
SEED = 7
