"""Brinson-Fachler allocation/selection + simple factor attribution."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import STRATEGIC_W


def brinson_fachler(
    port_w: dict[str, float],
    bench_w: dict[str, float],
    port_ret: dict[str, float],
    bench_ret: dict[str, float],
) -> pd.DataFrame:
    """
    Single-period BF attribution.
    Allocation = (wp - wb) * (rb - R_b)
    Selection  = wb * (rp - rb)
    Interaction= (wp - wb) * (rp - rb)
    """
    assets = sorted(set(port_w) | set(bench_w))
    Rb = sum(bench_w.get(a, 0.0) * bench_ret.get(a, 0.0) for a in assets)
    rows = []
    for a in assets:
        wp, wb = port_w.get(a, 0.0), bench_w.get(a, 0.0)
        rp, rb = port_ret.get(a, 0.0), bench_ret.get(a, 0.0)
        alloc = (wp - wb) * (rb - Rb)
        selec = wb * (rp - rb)
        inter = (wp - wb) * (rp - rb)
        rows.append(
            {
                "asset": a,
                "allocation": alloc,
                "selection": selec,
                "interaction": inter,
                "total": alloc + selec + inter,
            }
        )
    df = pd.DataFrame(rows)
    return df


def rolling_factor_attribution(returns: pd.DataFrame, port_w: dict[str, float]) -> pd.DataFrame:
    """
    Regress portfolio excess vs equal-weight market of assets + rate proxy (Treasury).
    Uses expanding OLS betas for a transparent QA-style decomposition.
    """
    cols = [c for c in port_w if c in returns.columns]
    w = np.array([port_w[c] for c in cols], dtype=float)
    w = w / w.sum()
    r = returns[cols].dropna()
    port = (r.values * w).sum(axis=1)
    mkt = r.mean(axis=1)
    rates = r["US_TREASURY"] if "US_TREASURY" in r.columns else r.iloc[:, -1]
    credit = r["US_IG_CREDIT"] - rates if "US_IG_CREDIT" in r.columns else r.iloc[:, 0] - rates

    # Rolling 36m attribution contributions ≈ beta * factor
    out = []
    window = 36
    for i in range(window, len(r)):
        y = port[i - window : i]
        X = np.column_stack(
            [
                np.ones(window),
                mkt.values[i - window : i],
                rates.values[i - window : i],
                credit.values[i - window : i],
            ]
        )
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        f_mkt, f_rate, f_cred = mkt.values[i], rates.values[i], credit.values[i]
        out.append(
            {
                "date": r.index[i] if isinstance(r.index, pd.DatetimeIndex) else r.iloc[i].name,
                "port_ret": float(port[i]),
                "alpha": float(beta[0]),
                "mkt_contrib": float(beta[1] * f_mkt),
                "rate_contrib": float(beta[2] * f_rate),
                "credit_contrib": float(beta[3] * f_cred),
            }
        )
    return pd.DataFrame(out)


def active_vs_60_40(returns: pd.DataFrame) -> dict[str, float]:
    """Compare strategic book vs classic 60/40 over full sample."""
    eq_cols = [c for c in ("US_EQUITY", "INTL_EQUITY") if c in returns.columns]
    bond_cols = [c for c in ("US_TREASURY", "US_IG_CREDIT") if c in returns.columns]
    r = returns.dropna()
    w = np.array([STRATEGIC_W[c] for c in STRATEGIC_W if c in r.columns])
    cols = [c for c in STRATEGIC_W if c in r.columns]
    w = w / w.sum()
    strat = (r[cols].values * w).sum(axis=1)
    eq = r[eq_cols].mean(axis=1) if eq_cols else r.iloc[:, 0]
    bond = r[bond_cols].mean(axis=1) if bond_cols else r.iloc[:, -1]
    b6040 = 0.6 * eq + 0.4 * bond
    return {
        "strat_ann": float(strat.mean() * 12),
        "b6040_ann": float(b6040.mean() * 12),
        "strat_vol": float(strat.std(ddof=1) * np.sqrt(12)),
        "b6040_vol": float(b6040.std(ddof=1) * np.sqrt(12)),
        "strat_sharpe": float(strat.mean() / strat.std(ddof=1) * np.sqrt(12)),
        "b6040_sharpe": float(b6040.mean() / b6040.std(ddof=1) * np.sqrt(12)),
        "active_ann": float((strat - b6040).mean() * 12),
    }
