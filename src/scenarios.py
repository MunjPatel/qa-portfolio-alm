"""Block-bootstrap real-world economic scenario generator on asset returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import HORIZON_YEARS, N_SCENARIOS, SEED, STRATEGIC_W


def _monthly_matrix(returns: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols = [c for c in STRATEGIC_W if c in returns.columns]
    mat = returns[cols].dropna().values.astype(float)
    return mat, cols


def block_bootstrap_paths(
    returns: pd.DataFrame,
    n_scenarios: int = N_SCENARIOS,
    horizon_years: int = HORIZON_YEARS,
    block: int = 3,
    seed: int = SEED,
) -> dict:
    """
    Sample overlapping blocks of monthly returns to preserve short-run dependence.
    Returns dict with paths shape (n_scenarios, n_months, n_assets), weights, cols.
    """
    mat, cols = _monthly_matrix(returns)
    rng = np.random.default_rng(seed)
    n_months = horizon_years * 12
    n_obs = len(mat)
    if n_obs < block + 5:
        raise ValueError("Not enough history for bootstrap")

    starts = np.arange(0, n_obs - block + 1)
    paths = np.zeros((n_scenarios, n_months, len(cols)))
    for s in range(n_scenarios):
        filled = 0
        while filled < n_months:
            st = int(rng.choice(starts))
            take = min(block, n_months - filled)
            paths[s, filled : filled + take, :] = mat[st : st + take, :]
            filled += take

    w = np.array([STRATEGIC_W[c] for c in cols], dtype=float)
    w = w / w.sum()
    return {"paths": paths, "weights": w, "assets": cols, "n_months": n_months}


def portfolio_wealth_paths(sim: dict, initial_assets: float) -> np.ndarray:
    """Compound strategic-weight portfolio; return wealth at each month (n_scen, n_months)."""
    paths, w = sim["paths"], sim["weights"]
    port_ret = paths @ w  # (n_scen, n_months)
    wealth = initial_assets * np.cumprod(1.0 + port_ret, axis=1)
    return wealth


def surplus_distribution(
    wealth: np.ndarray,
    pv_liab: float,
    disc_rate_paths: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Terminal surplus = terminal wealth - liability PV.
    Optional rate paths scale liability PV (duration proxy ≈ 8).
    """
    terminal = wealth[:, -1]
    if disc_rate_paths is None:
        liab = np.full_like(terminal, pv_liab)
    else:
        # Rough DV01: 1bp rate up → PV down by duration*PV*1e-4
        duration = 8.0
        liab = pv_liab * (1.0 - duration * disc_rate_paths)
    surplus = terminal - liab
    funded = terminal / liab
    return pd.DataFrame(
        {
            "terminal_assets": terminal,
            "liability_pv": liab,
            "surplus": surplus,
            "funded_ratio": funded,
        }
    )
