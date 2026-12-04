"""Simple insurance-like liability PV and funded status."""

from __future__ import annotations

import numpy as np

from config import DISC_RATE, LIABILITY_ANNUAL, LIABILITY_YEARS


def liability_cashflows(annual: float = LIABILITY_ANNUAL, years: int = LIABILITY_YEARS) -> np.ndarray:
    return np.full(years, annual, dtype=float)


def pv_liabilities(
    cashflows: np.ndarray | None = None,
    disc_rate: float = DISC_RATE,
) -> float:
    cf = liability_cashflows() if cashflows is None else cashflows
    t = np.arange(1, len(cf) + 1)
    return float(np.sum(cf / (1.0 + disc_rate) ** t))


def shock_discount_rate(base: float, shock_bps: float) -> float:
    return base + shock_bps / 10000.0
