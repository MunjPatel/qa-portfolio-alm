from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from attribution import active_vs_60_40, brinson_fachler, rolling_factor_attribution  # noqa: E402
from config import DISC_RATE, N_SCENARIOS, OUTPUTS, SEED, STRATEGIC_W  # noqa: E402
from data import load_asset_returns  # noqa: E402
from liabilities import pv_liabilities, shock_discount_rate  # noqa: E402
from scenarios import block_bootstrap_paths, portfolio_wealth_paths, surplus_distribution  # noqa: E402


def main() -> None:
    out = OUTPUTS
    out.mkdir(parents=True, exist_ok=True)

    print("Loading multi-asset ETF returns...")
    rets = load_asset_returns()
    rets["date"] = pd.to_datetime(rets["date"])
    rets = rets.set_index("date").sort_index()

    pv0 = pv_liabilities()
    assets0 = pv0 * 1.08  # start 108% funded
    print(f"Liability PV=${pv0:.2f}mm | Starting assets=${assets0:.2f}mm")

    print("Running block-bootstrap ESG scenarios...")
    sim = block_bootstrap_paths(rets.reset_index())
    wealth = portfolio_wealth_paths(sim, assets0)
    rng = np.random.default_rng(SEED)
    # Mild rate shocks correlated with bootstrap seed
    rate_shocks = rng.normal(0.0, 0.005, size=N_SCENARIOS)  # ±50bp vol on disc rate level
    surplus = surplus_distribution(wealth, pv0, disc_rate_paths=rate_shocks)
    surplus.to_csv(out / "surplus_scenarios.csv", index=False)

    # Rate stress table
    stress_rows = []
    for bps in (-100, -50, 0, 50, 100, 200):
        dr = shock_discount_rate(DISC_RATE, bps)
        # Approx PV change via duration
        pv_s = pv0 * (1.0 - 8.0 * (dr - DISC_RATE))
        stress_rows.append(
            {
                "rate_shock_bps": bps,
                "liability_pv": pv_s,
                "funded_ratio_spot": assets0 / pv_s,
                "surplus_spot": assets0 - pv_s,
            }
        )
    stress = pd.DataFrame(stress_rows)
    stress.to_csv(out / "rate_stress.csv", index=False)

    # Brinson: last 12m portfolio vs 60/40-like bench weights
    last = rets.tail(12)
    port_ret = {c: float(last[c].sum()) for c in STRATEGIC_W if c in last.columns}
    # Bench: 60 equity / 40 bonds mapped onto sleeves
    bench_w = {
        "US_EQUITY": 0.45,
        "INTL_EQUITY": 0.15,
        "US_IG_CREDIT": 0.15,
        "US_HY_CREDIT": 0.05,
        "US_TREASURY": 0.15,
        "REAL_ESTATE": 0.05,
    }
    bench_ret = {c: float(last[c].sum()) for c in bench_w if c in last.columns}
    bf = brinson_fachler(STRATEGIC_W, bench_w, port_ret, bench_ret)
    bf.to_csv(out / "brinson_last_12m.csv", index=False)

    fac = rolling_factor_attribution(rets, STRATEGIC_W)
    fac.to_csv(out / "factor_attribution.csv", index=False)

    cmp_ = active_vs_60_40(rets)
    pd.Series(cmp_).to_csv(out / "vs_60_40.csv")

    # Surplus summary stats
    s = surplus["surplus"]
    meta = {
        "n_scenarios": int(len(surplus)),
        "pv_liabilities": pv0,
        "assets0": assets0,
        "funded0": assets0 / pv0,
        "surplus_p5": float(np.percentile(s, 5)),
        "surplus_p50": float(np.percentile(s, 50)),
        "surplus_p95": float(np.percentile(s, 95)),
        "prob_underfunded": float((surplus["funded_ratio"] < 1.0).mean()),
        "strat_sharpe": cmp_["strat_sharpe"],
        "b6040_sharpe": cmp_["b6040_sharpe"],
        "active_ann": cmp_["active_ann"],
        "brinson_total_active": float(bf["total"].sum()),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pd.Series(meta).to_csv(out / "summary.csv")

    memo = f"""# Research Memo — Liability-Aware Portfolio Analytics

## Hypothesis / job
A liability-aware multi-asset book should be judged on **surplus / funded-status risk**, not asset Sharpe alone. Factor and Brinson attribution explain what moved the ALM metrics.

## Design
- Assets: ETF proxies (SPY, ACWX, LQD, HYG, IEF, VNQ), strategic weights tilted to IG/Treasury
- Liabilities: {meta['pv_liabilities']:.1f} level annuity PV at {DISC_RATE:.2%} (duration≈8 stress)
- ESG: {N_SCENARIOS} block-bootstrap monthly paths, 5y horizon
- Attribution: Brinson–Fachler (12m) + rolling equity/rate/credit factor decomposition

## Results
- Starting funded ratio: **{meta['funded0']:.3f}**
- Terminal surplus P5 / P50 / P95: **{meta['surplus_p5']:.2f} / {meta['surplus_p50']:.2f} / {meta['surplus_p95']:.2f}**
- P(underfunded) at horizon: **{meta['prob_underfunded']:.1%}**
- Strategic Sharpe vs 60/40: **{meta['strat_sharpe']:.2f}** vs **{meta['b6040_sharpe']:.2f}**
- 12m Brinson active total: **{meta['brinson_total_active']:.4f}**

## Limitations
- ETF proxies ≠ private credit / private equity / insurance ALM assets
- Constant discount rate + duration proxy, not full ESG curve simulator
- Block bootstrap preserves local dependence only

## Sources
- Brinson–Fachler attribution; insurance ALM / surplus risk framing (PGIM SCG-style)
- Public ETF history via Yahoo Finance
"""
    (out / "RESEARCH_MEMO.md").write_text(memo, encoding="utf-8")
    print("QA1 portfolio ALM complete →", out)
    print(pd.Series(meta))


if __name__ == "__main__":
    main()
