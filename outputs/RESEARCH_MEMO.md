# Research Memo — Liability-Aware Portfolio Analytics

## Hypothesis / job
A liability-aware multi-asset book should be judged on **surplus / funded-status risk**, not asset Sharpe alone. Factor and Brinson attribution explain what moved the ALM metrics.

## Design
- Assets: ETF proxies (SPY, ACWX, LQD, HYG, IEF, VNQ), strategic weights tilted to IG/Treasury
- Liabilities: 85.9 level annuity PV at 4.50% (duration≈8 stress)
- ESG: 500 block-bootstrap monthly paths, 5y horizon
- Attribution: Brinson–Fachler (12m) + rolling equity/rate/credit factor decomposition

## Results
- Starting funded ratio: **1.080**
- Terminal surplus P5 / P50 / P95: **8.48 / 40.11 / 76.42**
- P(underfunded) at horizon: **1.2%**
- Strategic Sharpe vs 60/40: **0.69** vs **0.71**
- 12m Brinson active total: **-0.0198**

## Limitations
- ETF proxies ≠ private credit / private equity / insurance ALM assets
- Constant discount rate + duration proxy, not full ESG curve simulator
- Block bootstrap preserves local dependence only

## Sources
- Brinson–Fachler attribution; insurance ALM / surplus risk framing (PGIM SCG-style)
- Public ETF history via Yahoo Finance
