# Liability-Aware Portfolio Analytics

**Roles:** Quantitative Analyst / Portfolio Analytics (PGIM SCG-style, BlackRock client/product)

Multi-asset ETF book + annuity liability → block-bootstrap surplus scenarios, rate stress, Brinson + factor attribution.

```bash
python quantitative-analyst/01_qa_portfolio_alm/scripts/run_mvp.py
streamlit run quantitative-analyst/01_qa_portfolio_alm/app/dashboard.py
pytest quantitative-analyst/01_qa_portfolio_alm/tests -q
```


## GitHub / Streamlit

Repo: `https://github.com/MunjPatel/qa-portfolio-alm`

```bash
pip install -r requirements.txt
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

Streamlit Cloud: main file `app/dashboard.py`. Dashboard reads `outputs/` artifacts
(committed for demo). Re-run MVP locally to refresh; never commit `.env`.
