from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # local shared/ for standalone + Streamlit Cloud
from shared.plot_theme import COLORS, apply_plotly_theme  # noqa: E402

st.set_page_config(page_title="Liability-Aware Portfolio Analytics", layout="wide")
st.markdown(
    f"<style>.stApp {{ background-color: {COLORS['bg']}; color: {COLORS['text']}; }}</style>",
    unsafe_allow_html=True,
)
st.title("Liability-Aware Portfolio Analytics")
out = ROOT / "outputs"
if not (out / "meta.json").exists():
    st.warning("Run `python 01_qa_portfolio_alm/scripts/run_mvp.py` first.")
    st.stop()

meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
surplus = pd.read_csv(out / "surplus_scenarios.csv")
stress = pd.read_csv(out / "rate_stress.csv")
bf = pd.read_csv(out / "brinson_last_12m.csv")
fac = pd.read_csv(out / "factor_attribution.csv", parse_dates=["date"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Funded (start)", f"{meta['funded0']:.2%}")
c2.metric("P(underfunded)", f"{meta['prob_underfunded']:.1%}")
c3.metric("Surplus P5", f"{meta['surplus_p5']:.1f}")
c4.metric("Active vs 60/40", f"{meta['active_ann']:.2%}")

t1, t2, t3, t4 = st.tabs(["Surplus", "Rate stress", "Attribution", "Memo"])
with t1:
    fig = px.histogram(surplus, x="surplus", nbins=40, title="Terminal surplus distribution")
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)
with t2:
    fig = px.line(stress, x="rate_shock_bps", y="funded_ratio_spot", markers=True, title="Spot funded vs rate shock")
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(stress, use_container_width=True)
with t3:
    fig = px.bar(bf, x="asset", y=["allocation", "selection", "interaction"], barmode="relative", title="Brinson 12m")
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)
    fig = px.area(
        fac.tail(60),
        x="date",
        y=["mkt_contrib", "rate_contrib", "credit_contrib"],
        title="Recent factor contributions",
    )
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)
with t4:
    st.markdown((out / "RESEARCH_MEMO.md").read_text(encoding="utf-8"))
