from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from attribution import brinson_fachler  # noqa: E402
from liabilities import pv_liabilities  # noqa: E402


def test_pv_positive():
    assert pv_liabilities() > 0


def test_brinson_sums_to_active():
    pw = {"A": 0.6, "B": 0.4}
    bw = {"A": 0.5, "B": 0.5}
    pr = {"A": 0.10, "B": 0.02}
    br = {"A": 0.08, "B": 0.03}
    df = brinson_fachler(pw, bw, pr, br)
    active = sum(pw[a] * pr[a] for a in pw) - sum(bw[a] * br[a] for a in bw)
    assert abs(df["total"].sum() - active) < 1e-10
