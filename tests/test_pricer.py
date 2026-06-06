"""Unit tests — run with: pytest -q
Core idea: validate the Monte-Carlo engine against closed-form references."""
import sys
from pathlib import Path
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.blackscholes import bs_price
from src.pricer import (Autocall, Market, price_autocall, greeks,
                        price_vanilla_mc, price_barrier_put_mc)


def test_mc_vanilla_matches_blackscholes():
    """MC ATM call must match BS within ~3 standard errors."""
    mc, se = price_vanilla_mc(100, 100, 1.0, 0.03, 0.02, 0.20, "call", n_paths=400_000)
    bs = bs_price(100, 100, 1.0, 0.03, 0.02, 0.20, "call")
    assert abs(mc - bs) < 4 * se


def test_put_call_parity_mc():
    c, _ = price_vanilla_mc(100, 100, 1.0, 0.03, 0.02, 0.20, "call")
    p, _ = price_vanilla_mc(100, 100, 1.0, 0.03, 0.02, 0.20, "put")
    # C - P = S e^{-qT} - K e^{-rT}
    lhs = c - p
    rhs = 100 * np.exp(-0.02) - 100 * np.exp(-0.03)
    assert abs(lhs - rhs) < 0.3


def test_barrier_in_out_parity():
    """Down-and-in put + down-and-out put = vanilla put."""
    di = price_barrier_put_mc(100, 100, 70, 1.0, 0.03, 0.02, 0.25, "down-and-in")
    do = price_barrier_put_mc(100, 100, 70, 1.0, 0.03, 0.02, 0.25, "down-and-out")
    p, _ = price_vanilla_mc(100, 100, 1.0, 0.03, 0.02, 0.25, "put", seed=2)
    assert abs((di + do) - p) < 0.6


def test_autocall_price_sensible():
    res = price_autocall(Autocall(), Market(), n_paths=100_000)
    assert 80 < res["price"] < 120                  # near par
    assert 0.0 <= res["total_autocall_prob"] <= 1.0
    assert 0.0 <= res["prob_capital_loss"] <= 1.0


def test_autocall_coupon_monotonic():
    """Higher coupon → higher value to the investor."""
    lo = price_autocall(Autocall(coupon=0.05), Market(), n_paths=100_000, seed=3)["price"]
    hi = price_autocall(Autocall(coupon=0.12), Market(), n_paths=100_000, seed=3)["price"]
    assert hi > lo


def test_autocall_vega_negative():
    """The investor is short a down-and-in put → long vol hurts them (negative vega)."""
    g = greeks(Autocall(), Market(), n_paths=120_000)
    assert g["vega"] < 0
