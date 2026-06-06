"""Monte-Carlo pricing of an Athena-style autocall + vanilla/barrier (for validation).

Athena autocall (the bread-and-butter equity structured product):
  - Notional 100, maturity N years, annual autocall observations.
  - At each obs i: if S(tᵢ) ≥ autocall_barrier·S0 → redeem early at 100·(1 + coupon·i).
  - If it survives to maturity:
        S(T) ≥ protection_barrier·S0  → redeem at 100 (capital returned)
        S(T) <  protection_barrier·S0  → redeem at 100·S(T)/S0  (1:1 downside)
The investor is long a coupon stream + short a down-and-in put → the classic payoff.
"""
from dataclasses import dataclass, field
import numpy as np

from .mc import simulate_gbm
from .blackscholes import bs_price


@dataclass
class Autocall:
    S0: float = 100.0                  # CURRENT spot (varied to get the value profile)
    initial: float = 100.0             # fixing level at inception (barriers are set off this)
    maturity: int = 3                  # years
    obs_per_year: int = 1
    autocall_barrier: float = 1.00     # × initial (FIXED level)
    protection_barrier: float = 0.60   # × initial (FIXED capital-protection floor)
    coupon: float = 0.08               # per year, paid on autocall / scaled by periods elapsed

    @property
    def times(self):
        n = self.maturity * self.obs_per_year
        return [(i + 1) / self.obs_per_year for i in range(n)]


@dataclass
class Market:
    r: float = 0.03
    q: float = 0.02
    sigma: float = 0.20


def price_autocall(prod: Autocall, mkt: Market, n_paths=200_000, seed=0):
    times = prod.times
    S = simulate_gbm(prod.S0, mkt.r, mkt.q, mkt.sigma, times, n_paths, seed)
    n, m = S.shape
    ac_lvl = prod.autocall_barrier * prod.initial          # FIXED levels (off inception fixing)
    pb_lvl = prod.protection_barrier * prod.initial
    coupon_per = prod.coupon / prod.obs_per_year

    pv = np.zeros(n)
    alive = np.ones(n, dtype=bool)
    ac_date = np.full(n, np.nan)            # redemption time per path (for expected life)
    ac_count = np.zeros(len(times))         # autocall probability by date

    for i, t in enumerate(times):
        trig = alive & (S[:, i] >= ac_lvl)
        payoff = 100.0 * (1.0 + coupon_per * (i + 1))
        pv[trig] = payoff * np.exp(-mkt.r * t)
        ac_date[trig] = t
        ac_count[i] = trig.mean()
        alive &= ~trig

    # survivors to maturity
    T = times[-1]
    final = S[:, -1]
    surv = alive
    above = surv & (final >= pb_lvl)
    below = surv & (final < pb_lvl)
    pv[above] = 100.0 * np.exp(-mkt.r * T)
    pv[below] = 100.0 * (final[below] / prod.initial) * np.exp(-mkt.r * T)   # 1:1 downside off fixing
    ac_date[surv] = T

    price = pv.mean()
    se = pv.std(ddof=1) / np.sqrt(n)
    return {
        "price": float(price), "se": float(se),
        "autocall_prob_by_date": ac_count, "total_autocall_prob": float(ac_count.sum()),
        "prob_capital_loss": float(below.mean()), "expected_life": float(np.nanmean(ac_date)),
        "pv_paths": pv,
    }


def greeks(prod: Autocall, mkt: Market, n_paths=200_000, seed=0):
    """Bump-and-revalue with common random numbers (same seed) → stable greeks."""
    base = price_autocall(prod, mkt, n_paths, seed)["price"]
    # delta: bump S0 ±1% (common random numbers via fixed seed)
    dS = 0.01 * prod.S0
    p_up = price_autocall(_with(prod, S0=prod.S0 + dS), mkt, n_paths, seed)["price"]
    p_dn = price_autocall(_with(prod, S0=prod.S0 - dS), mkt, n_paths, seed)["price"]
    delta = (p_up - p_dn) / (2 * dS)
    gamma = (p_up - 2 * base + p_dn) / (dS ** 2)
    # vega: bump sigma ±1 vol point
    dv = 0.01
    v_up = price_autocall(prod, Market(mkt.r, mkt.q, mkt.sigma + dv), n_paths, seed)["price"]
    v_dn = price_autocall(prod, Market(mkt.r, mkt.q, mkt.sigma - dv), n_paths, seed)["price"]
    vega = (v_up - v_dn) / 2                          # per 1 vol point
    # rho: bump r ±10bp
    dr = 0.001
    r_up = price_autocall(prod, Market(mkt.r + dr, mkt.q, mkt.sigma), n_paths, seed)["price"]
    r_dn = price_autocall(prod, Market(mkt.r - dr, mkt.q, mkt.sigma), n_paths, seed)["price"]
    rho = (r_up - r_dn) / 2 / 10                       # per 10bp
    return {"price": base, "delta": delta, "gamma": gamma, "vega": vega, "rho": rho}


def _with(prod: Autocall, **kw):
    d = dict(prod.__dict__); d.update(kw); return Autocall(**d)


# --- vanilla & barrier via the same MC engine (used by tests for validation) ---
def price_vanilla_mc(S0, K, T, r, q, sigma, cp, n_paths=400_000, seed=1):
    S = simulate_gbm(S0, r, q, sigma, [T], n_paths, seed)[:, -1]
    payoff = np.maximum(S - K, 0) if cp == "call" else np.maximum(K - S, 0)
    pv = payoff * np.exp(-r * T)
    return float(pv.mean()), float(pv.std(ddof=1) / np.sqrt(n_paths))


def price_barrier_put_mc(S0, K, B, T, r, q, sigma, kind, n_steps=252, n_paths=200_000, seed=2):
    """Down-and-in / down-and-out put via path monitoring."""
    times = [(i + 1) * T / n_steps for i in range(n_steps)]
    S = simulate_gbm(S0, r, q, sigma, times, n_paths, seed)
    breached = (S.min(axis=1) <= B)
    payoff = np.maximum(K - S[:, -1], 0)
    if kind == "down-and-in":
        payoff = np.where(breached, payoff, 0.0)
    else:  # down-and-out
        payoff = np.where(breached, 0.0, payoff)
    pv = payoff * np.exp(-r * T)
    return float(pv.mean())
