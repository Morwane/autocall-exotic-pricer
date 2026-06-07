"""Monte-Carlo pricing of an Athena-style autocall + vanilla/barrier (for validation).

Athena autocall (the bread-and-butter equity structured product):
  - Notional 100, maturity N years, annual autocall observations.
  - At each obs i: if S(tᵢ) ≥ autocall_barrier·S0 → redeem early at 100·(1 + coupon·i).
  - If it survives to maturity, the investor is short an AMERICAN down-and-in put
    (barrier = protection_barrier, strike = initial), monitored along the daily path:
        knock-in if min S over life ≤ protection_barrier·initial
        not knocked in (or final ≥ initial) → redeem at 100 (capital returned)
        knocked in and final < initial      → redeem at 100·S(T)/initial (1:1 downside)
The barrier is path-monitored (daily), not observed only at maturity.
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
    obs_per_year: int = 1              # autocall observation frequency
    steps_per_year: int = 252          # path-monitoring resolution for the barrier (daily)
    autocall_barrier: float = 1.00     # × initial (FIXED level)
    protection_barrier: float = 0.60   # × initial (FIXED, American down-and-in barrier)
    coupon: float = 0.08               # per year, paid on autocall / scaled by periods elapsed
    final_coupon: bool = False         # pay accrued coupon at maturity if survived & not knocked in

    @property
    def grid_times(self):
        n = self.maturity * self.steps_per_year
        return [(i + 1) / self.steps_per_year for i in range(n)]

    @property
    def obs_indices(self):
        # index in the daily grid for each annual autocall observation
        per = self.steps_per_year // self.obs_per_year
        return [(k + 1) * per - 1 for k in range(self.maturity * self.obs_per_year)]


@dataclass
class Market:
    r: float = 0.03
    q: float = 0.02
    sigma: float = 0.20


def price_autocall(prod: Autocall, mkt: Market, n_paths=60_000, seed=0):
    grid = prod.grid_times
    S = simulate_gbm(prod.S0, mkt.r, mkt.q, mkt.sigma, grid, n_paths, seed)  # daily path
    n = S.shape[0]
    ac_lvl = prod.autocall_barrier * prod.initial          # FIXED levels (off inception fixing)
    pb_lvl = prod.protection_barrier * prod.initial
    coupon_per = prod.coupon / prod.obs_per_year
    obs_idx = prod.obs_indices
    running_min = np.minimum.accumulate(S, axis=1)         # path min up to each step (for knock-in)

    pv = np.zeros(n)
    alive = np.ones(n, dtype=bool)
    ac_date = np.full(n, np.nan)
    ac_count = np.zeros(len(obs_idx))                      # autocall probability by observation

    for j, gi in enumerate(obs_idx):
        t = grid[gi]
        trig = alive & (S[:, gi] >= ac_lvl)
        pv[trig] = 100.0 * (1.0 + coupon_per * (j + 1)) * np.exp(-mkt.r * t)
        ac_date[trig] = t
        ac_count[j] = trig.mean()
        alive &= ~trig

    # survivors to maturity — short AMERICAN down-and-in put (barrier monitored on the path)
    T = grid[-1]
    final = S[:, -1]
    surv = alive
    knocked_in = surv & (running_min[:, -1] <= pb_lvl)     # breached anytime over life
    loss = knocked_in & (final < prod.initial)             # DI put in the money
    safe = surv & ~loss
    final_cpn = (1.0 + prod.coupon * prod.maturity) if prod.final_coupon else 1.0
    pv[safe] = 100.0 * final_cpn * np.exp(-mkt.r * T)
    pv[loss] = 100.0 * (final[loss] / prod.initial) * np.exp(-mkt.r * T)   # 1:1 downside
    ac_date[surv] = T

    return {
        "price": float(pv.mean()), "se": float(pv.std(ddof=1) / np.sqrt(n)),
        "autocall_prob_by_date": ac_count, "total_autocall_prob": float(ac_count.sum()),
        "prob_capital_loss": float(loss.mean()), "prob_knock_in": float(knocked_in.mean()),
        "expected_life": float(np.nanmean(ac_date)), "pv_paths": pv,
    }


def greeks(prod: Autocall, mkt: Market, n_paths=40_000, seed=0):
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
