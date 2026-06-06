"""Closed-form Black-Scholes vanilla pricing & greeks — the reference used to
validate the Monte-Carlo engine."""
import numpy as np
from scipy.stats import norm


def bs_price(S, K, T, r, q, sigma, cp="call"):
    if T <= 0 or sigma <= 0:
        intrinsic = max(S - K, 0) if cp == "call" else max(K - S, 0)
        return intrinsic
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if cp == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_greeks(S, K, T, r, q, sigma, cp="call"):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf = norm.pdf(d1)
    delta = np.exp(-q * T) * (norm.cdf(d1) if cp == "call" else norm.cdf(d1) - 1)
    gamma = np.exp(-q * T) * pdf / (S * sigma * np.sqrt(T))
    vega = S * np.exp(-q * T) * pdf * np.sqrt(T) / 100        # per 1 vol point
    return {"delta": delta, "gamma": gamma, "vega": vega}
