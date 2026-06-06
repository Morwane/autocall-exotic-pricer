"""Geometric Brownian Motion path simulation (antithetic, seeded) for Monte-Carlo pricing."""
import numpy as np


def simulate_gbm(S0, r, q, sigma, times, n_paths, seed=0, antithetic=True):
    """Simulate S at each observation time under risk-neutral GBM.

    times: increasing list of times (years). Returns array (n_paths, len(times)).
    Antithetic variates + fixed seed → low-variance, reproducible (good for greeks
    via common random numbers)."""
    times = np.asarray(times, float)
    dt = np.diff(np.concatenate([[0.0], times]))
    rng = np.random.default_rng(seed)
    half = n_paths // 2 if antithetic else n_paths
    Z = rng.standard_normal((half, len(times)))
    if antithetic:
        Z = np.concatenate([Z, -Z], axis=0)
    drift = (r - q - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt) * Z
    log_increments = drift + diffusion
    log_paths = np.cumsum(log_increments, axis=1)
    return S0 * np.exp(log_paths)
