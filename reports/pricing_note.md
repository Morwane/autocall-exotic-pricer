# Athena Autocall — Pricing Note

Product: S0=100, 3y, annual autocall@100%, protection@60%, coupon 8%/y.
Market: r=3.0%, q=2.0%, vol=20%.

## Result
- **Fair value ≈ 98.02** per 100 notional (MC SE 0.03).
- Total autocall probability **66%**; expected life **1.9y**; probability of capital loss **7%**.
- **Negative vega**: the investor is short volatility (short a down-and-in put) — long-vol hurts them.

## Engine validation
- MC 1y ATM call converges to Black-Scholes (8.266); see `mc_convergence.png`.
- Down-and-in + down-and-out put = vanilla put (barrier parity, tested).

## Method
Risk-neutral GBM, antithetic variates, common random numbers for stable bump greeks. Autocall payoff: early redemption with accrued coupon at the first observation above the autocall level; at maturity, capital returned above the protection barrier, else 1:1 downside.

## Validation against IPA
`scripts/validate_against_ipa.py` prices the vanilla/barrier building blocks with LSEG's IPA engine and compares to this MC implementation (run with an active Workspace session).

## Limitations
- Flat Black-Scholes vol (no smile/skew or local-stochastic vol); deterministic rates/dividends.
- Discrete daily barrier monitoring; research/education only, not a trading system.