# Autocall Exotic Pricer

> A Monte-Carlo pricer for **Athena-style autocallable structured notes** (the bread-and-butter of equity-derivatives desks) — with full greeks, autocall analytics, a **Black-Scholes-validated** MC engine, and an **LSEG IPA** cross-check.

![Autocall value vs spot](docs/assets/price_vs_spot.png)

## Why this project matters

Autocalls are the most-sold equity structured product. Pricing one means understanding what the investor really holds: **a stream of conditional coupons + a short down-and-in put**. This repo prices that payoff from scratch, computes its risk (including the tell-tale **negative vega**), and — crucially — **validates the engine** against closed-form Black-Scholes (automated in the test suite), with a script to cross-check the vanilla building blocks against LSEG's institutional IPA pricer.

## The product (Athena autocall)

- Notional 100, 3-year maturity, **annual** autocall observations.
- At each observation: if spot ≥ **autocall barrier (100%)** → redeem early at `100·(1 + coupon·years)`.
- At maturity, if never autocalled:
  - spot ≥ **protection barrier (60%)** → capital returned (100),
  - spot < 60% → **1:1 downside** (`100·spot/initial`).
- Coupon 8%/year.

## Results (r=3%, q=2%, vol=20%)

| Metric | Value |
|--------|:-----:|
| **Fair value** | **≈ 96.3** / 100 |
| Total autocall probability | 66% |
| Expected life | 1.9 years |
| Barrier knock-in (path-monitored) | 13.6% |
| Probability of capital loss | 13.6% |
| Delta | **+0.48** (long the underlying) |
| **Vega** | **−0.80 / vol pt** (short volatility) |

![How the autocall works](docs/assets/sample_paths.png)
![Autocall probability](docs/assets/autocall_probability.png)
![Greeks profile](docs/assets/greeks_profile.png)

The risk signature is textbook: **positive delta** (long equity) and a **strongly negative vega** (the investor is short the down-and-in put, so rising volatility hurts them). The 60% barrier is **monitored along the daily path** (American knock-in), not just at maturity — which is why the capital-loss probability (13.6%) is roughly double a maturity-only check. The payoff distribution shows the characteristic left tail:

![Payoff distribution](docs/assets/payoff_distribution.png)

## Desk view — what the client buys & issuer margin

The product prices at a **fair value of ≈ 96.3 vs par 100**, i.e. an **issuer margin of ~3.7 points** — the desk's compensation for structuring, hedging and distribution. The investor is effectively **long a conditional coupon stream and short an American down-and-in put**: they *sell* crash protection (negative vega) for an above-market coupon.

Fair-value sensitivity — higher vol lowers it (short the put), higher coupon raises it, a deeper protection barrier raises it:

![Sensitivity](docs/assets/sensitivity_table.png)

**Skew impact (why flat vol is optimistic).** The embedded short is a **60%-strike down-and-in put** — deep OTM. Under the equity index **volatility skew**, that strike trades several points *above* ATM vol (often ~+5–8 vol pts). Re-reading the table at a skew-consistent downside vol (~25%) gives a fair value several points below the **96.3 at flat 20%** — so even this path-monitored, flat-vol model still **overstates fair value** (and understates the put the investor is short). A production desk prices the downside on the **full skew / a local-stochastic-vol model**; this MC uses flat Black-Scholes and is therefore an upper bound on fair value — stated openly.

## Engine validation (the credibility layer)

A pricer is only as good as its validation. This MC engine is checked against references:

- **Monte-Carlo → Black-Scholes**: the 1y ATM call converges to the closed-form price as paths increase.
- **Barrier parity**: down-and-in put + down-and-out put = vanilla put (tested).
- **LSEG IPA cross-check**: `scripts/validate_against_ipa.py` prices the vanilla building blocks with LSEG's bank-grade IPA engine for a live side-by-side sanity check.

![MC convergence](docs/assets/mc_convergence.png)

## Method

Risk-neutral GBM with **antithetic variates** and **common random numbers** (fixed seed) so bump-and-revalue greeks are stable. Autocall payoff evaluated path-by-path with discounting at each path's redemption date.

## Repository structure

```
autocall-exotic-pricer/
├── README.md · LICENSE · requirements.txt
├── src/
│   ├── blackscholes.py   # closed-form vanilla + greeks (validation reference)
│   ├── mc.py             # GBM path simulation (antithetic, seeded)
│   ├── pricer.py         # autocall / vanilla / barrier MC pricing + greeks
│   └── (validation lives in scripts/)
├── scripts/
│   ├── run_pricing.py            # price the autocall + greeks + autocall probs
│   ├── generate_report.py        # figures + pricing note
│   └── validate_against_ipa.py   # cross-check vs LSEG IPA (live session)
├── tests/test_pricer.py          # MC↔BS, barrier parity, autocall sanity (6 tests)
├── docs/assets/
└── reports/pricing_note.md
```

## How to run

```bash
pip install -r requirements.txt
python scripts/run_pricing.py            # price + greeks + autocall analytics
python scripts/generate_report.py        # figures + pricing note
pytest -q                                # validation tests (MC vs Black-Scholes, barrier parity)
python scripts/validate_against_ipa.py   # optional: cross-check vs LSEG IPA (Workspace session)
```

## Limitations

- Flat Black-Scholes volatility (no smile/skew or local-stochastic vol); deterministic rates & dividends.
- Discrete daily barrier monitoring. Research / educational — **not investment advice**.

*Built with Python (numpy, scipy, matplotlib). Reflects hands-on experience pricing structured products on an exotic-derivatives desk.*
