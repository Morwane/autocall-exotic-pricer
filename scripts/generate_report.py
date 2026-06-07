"""Generate figures + pricing note.  Usage: python scripts/generate_report.py"""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.pricer import Autocall, Market, price_autocall, _with, price_vanilla_mc
from src.blackscholes import bs_price
from src.mc import simulate_gbm

ASSETS, REPORTS = REPO / "docs" / "assets", REPO / "reports"
ASSETS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 130, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10, "figure.autolayout": True})
BLUE, RED, GREEN = "#1f5fa8", "#c0392b", "#27ae60"

prod, mkt = Autocall(), Market()
NP = 40_000


def main():
    spots = np.arange(55, 146, 5)

    # price & greeks vs spot
    prices, deltas, vegas = [], [], []
    for s in spots:
        p = price_autocall(_with(prod, S0=s), mkt, NP, seed=7)["price"]
        pu = price_autocall(_with(prod, S0=s + 1), mkt, NP, seed=7)["price"]
        pd_ = price_autocall(_with(prod, S0=s - 1), mkt, NP, seed=7)["price"]
        vu = price_autocall(_with(prod, S0=s), Market(mkt.r, mkt.q, mkt.sigma + 0.01), NP, seed=7)["price"]
        vd = price_autocall(_with(prod, S0=s), Market(mkt.r, mkt.q, mkt.sigma - 0.01), NP, seed=7)["price"]
        prices.append(p); deltas.append((pu - pd_) / 2); vegas.append((vu - vd) / 2)

    # 1 — price vs spot
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(spots, prices, color=BLUE, lw=1.8, marker="o", ms=3)
    ax.axhline(100, color="grey", ls="--", lw=.8, label="par (100)")
    ax.axvline(prod.protection_barrier * 100, color=RED, ls=":", lw=1, label="protection 60%")
    ax.axvline(prod.autocall_barrier * 100, color=GREEN, ls=":", lw=1, label="autocall 100%")
    ax.set_title("Autocall Value vs Spot", fontweight="bold")
    ax.set_xlabel("spot (% of initial)"); ax.set_ylabel("price (per 100)"); ax.legend(fontsize=8)
    fig.savefig(ASSETS / "price_vs_spot.png"); plt.close(fig)

    # 2 — greeks vs spot
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(spots, deltas, color=BLUE, lw=1.6); ax[0].axhline(0, color="black", lw=.6)
    ax[0].set_title("Delta vs Spot", fontweight="bold"); ax[0].set_xlabel("spot"); ax[0].set_ylabel("delta")
    ax[1].plot(spots, vegas, color=RED, lw=1.6); ax[1].axhline(0, color="black", lw=.6)
    ax[1].set_title("Vega vs Spot (short vol)", fontweight="bold"); ax[1].set_xlabel("spot"); ax[1].set_ylabel("vega/volpt")
    fig.savefig(ASSETS / "greeks_profile.png"); plt.close(fig)

    # 3 — autocall probability by year
    res = price_autocall(prod, mkt, 100_000)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    yrs = [f"Y{i+1}" for i in range(len(res["autocall_prob_by_date"]))]
    ax.bar(yrs, res["autocall_prob_by_date"] * 100, color=BLUE, alpha=.85)
    for i, p in enumerate(res["autocall_prob_by_date"]):
        ax.text(i, p * 100 + .5, f"{p*100:.0f}%", ha="center", fontsize=9)
    ax.set_title(f"Autocall Probability by Observation (total {res['total_autocall_prob']:.0%}, "
                 f"life {res['expected_life']:.1f}y)", fontweight="bold"); ax.set_ylabel("probability (%)")
    fig.savefig(ASSETS / "autocall_probability.png"); plt.close(fig)

    # 4 — MC convergence vs BS (engine validation)
    bs = bs_price(100, 100, 1.0, mkt.r, mkt.q, mkt.sigma, "call")
    ns = [2_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000]
    mcs, ses = [], []
    for n in ns:
        m, se = price_vanilla_mc(100, 100, 1.0, mkt.r, mkt.q, mkt.sigma, "call", n_paths=n, seed=11)
        mcs.append(m); ses.append(se)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.errorbar(ns, mcs, yerr=1.96 * np.array(ses), fmt="o-", color=BLUE, ms=4, label="MC ±95% CI")
    ax.axhline(bs, color=RED, ls="--", lw=1, label=f"Black-Scholes ({bs:.3f})")
    ax.set_xscale("log"); ax.set_title("MC Engine Validation — converges to Black-Scholes", fontweight="bold")
    ax.set_xlabel("paths"); ax.set_ylabel("1y ATM call price"); ax.legend(fontsize=8)
    fig.savefig(ASSETS / "mc_convergence.png"); plt.close(fig)

    # 5 — payoff distribution
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(res["pv_paths"], bins=60, color=BLUE, alpha=.8)
    ax.axvline(100, color="grey", ls="--", lw=.8, label="par")
    ax.set_title("Distribution of Discounted Payoffs (note the left tail = capital loss)", fontweight="bold")
    ax.set_xlabel("discounted payoff (per 100)"); ax.set_ylabel("paths"); ax.legend(fontsize=8)
    fig.savefig(ASSETS / "payoff_distribution.png"); plt.close(fig)

    # 6 — illustrative sample paths coloured by outcome (the "how it works" figure)
    mt = [i / 12 for i in range(1, prod.maturity * 12 + 1)]
    P = simulate_gbm(100, mkt.r, mkt.q, mkt.sigma, mt, 500, seed=42)
    tg = np.array(mt)
    obs_years = [(k + 1) / prod.obs_per_year for k in range(prod.maturity * prod.obs_per_year)]
    obs = [int(round(t * 12)) - 1 for t in obs_years]
    ac_lvl, pb_lvl = prod.autocall_barrier * 100, prod.protection_barrier * 100
    outcome = np.array(["survive"] * len(P), dtype=object)
    redeem = np.full(len(P), len(mt) - 1)
    done = np.zeros(len(P), bool)
    for oi in obs:
        trig = (~done) & (P[:, oi] >= ac_lvl)
        outcome[trig] = "autocall"; redeem[trig] = oi; done |= trig
    outcome[(~done) & (P[:, -1] < pb_lvl)] = "loss"
    colors = {"autocall": GREEN, "survive": BLUE, "loss": RED}
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for k in range(70):
        ri = redeem[k]
        ax.plot(tg[:ri + 1], P[k, :ri + 1], color=colors[outcome[k]], lw=.6, alpha=.45)
        if outcome[k] == "autocall":
            ax.plot(tg[ri], P[k, ri], "o", color=GREEN, ms=4, alpha=.7)
    ax.axhline(ac_lvl, color=GREEN, ls="--", lw=1.2, label="autocall 100 (early redeem)")
    ax.axhline(pb_lvl, color=RED, ls="--", lw=1.2, label="protection 60 (capital at risk below)")
    for t in obs_years:
        ax.axvline(t, color="grey", ls=":", lw=.7)
    sh = {k: (outcome == k).mean() for k in colors}
    ax.set_title(f"How the autocall works — paths by outcome  "
                 f"(autocall {sh['autocall']:.0%} · survive {sh['survive']:.0%} · loss {sh['loss']:.0%})",
                 fontweight="bold")
    ax.set_xlabel("years"); ax.set_ylabel("underlying level"); ax.legend(loc="upper left", fontsize=8)
    fig.savefig(ASSETS / "sample_paths.png"); plt.close(fig)

    # 7 — sensitivity table (price per 100 vs vol / coupon / protection barrier)
    def fv(p, mk):
        return price_autocall(p, mk, 60_000, seed=5)["price"]
    base = fv(prod, mkt)
    rows = []
    for s in (0.15, 0.20, 0.25, 0.30):
        rows.append((f"Volatility {s:.0%}" + (" (base)" if s == mkt.sigma else ""), fv(prod, Market(mkt.r, mkt.q, s))))
    for cpn in (0.06, 0.08, 0.10):
        rows.append((f"Coupon {cpn:.0%}/yr" + (" (base)" if cpn == prod.coupon else ""), fv(_with(prod, coupon=cpn), mkt)))
    for pb in (0.50, 0.60, 0.70):
        rows.append((f"Protection {pb:.0%}" + (" (base)" if pb == prod.protection_barrier else ""), fv(_with(prod, protection_barrier=pb), mkt)))
    fig, ax = plt.subplots(figsize=(6.2, 4.2)); ax.axis("off")
    tbl = ax.table(cellText=[[f"{v:.2f}"] for _, v in rows],
                   rowLabels=[k for k, _ in rows], colLabels=["Fair value /100"],
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9.5); tbl.scale(1, 1.45)
    ax.set_title("Autocall fair-value sensitivity", fontweight="bold", pad=12)
    fig.savefig(ASSETS / "sensitivity_table.png", bbox_inches="tight"); plt.close(fig)
    print(f"Figures → {ASSETS}  | base fair value {base:.2f}, issuer margin vs par {100-base:.2f}")

    # pricing note
    g_price = price_autocall(prod, mkt, 100_000)
    L = [
        "# Athena Autocall — Pricing Note", "",
        f"Product: S0=100, {prod.maturity}y, annual autocall@{prod.autocall_barrier:.0%}, "
        f"protection@{prod.protection_barrier:.0%}, coupon {prod.coupon:.0%}/y.",
        f"Market: r={mkt.r:.1%}, q={mkt.q:.1%}, vol={mkt.sigma:.0%}.", "",
        "## Result",
        f"- **Fair value ≈ {g_price['price']:.2f}** per 100 notional (MC SE {g_price['se']:.2f}).",
        f"- Total autocall probability **{g_price['total_autocall_prob']:.0%}**; expected life "
        f"**{g_price['expected_life']:.1f}y**; probability of capital loss **{g_price['prob_capital_loss']:.0%}**.",
        "- **Negative vega**: the investor is short volatility (short a down-and-in put) — long-vol hurts them.",
        "", "## Desk note — what the client really buys & issuer margin",
        f"- **Fair value {base:.2f}** vs **par 100** → an issuer margin of ~**{100-base:.1f} points** (~{(100-base):.1f}%), "
        "the desk's compensation for structuring, hedging and distribution.",
        "- The investor is effectively **long a conditional coupon stream and short a down-and-in put**: they "
        "sell crash protection (negative vega/gamma) in exchange for an above-market coupon.",
        "", "## Sensitivity (fair value per 100)",
        "Higher vol lowers the value (short the put); higher coupon raises it; a deeper (lower) protection barrier raises it.",
        "", "![Sensitivity](docs/assets/sensitivity_table.png)",
        "", "## Engine validation",
        f"- MC 1y ATM call converges to Black-Scholes ({bs:.3f}); see `mc_convergence.png`.",
        "- Down-and-in + down-and-out put = vanilla put (barrier parity, tested).", "",
        "## Method",
        "Risk-neutral GBM, antithetic variates, common random numbers for stable bump greeks. "
        "Autocall payoff: early redemption with accrued coupon at the first observation above the "
        "autocall level; at maturity, capital returned above the protection barrier, else 1:1 downside.", "",
        "## Validation against IPA",
        "`scripts/validate_against_ipa.py` prices the vanilla/barrier building blocks with LSEG's "
        "IPA engine and compares to this MC implementation (run with an active Workspace session).", "",
        "## Limitations",
        "- Flat Black-Scholes vol (no smile/skew or local-stochastic vol); deterministic rates/dividends.",
        "- Discrete daily barrier monitoring; research/education only, not a trading system.",
    ]
    (REPORTS / "pricing_note.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Pricing note → {REPORTS / 'pricing_note.md'}")


if __name__ == "__main__":
    main()
