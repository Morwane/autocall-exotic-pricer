"""Price an Athena autocall: value, greeks, autocall probabilities.
Usage: python scripts/run_pricing.py"""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.pricer import Autocall, Market, price_autocall, greeks, price_vanilla_mc
from src.blackscholes import bs_price

prod = Autocall(S0=100, maturity=3, obs_per_year=1,
                autocall_barrier=1.00, protection_barrier=0.60, coupon=0.08)
mkt = Market(r=0.03, q=0.02, sigma=0.20)


def main():
    res = price_autocall(prod, mkt, n_paths=60_000)
    g = greeks(prod, mkt, n_paths=40_000)
    print("=" * 70)
    print("ATHENA AUTOCALL — Monte-Carlo pricing")
    print(f"  S0={prod.S0}  maturity={prod.maturity}y  autocall@{prod.autocall_barrier:.0%}  "
          f"protection@{prod.protection_barrier:.0%}  coupon={prod.coupon:.0%}/y")
    print(f"  market: r={mkt.r:.1%} q={mkt.q:.1%} vol={mkt.sigma:.0%}")
    print("-" * 70)
    print(f"  Price (per 100 notional): {res['price']:.2f}  (± {res['se']:.2f} MC SE)")
    print(f"  Greeks:  delta {g['delta']:+.3f} | gamma {g['gamma']:+.4f} | "
          f"vega {g['vega']:+.3f}/volpt | rho {g['rho']:+.3f}/10bp")
    print(f"  Total autocall probability: {res['total_autocall_prob']:.1%}")
    print(f"  Prob. barrier knock-in (path-monitored): {res['prob_knock_in']:.1%}")
    print(f"  Prob. capital loss: {res['prob_capital_loss']:.1%}")
    print(f"  Expected life: {res['expected_life']:.2f} years")
    print("  Autocall probability by year:")
    for i, p in enumerate(res["autocall_prob_by_date"], 1):
        print(f"    year {i}: {p:.1%}")
    # validation: MC vanilla vs Black-Scholes closed form
    mc, se = price_vanilla_mc(100, 100, 1.0, 0.03, 0.02, 0.20, "call")
    bs = bs_price(100, 100, 1.0, 0.03, 0.02, 0.20, "call")
    print("-" * 70)
    print(f"  MC engine check — 1y ATM call:  MC {mc:.3f} ±{se:.3f}  vs  BS {bs:.3f}  "
          f"(diff {abs(mc-bs):.3f})")
    print("=" * 70)


if __name__ == "__main__":
    main()
