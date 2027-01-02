#!/usr/bin/env python3
"""Gap protection for the eve-close strangle books (operator 2 Jan 2027: "run the gap protection study").

Problem: at 50 lots a 5% overnight gap costs SENSEX ~Rs 28 lakh and NIFTY ~Rs 47 lakh (eve_gap_risk_50lots.py), and the
HMM / VIX filters do not see such shocks coming (hmm_gap_risk.py: 7 Apr 2025 -5.0% came on a 'calm' eve).
Two levers, judged together:
  1. WINGS: beside the +-0.5% short strangle, BUY a CE and a PE at +-W (W = 1%, 1.5%, 2%, 3%) at 15:25 on the eve
     (last trade 15:00-15:25 + 1 pt), held to 15:14 on expiry day (last trade - 1 pt; intrinsic if no trade).
     Short legs exactly as the live book (eve_intraday.trade: +50% leg stops, gapped leg bought at the open + 1).
  2. SIZE: how many lots keep a given gap inside a loss limit.
Real 1-min option prices Aug 2023 - Jul 2026 (eve_intraday), charges at the traded size.
Gap stress per lot: without wings, the fitted open value of the short legs (eve_gap_risk_50lots.py, B). With wings,
the same, capped at the condor's most it can lose: (W - 0.5%) x S - net credit (medians of the backtest).
That cap is the held-to-expiry worst case; at the open the wings usually hold some time value, so it is conservative.
Shock sizes 3%, 5% (7 Apr 2025 was -5.0%), 7%.
"""
from __future__ import annotations

import glob
import math
import sys
from collections import defaultdict
from statistics import mean, median, pstdev

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
import eve_intraday as EI  # noqa: E402
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

BOOKS = {"SENSEX": 20, "NIFTY": 65}
# eve_gap_risk_50lots.log, B: short legs' first expiry print per unit ~ a + b x max(0, |gap| - 0.5%) x S
FIT = {"SENSEX": (191.4, 0.81), "NIFTY": (50.9, 1.32)}
WINGS = [None, 0.01, 0.015, 0.02, 0.03]
SHOCKS = [0.03, 0.05, 0.07]
LIMITS = [50_000, 100_000, 200_000]


def wing_leg(path, idx, w, qty):
    """Long CE + PE at +-w from 15:25 eve to 15:14 expiry. -> (P&L Rs incl. charges, cost pts, S) or None."""
    exp = path.rsplit("_", 1)[1][:10]
    t, days = EI.load_two_days(path)
    if exp not in days or days.index(exp) == 0:
        return None
    eve = days[days.index(exp) - 1]
    ix = idx.get(eve, {})
    sp = [ix[h] for h in sorted(ix) if "15:00" <= h <= "15:25"]
    ie = idx.get(exp, {})
    s1 = [ie[h] for h in sorted(ie) if h <= "15:14"]
    if not sp or not s1:
        return None
    S = sp[-1]
    bars = defaultdict(list)
    for r in t:
        d = str(r["trading_day"])[:10]
        bars[(int(r["strike"]), r["option_type"])].append((d, str(r["timestamp"])[11:16], r["close"]))
    pnl, cost, fills = 0.0, 0.0, []
    for typ, tgt in (("CE", S * (1 + w)), ("PE", S * (1 - w))):
        ks = sorted({k for (k, ot) in bars if ot == typ})
        if not ks:
            return None
        k = min(ks, key=lambda x: abs(x - tgt))
        b = sorted(bars[(k, typ)])
        ent = [x for x in b if x[0] == eve and "15:00" <= x[1] <= "15:25"]
        if not ent:
            return None
        buy = ent[-1][2] + 1
        ex = [x for x in b if x[0] == exp and x[1] <= "15:14"]
        intr = max(0.0, (s1[-1] - k) if typ == "CE" else (k - s1[-1]))
        sell = max(0.05, (ex[-1][2] if ex else intr) - 1)
        pnl += (sell - buy) * qty
        cost += buy
        fills += [(buy, qty, "buy"), (sell, qty, "sell")]
    return pnl - kite_nfo_charges(fills)["total"], cost, S


def main():
    for sym, lot in BOOKS.items():
        idx = EI.load_index(sym)
        paths = sorted(glob.glob(f"{EI.H}/options_{sym}_*.parquet"))
        short = {}
        for p in paths:
            v, _ = EI.trade(p, idx, 0.005, 0.5, lot)
            if v is not None:
                short[p] = v
        a, b = FIT[sym]
        print(f"=== {sym} eve-close strangle +-0.5%, +50% leg stops; per 1 lot ({lot} units); real 1-min prices "
              f"Aug 2023 - Jul 2026 ===")
        print(f"{'wings':>7s} {'weeks':>5s} {'avg/wk':>8s} {'t':>4s} {'worst wk':>9s} {'wing cost':>9s} | "
              f"{'loss on gap 3%':>14s} {'5%':>9s} {'7%':>9s} | lots within 5% gap loss of " +
              " / ".join(f"₹{x // 1000}k" for x in LIMITS) + " -> profit a year at that size")
        for w in WINGS:
            rows, costs, Ss = [], [], []
            for p, v in short.items():
                if w is None:
                    rows.append(v)
                    continue
                r = wing_leg(p, idx, w, lot)
                if r is None:
                    continue
                rows.append(v + r[0])
                costs.append(r[1])
                Ss.append(r[2])
            n = len(rows)
            m = mean(rows)
            t = m / (pstdev(rows) / math.sqrt(n)) if n > 1 else 0
            S = median(Ss) if Ss else None
            # short-leg credit a unit (eve_gap_risk_50lots.log, B: median credit)
            credit = {"SENSEX": 211.4, "NIFTY": 57.5}[sym]
            Sx = S if S is not None else (80_000 if sym == "SENSEX" else 25_000)
            losses = []
            for g in SHOCKS:
                naked_unit = max(0.0, a + b * max(0.0, g - 0.005) * Sx - credit)
                if w is not None:
                    cap = max(0.0, (w - 0.005) * Sx - (credit - median(costs)))
                    naked_unit = min(naked_unit, cap)
                losses.append(naked_unit * lot)
            l5 = losses[1]
            sizes = [max(0, int(L // l5)) if l5 > 0 else 50 for L in LIMITS]
            sizes = [min(50, s) for s in sizes]
            wc = f"{median(costs):7.1f}pt" if costs else "      -  "
            print(f"{('none' if w is None else f'{w:.1%}'):>7s} {n:5d} {m:+8,.0f} {t:4.1f} {min(rows):+9,.0f} {wc:>9s} | "
                  f"{-losses[0]:+14,.0f} {-losses[1]:+9,.0f} {-losses[2]:+9,.0f} | " +
                  " / ".join(f"{s:2d} lots ₹{s * m * 52 / 1e5:+.1f}L" for s in sizes))
        print(f"  (median index level {Sx:,.0f}; short-leg credit {credit} pts a unit; the 50-lot book today: "
              f"no wings, 5% gap ≈ ₹{-(max(0.0, a + b * 0.045 * Sx - credit) * lot * 50) / 1e5:,.1f} lakh)\n")


if __name__ == "__main__":
    main()
