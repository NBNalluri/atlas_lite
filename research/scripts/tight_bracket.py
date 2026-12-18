#!/usr/bin/env python3
"""Buy at any moment, exit at +T or -S points (operator 18 Dec 2026: "why can't we buy at any given price and exit if
2 points down or 5 points up .. can you backtest this?").

Real 1-min NIFTY option prices (HF), Aug 2023 - Jul 2026, nearest weekly expiry. Every 5 minutes 09:20-15:00, on every
day, buy the ATM CE and, separately, the ATM PE at that minute's open + slip; exit when the option's price reaches
entry + T (sold at the target - slip) or entry - S (sold at the stop - slip), else at 15:14. Each entry is scored on
its own (not one at a time) to get the distribution. Points are OPTION premium points (1 lot = 65, so 1 pt = ₹65).
A 1-min candle doesn't say whether its high or its low came first: when both levels are inside one candle the trade is
scored both ways (stop first = pessimistic, target first = optimistic); the truth lies between.
Slip per side: 0.25 pt (tight ATM spread) and 0.5 pt (the research default). Kite charges.
Variants: S/T = 2/5 (the operator's), plus 3/10, 5/15, 10/30, 5/5, 2/2 for the shape of the result.
Also NIFTY-points version: exit when NIFTY moves +T / -S index points (option sold at that minute's close - slip).
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from buy_research_kit import HM, LOT, fmt, kite_nfo_charges, load, mins, stats  # noqa: E402

SQ = mins("15:14")


def bar(leg, m):
    x = leg.get(HM[m])
    return tuple(float(v) for v in x[:4]) if x else None


def opt_points(leg, m0, S, T, slip, optimistic):
    b = bar(leg, m0)
    if not b or b[0] < 5:
        return None
    e = b[0]
    stop, tgt = e - S, e + T
    for m in range(m0, SQ + 1):
        x = bar(leg, m)
        if not x:
            continue
        o, h, lo, c = x
        if m == m0:  # inside the entry minute only the path after the open counts; use its high / low as well
            pass
        hs, ht = lo <= stop, h >= tgt
        if hs and ht:
            out = (tgt if optimistic else stop)
        elif hs:
            out = min(o, stop) if m > m0 else stop
        elif ht:
            out = max(o, tgt) if m > m0 else tgt
        else:
            continue
        return e, out, m
    for m in range(SQ, SQ - 10, -1):
        x = bar(leg, m)
        if x:
            return e, x[3], m
    return None


def idx_points(day, leg, m0, S, T, side, slip):
    b, s0 = bar(leg, m0), day["idx"].get(HM[m0])
    if not b or not s0:
        return None
    e, n0 = b[0], s0[0]
    sgn = 1 if side == "CE" else -1
    for m in range(m0, SQ + 1):
        ix = day["idx"].get(HM[m])
        if not ix:
            continue
        up = (ix[1] - n0) if sgn > 0 else (n0 - ix[2])  # move in the option's favour
        dn = (n0 - ix[2]) if sgn > 0 else (ix[1] - n0)  # move against it
        if dn >= S or up >= T:
            x = bar(leg, m)
            if x:
                return e, x[3], m
    x = bar(leg, SQ)
    return (e, x[3], SQ) if x else None


def net(e, out, slip):
    buy, sell = e + slip, max(0.05, out - slip)
    return (sell - buy) * LOT - kite_nfo_charges([(buy, LOT, "buy"), (sell, LOT, "sell")])["total"]


def main():
    D = load()
    days = sorted(D)
    entries = [m for m in range(mins("09:20"), mins("15:00") + 1, 5)]
    print(f"{len(days)} days {days[0]} .. {days[-1]}, entries every 5 min 09:20-15:00, ATM CE and PE each\n")
    print("OPTION points (exit when the option's price moves -S / +T)")
    for S, T in ((2, 5), (3, 10), (5, 15), (10, 30), (5, 5), (2, 2)):
        for slip in (0.25, 0.5):
            for opt_ in (False, True):
                res = defaultdict(list)
                hit_t = hit_s = 0
                for d in days:
                    day = D[d]
                    for m in entries:
                        s = day["idx"].get(HM[m])
                        if not s:
                            continue
                        K = round(s[0] / 50) * 50
                        for side in ("CE", "PE"):
                            leg = day["opt"].get((K, side))
                            if not leg:
                                continue
                            r = opt_points(leg, m, S, T, slip, opt_)
                            if r:
                                e, out, _ = r
                                res["2023-24" if d < "2025-01-01" else "2025-26"].append(net(e, out, slip))
                                hit_t += out >= e + T - 1e-9
                                hit_s += out <= e - S + 1e-9
                tot = hit_t + hit_s
                lab = f"-{S}/+{T} slip {slip} {'target-first' if opt_ else 'stop-first  '}"
                print(f"  {lab}: " + " | ".join(f"{p} {fmt(stats(res[p]), len(res[p]))}" for p in ("2023-24", "2025-26"))
                      + f" | target hit {hit_t / max(1, tot):.0%} of decided (break-even before costs {S / (S + T):.0%})")
        print()
    print("NIFTY points (exit when NIFTY moves -S / +T index points in the option's favour), slip 0.25")
    for S, T in ((2, 5), (5, 10), (10, 25)):
        res = defaultdict(list)
        for d in days:
            day = D[d]
            for m in entries:
                s = day["idx"].get(HM[m])
                if not s:
                    continue
                K = round(s[0] / 50) * 50
                for side in ("CE", "PE"):
                    leg = day["opt"].get((K, side))
                    if leg:
                        r = idx_points(day, leg, m, S, T, side, 0.25)
                        if r:
                            res["2023-24" if d < "2025-01-01" else "2025-26"].append(net(r[0], r[1], 0.25))
        print(f"  NIFTY -{S}/+{T}: " + " | ".join(f"{p} {fmt(stats(res[p]), len(res[p]))}" for p in ("2023-24", "2025-26")))


if __name__ == "__main__":
    main()
