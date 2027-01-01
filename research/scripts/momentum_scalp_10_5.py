#!/usr/bin/env python3
"""Momentum scalper (operator 1 Jan 2027: "we know the direction, volume, momentum; if it is strong up buy call,
target 10 points, stop loss 5 points; same for put").

Real 1-min NIFTY option prices (HF), Aug 2023 - Jul 2026, nearest weekly expiry, ATM strike (nearest 50).
Signal at the close of minute i (09:20-14:45), entry at minute i+1's open + 0.5, one trade at a time:
  direction : EMA9 > EMA21 on NIFTY 1-min closes (up) / below (down)
  momentum  : NIFTY moved >= X index points over the last 5 minutes in that direction, and the last 3 closes
              each beyond the one before
  volume    : the bought option's volume in the last 5 minutes >= V x its average 5-minute volume over the prior
              30 minutes (V = 0 -> no volume check; the index has no volume)
Exit on the option's own 1-min bars: +10 option points (sold at target - 0.5) or -5 (stop - 0.5, or the minute's
open if it opens through), else a 30-minute time stop at that minute's close - 0.5. When one candle holds both the
stop and the target the trade is scored stop-first (pessimistic) and target-first (optimistic). 1 lot = 65, Kite
charges. Break-even target hit rate before costs: 5 / 15 = 33%.
Baseline: the same bracket entered at every 5th minute with no signal (either side), to see if the signal adds.
PASS bar: positive with t >= 3 in both 2023-24 and 2025-26 (pessimistic scoring).
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from buy_research_kit import HM, LOT, fmt, kite_nfo_charges, load, mins, stats  # noqa: E402

T, S, SLIP, HOLD = 10.0, 5.0, 0.5, 30
START, LAST = mins("09:20"), mins("14:45")


def bar(leg, m):
    x = leg.get(HM[m])
    return tuple(float(v) for v in x[:5]) if x else None


def vol(leg, m0, m1):
    return sum(leg[HM[m]][4] for m in range(m0, m1) if HM[m] in leg)


def bracket(leg, m0, optimistic):
    """Buy at minute m0's open. Returns (net ₹, exit minute, outcome) or None."""
    b = bar(leg, m0)
    if not b or b[0] < 5:
        return None
    e = b[0] + SLIP
    ref = b[0]
    stop, tgt = ref - S, ref + T
    last = None
    for m in range(m0, min(m0 + HOLD, mins("15:14")) + 1):
        x = bar(leg, m)
        if not x:
            continue
        o, h, lo, c, _ = x
        last = (c, m)
        hs, ht = lo <= stop, h >= tgt
        if hs and ht:
            out, why = (tgt, "T") if optimistic else (stop, "S")
        elif hs:
            out, why = (min(o, stop) if m > m0 else stop), "S"
        elif ht:
            out, why = (max(o, tgt) if m > m0 else tgt), "T"
        else:
            continue
        break
    else:
        if not last:
            return None
        out, m, why = last[0], last[1], "time"
    sell = max(0.05, out - SLIP)
    pnl = (sell - e) * LOT - kite_nfo_charges([(e, LOT, "buy"), (sell, LOT, "sell")])["total"]
    return pnl, m, why


def emas(closes):
    e9 = e21 = None
    out = []
    for c in closes:
        e9 = c if e9 is None else e9 + (c - e9) * 2 / 10
        e21 = c if e21 is None else e21 + (c - e21) * 2 / 22
        out.append((e9, e21))
    return out


def run(D, X, V, optimistic):
    res, outc = defaultdict(list), defaultdict(int)
    for d in sorted(D):
        day = D[d]
        ms = [m for m in range(mins("09:15"), mins("15:30")) if HM[m] in day["idx"]]
        cl = {m: day["idx"][HM[m]][3] for m in ms}
        em = dict(zip(ms, emas([cl[m] for m in ms])))
        free = 0
        for m in ms:
            if m < START or m > LAST or m < free or m - 5 not in cl or m - 2 not in cl or m - 1 not in cl:
                continue
            e9, e21 = em[m]
            mv = cl[m] - cl[m - 5]
            side = None
            if e9 > e21 and mv >= X and cl[m] > cl[m - 1] > cl[m - 2]:
                side = "CE"
            elif e9 < e21 and -mv >= X and cl[m] < cl[m - 1] < cl[m - 2]:
                side = "PE"
            if not side:
                continue
            K = round(cl[m] / 50) * 50
            leg = day["opt"].get((K, side))
            if not leg:
                continue
            if V:
                base = vol(leg, m - 34, m - 4) / 6
                if base <= 0 or vol(leg, m - 4, m + 1) < V * base:
                    continue
            r = bracket(leg, m + 1, optimistic)
            if not r:
                continue
            res["2023-24" if d < "2025-01-01" else "2025-26"].append(r[0])
            outc[r[2]] += 1
            free = r[1] + 1
    return res, outc


def baseline(D, optimistic):
    res, outc = defaultdict(list), defaultdict(int)
    for d in sorted(D):
        day = D[d]
        for m in range(START, LAST + 1, 5):
            s = day["idx"].get(HM[m])
            if not s:
                continue
            K = round(s[3] / 50) * 50
            for side in ("CE", "PE"):
                leg = day["opt"].get((K, side))
                r = bracket(leg, m + 1, optimistic) if leg else None
                if r:
                    res["2023-24" if d < "2025-01-01" else "2025-26"].append(r[0])
                    outc[r[2]] += 1
    return res, outc


def line(lab, res, outc, n_days):
    n = sum(outc.values())
    dec = outc["T"] + outc["S"]
    tot = sum(sum(v) for v in res.values())
    return (f"{lab}: " + " | ".join(f"{p} {fmt(stats(res[p]), len(res[p]))}" for p in ("2023-24", "2025-26"))
            + f" | target {outc['T'] / max(1, dec):.0%} of decided, time-outs {outc['time'] / max(1, n):.0%},"
              f" {n / n_days:.1f} trades/day, ₹{tot / n_days:+,.0f}/day")


def main():
    D = load()
    nd = len(D)
    print(f"{nd} days {min(D)} .. {max(D)}; +{T:.0f} / -{S:.0f} option points, slip {SLIP}, 1 lot {LOT}, hold <= {HOLD} min\n")
    for opt_ in (False, True):
        print("stop-first (pessimistic)" if not opt_ else "target-first (optimistic)")
        print("  " + line("baseline, no signal, every 5 min", *baseline(D, opt_), nd))
        for X in (10, 15, 20, 30):
            for V in (0, 1.5, 2.0):
                print("  " + line(f"move >= {X:2d} pts in 5 min, vol x{V:<3}", *run(D, X, V, opt_), nd))
        print()


if __name__ == "__main__":
    main()
