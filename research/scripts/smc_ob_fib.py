#!/usr/bin/env python3
"""SMC order block + Fib discount/premium buyer (an outside tool's paper algo: 5 paper trades +₹7,286, 80% won;
operator 18 Dec 2026: "seems this book is finding some edge .. check"). Never backtested by that tool.

Rules as given: NIFTY 1-min; entries 09:45-14:30 AND inside 09:15-11:30 or 13:30-15:00 (so 09:45-11:30, 13:30-14:30);
1 lot ATM CE on a long signal, ATM PE on a short; one at a time, at most 3 a day; wait 8 min after an exit; skip when
the ATM option is under 20; no entries after 13:00 on expiry day; take profit +25%, stop -20%, out after 45 min, square
off 15:14; nearest expiry.

Signal (the tool's code is not shown; the standard SMC definition, fixed before running):
  swing high / low = pivot with L bars each side (confirmed L bars later). Bullish break of structure (BOS) = a close
  above the last confirmed swing high. Its order block = the last red candle between the leg's swing low and the
  break. Fib range = leg swing low -> highest high since the break; discount = below its 50% level. LONG when a later
  bar trades into the block (low <= block high), the block's top is in the discount, and the bar closes above the block
  low ("order block mitigated in the Fib discount"); a close below the block low kills it; each block is used once.
  Short = mirror (premium = above 50%). Entry at the NEXT minute's option open + 0.5; exits on 1-min highs / lows
  (stop first), else the exit minute's close - 0.5. Kite charges, 1 lot (65). Real option minutes Aug 2023 - May 2026.
L = 3, 5, 10 (all shown). Baseline: same schedule and exits, random side at random minutes, same trade count per day.
"""
from __future__ import annotations

import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from buy_research_kit import HALF, HM, LOT, fmt, kite_nfo_charges, load, mins, stats  # noqa: E402

TP, SL, HOLD, WAIT, MAXN = 0.25, 0.20, 45, 8, 3
SQ = mins("15:14")


def allowed(m, expiry):
    if not (mins("09:45") <= m <= mins("14:30")):
        return False
    if not (m <= mins("11:30") or mins("13:30") <= m <= mins("15:00")):
        return False
    return not (expiry and m > mins("13:00"))


def signals(bars, L):
    """bars: list of (m, o, h, l, c). Returns {minute_index: 'CE'|'PE'} at the bar where the block is mitigated."""
    n = len(bars)
    sh, sl = [], []  # confirmed pivots (index)
    out = {}
    blocks = []  # dicts: side, lo, hi, anchor (leg extreme), ext (running extreme), born
    last_hi = last_lo = None
    for i in range(n):
        j = i - L  # pivot at j is confirmed now
        if j >= L:
            hj, lj = bars[j][2], bars[j][3]
            if all(hj >= bars[k][2] for k in range(j - L, j + L + 1)):
                sh.append(j)
                last_hi = j
            if all(lj <= bars[k][3] for k in range(j - L, j + L + 1)):
                sl.append(j)
                last_lo = j
        _, o, h, lo, c = bars[i]
        # breaks of structure create blocks
        if last_hi is not None and c > bars[last_hi][2] and (i == 0 or bars[i - 1][4] <= bars[last_hi][2]):
            start = max((k for k in sl if k < i), default=None)
            if start is not None:
                red = [k for k in range(start, i) if bars[k][4] < bars[k][1]]
                if red:
                    k = red[-1]
                    blocks.append({"side": "CE", "lo": bars[k][3], "hi": bars[k][2], "anchor": bars[start][3],
                                   "ext": h, "born": i})
            last_hi = None
        if last_lo is not None and c < bars[last_lo][3] and (i == 0 or bars[i - 1][4] >= bars[last_lo][3]):
            start = max((k for k in sh if k < i), default=None)
            if start is not None:
                grn = [k for k in range(start, i) if bars[k][4] > bars[k][1]]
                if grn:
                    k = grn[-1]
                    blocks.append({"side": "PE", "lo": bars[k][3], "hi": bars[k][2], "anchor": bars[start][2],
                                   "ext": lo, "born": i})
            last_lo = None
        keep = []
        for b in blocks:
            if b["born"] == i:
                keep.append(b)
                continue
            if b["side"] == "CE":
                if c < b["lo"]:
                    continue
                mid = b["anchor"] + 0.5 * (b["ext"] - b["anchor"])
                if lo <= b["hi"] and b["hi"] <= mid and c >= b["lo"]:
                    out.setdefault(i, "CE")
                    continue
                b["ext"] = max(b["ext"], h)
            else:
                if c > b["hi"]:
                    continue
                mid = b["anchor"] - 0.5 * (b["anchor"] - b["ext"])
                if h >= b["lo"] and b["lo"] >= mid and c <= b["hi"]:
                    out.setdefault(i, "PE")
                    continue
                b["ext"] = min(b["ext"], lo)
            keep.append(b)
        blocks = keep[-20:]
    return out


def bar(leg, m):
    x = leg.get(HM[m])
    return tuple(float(v) for v in x[:4]) if x else None


def run_trade(day, side, m_sig):
    """Buy ATM `side` at minute m_sig+1's open. Returns (net ₹, exit minute) or None."""
    em = m_sig + 1
    spot = day["idx"].get(HM[m_sig])
    if not spot:
        return None
    K = round(spot[3] / 50) * 50
    leg = day["opt"].get((K, side))
    b = bar(leg, em) if leg else None
    if not b or b[0] < 20:
        return None
    buy = b[0] + HALF
    end = min(em + HOLD, SQ)
    out, xm = None, end
    for m in range(em + 1, end + 1):
        x = bar(leg, m)
        if not x:
            continue
        o, h, lo, c = x
        if lo <= buy * (1 - SL):
            out, xm = min(o, buy * (1 - SL)) - HALF - 0.05 * buy * SL, m
            break
        if h >= buy * (1 + TP):
            out, xm = max(o, buy * (1 + TP)) - HALF if o >= buy * (1 + TP) else buy * (1 + TP) - HALF, m
            break
    if out is None:
        for m in range(end, end - 10, -1):
            x = bar(leg, m)
            if x:
                out = x[3] - HALF
                break
    if out is None:
        return None
    out = max(0.05, out)
    return (out - buy) * LOT - kite_nfo_charges([(buy, LOT, "buy"), (out, LOT, "sell")])["total"], xm


def simulate(day, sig_at):
    """sig_at: {minute: side}; applies one-at-a-time, max 3, 8-min wait. Returns list of (side, pnl)."""
    res, free_at = [], 0
    for m in sorted(sig_at):
        if len(res) >= MAXN or m + 1 < free_at or not allowed(m + 1, day["expiry_day"]):
            continue
        r = run_trade(day, sig_at[m], m)
        if r:
            res.append((sig_at[m], r[0]))
            free_at = r[1] + WAIT
    return res


def period(d):
    return "2023-24" if d < "2025-01-01" else "2025-26"


def main():
    D = load()
    days = sorted(D)
    print(f"{len(days)} trading days {days[0]} .. {days[-1]}\n")
    random.seed(11)
    for L in (3, 5, 10):
        res, rnd, by = defaultdict(list), defaultdict(list), defaultdict(list)
        for d in days:
            day = D[d]
            hms = sorted(day["idx"])
            bars = [(mins(h),) + tuple(day["idx"][h]) for h in hms]
            sig = signals(bars, L)
            sig_at = {bars[i][0]: s for i, s in sig.items()}
            tr = simulate(day, sig_at)
            for s, v in tr:
                res[period(d)].append(v)
                by[(period(d), s)].append(v)
            if tr:  # random baseline with the same number of candidate signals that day
                cand = [m for m in range(mins("09:45"), mins("14:30")) if allowed(m + 1, day["expiry_day"])]
                rs = {m: random.choice(("CE", "PE")) for m in random.sample(cand, min(len(cand), len(sig_at)))}
                rnd[period(d)] += [v for _, v in simulate(day, rs)]
        print(f"== pivot L = {L}")
        for p in ("2023-24", "2025-26"):
            xs = res[p]
            print(f"  SMC  {p}: {fmt(stats(xs), len(xs))} | total ₹{sum(xs):+,.0f}")
            for s in ("CE", "PE"):
                ys = by[(p, s)]
                print(f"       {s}: {fmt(stats(ys), len(ys))}")
            print(f"  rand {p}: {fmt(stats(rnd[p]), len(rnd[p]))}")
        print()


if __name__ == "__main__":
    main()
