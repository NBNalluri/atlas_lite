#!/usr/bin/env python3
"""Two calendar effects from the awesome-systematic-trading list (operator 2 Jan 2027: "run expiration week and turn of
month tests"), on NIFTY daily closes 1995 - Dec 2026, traded as NIFTY futures.

A. Turn of the month (Lakonishok-Smidt / the repo's turn-of-the-month-in-equity-indexes.py): the last trading day of
   the month (day -1) and the first 3 of the next (+1..+3). Long from the close of day -2 to the close of day +3.
   Variants: -1..+2, -3..+3, -1..+1.
B. Option-expiration week (the repo's option-expiration-week-effect.py, US: long in the week of the monthly expiry):
   the 5 trading days ending on NIFTY's monthly expiry day (long close E-5 -> close E); also the expiry day alone and
   the week after expiry (E -> E+5). Monthly expiry: from the option data 2019-26 (the last expiry of each month);
   before 2019 the last Thursday of the month (the trading day before if that is not a trading day). F&O from 2000,
   so B starts 2001.
Each window's return is compared with the average day (the index drifts up): excess = window return - n_days x the
period's mean daily return. Trade P&L net of 0.05% a round trip (futures brokerage, STT, fees, one tick), in % and in
Rs per NIFTY lot at today's level (65 x 25,000). PASS: excess and net both positive with t >= 2 in each of
1995/2001-2012 and 2013-2026 (no parameter was tuned; the variants are reported, not chosen).
"""
from __future__ import annotations

import json
import math
import pickle
from collections import defaultdict
from datetime import date, timedelta
from statistics import mean, pstdev

D = "/Users/babunalluri/MyWork/atlas_lite/data"
COST = 0.0005
LOT_RS = 65 * 25000


def load():
    d = json.load(open(f"{D}/kite_history/nifty_daily_1995.json"))
    days = sorted(k for k, v in d.items() if v)
    closes = [float(d[k]) for k in days]
    # drop non-trading duplicates (same close on a holiday date)
    keep = [0] + [i for i in range(1, len(days)) if closes[i] != closes[i - 1] or
                  date.fromisoformat(days[i]).weekday() < 5]
    days = [days[i] for i in keep if date.fromisoformat(days[i]).weekday() < 5]
    closes = [float(d[k]) for k in days]
    return days, closes


def monthly_expiries(days):
    tset = set(days)
    exp = {}
    try:
        opt = pickle.load(open(f"{D}/nifty_opt_ohlc_wide.pkl", "rb"))
        allexp = sorted({r[0] for rows in opt.values() for r in rows})
        for e in allexp:
            exp[e[:7]] = max(exp.get(e[:7], ""), e)
    except Exception:  # noqa: BLE001
        pass
    y0, y1 = int(days[0][:4]), int(days[-1][:4])
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            key = f"{y}-{m:02d}"
            if key in exp and key >= "2019-05":
                continue
            last = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
            while last.weekday() != 3:
                last -= timedelta(days=1)
            while last.isoformat() not in tset and last.isoformat() >= days[0]:
                last -= timedelta(days=1)
            exp[key] = last.isoformat()
    # keep only expiries that are trading days in the data
    return sorted(e for e in exp.values() if e in tset)


def tstat(xs):
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0.0


def windows(days, closes, starts_ends, label, periods):
    """starts_ends: list of (i_from, i_to) index pairs: long close[i_from] -> close[i_to]."""
    rets = [closes[i] / closes[i - 1] - 1 for i in range(1, len(closes))]
    print(f"\n{label}")
    for p0, p1 in periods:
        idx = [(a, b) for a, b in starts_ends if p0 <= days[b][:4] <= p1]
        if len(idx) < 10:
            continue
        lo = min(a for a, _ in idx)
        hi = max(b for _, b in idx)
        mu = mean(rets[lo:hi])  # the period's average day
        raw = [closes[b] / closes[a] - 1 for a, b in idx]
        exc = [r - (b - a) * mu for r, (a, b) in zip(raw, idx)]
        net = [r - COST for r in raw]
        print(f"  {p0}-{p1}: n {len(idx):3d} | window {mean(raw):+.3%} (won {sum(r > 0 for r in raw) / len(raw):.0%})"
              f" | excess over avg days {mean(exc):+.3%} t {tstat(exc):+.1f} | net of cost {mean(net):+.3%}"
              f" t {tstat(net):+.1f} ≈ ₹{mean(net) * LOT_RS:+,.0f} a lot | avg day {mu:+.3%}")


def main():
    days, closes = load()
    print(f"NIFTY daily closes {days[0]} .. {days[-1]} ({len(days)} days); cost {COST:.2%} a round trip;"
          f" ₹ per lot at 65 x 25,000")
    pos = {d: i for i, d in enumerate(days)}
    month_last = {}
    for i, d in enumerate(days):
        month_last[d[:7]] = i
    lasts = sorted(month_last.values())
    periods_a = [("1995", "2012"), ("2013", "2026"), ("2019", "2026"), ("1995", "2026")]
    for lab, back, fwd in (("A. Turn of the month, days -1..+3 (long close -2 -> close +3)", 2, 3),
                           ("   variant -1..+2", 2, 2), ("   variant -3..+3", 4, 3), ("   variant -1..+1", 2, 1)):
        se = [(i - back + 1, i + fwd) for i in lasts if i - back + 1 >= 0 and i + fwd < len(days)]
        windows(days, closes, se, lab, periods_a)
    exps = [e for e in monthly_expiries(days) if e >= "2001-01"]
    ei = [pos[e] for e in exps]
    periods_b = [("2001", "2012"), ("2013", "2026"), ("2019", "2026"), ("2001", "2026")]
    print(f"\n{len(exps)} monthly expiries {exps[0]} .. {exps[-1]}")
    windows(days, closes, [(i - 5, i) for i in ei if i >= 5], "B. Expiration week: long close E-5 -> close E", periods_b)
    windows(days, closes, [(i - 1, i) for i in ei if i >= 1], "   expiry day alone (close E-1 -> close E)", periods_b)
    windows(days, closes, [(i, i + 5) for i in ei if i + 5 < len(days)], "   week after expiry (close E -> close E+5)",
            periods_b)


if __name__ == "__main__":
    main()
