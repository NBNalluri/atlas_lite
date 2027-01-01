#!/usr/bin/env python3
"""Momentum scalper +10 / -5, TICK BY TICK (operator 1 Jan 2027: "for this scalper check tick by tick").

Data: the app's depth recordings data/recordings/depth-YYYY-MM-DD.jsonl.gz (5 Oct 2026 - 1 Jan 2027): every quote
change of the NIFTY future and the ATM, ATM+1 and ATM-1 weekly CE / PE, with best bid / ask, ~3-4 rows a second a
leg. No volume is recorded (and the index has none): "volume" is read as order-book pressure on the future, the total
resting buy quantity / sell quantity (buy_qty / sell_qty).

Signal (checked every second 09:20-14:45, one trade at a time):
  direction : EMA9 > EMA21 on NIFTY 1-minute closes built from the ticks (up) / below (down)
  momentum  : NIFTY moved >= X points in the last W seconds in that direction (W 300 with X 10/15/20/30, the minute
              test's rule; W 60 with X 8/12/16, a faster read)
  pressure  : future buy_qty / sell_qty >= P for up (<= 1/P for down); P = 0 -> not used
Entry: buy the ATM CE (up) / PE (down) at its ASK on the next quote. Exit on that option's own quotes: sold at the BID
when bid >= entry + 10 (target) or bid <= entry - 5 (stop), else at the bid after 30 minutes (or 15:14). Quotes with
bid <= 0, ask <= bid or a spread > 3 pts are skipped. 1 lot 65, Kite charges.
Baseline: the same bracket entered every 5 minutes, CE and PE, no signal.
Days are cached in data/depth_tick_cache/ (git-ignored) on the first run.
"""
from __future__ import annotations

import bisect
import glob
import gzip
import json
import math
import os
import pickle
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, pstdev

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

R = "/Users/babunalluri/MyWork/atlas_lite/data/recordings"
C = "/Users/babunalluri/MyWork/atlas_lite/data/depth_tick_cache"
LOT, T, S, HOLD = 65, 10.0, 5.0, 1800
T0, T1, TLAST, TSQ = 9 * 3600 + 15 * 60 + 30, 9 * 3600 + 20 * 60, 14 * 3600 + 45 * 60, 15 * 3600 + 14 * 60


def sec(ts):  # "2026-12-30T09:15:01.794+05:30" -> seconds of day (float)
    return int(ts[11:13]) * 3600 + int(ts[14:16]) * 60 + float(ts[17:23])


def parse(path):
    day = path.rsplit("depth-", 1)[1][:10]
    out = f"{C}/{day}.pkl"
    if os.path.exists(out):
        return day
    spot, fut, opt = [], [], defaultdict(list)
    with gzip.open(path, "rt") as f:
        for line in f:
            if '"index":"nifty"' not in line:
                continue
            d = json.loads(line)
            t = sec(d["ts"])
            if t < T0 or t > 15 * 3600 + 30 * 60:
                continue
            if d.get("spot"):
                spot.append((t, float(d["spot"])))
            leg = d["leg"]
            b, a = d.get("bid") or 0, d.get("ask") or 0
            if leg == "fut":
                if d.get("buy_qty") and d.get("sell_qty"):
                    fut.append((t, float(d["buy_qty"]) / float(d["sell_qty"])))
            elif leg != "held" and b > 0 and a > b and a - b <= 3:
                opt[d["symbol"]].append((t, float(b), float(a), d["strike"], leg[-2:], leg))
    os.makedirs(C, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"spot": spot, "fut": fut, "opt": dict(opt)}, f)
    return day


def load(day):
    with open(f"{C}/{day}.pkl", "rb") as f:
        return pickle.load(f)


def per_second(series):
    """Last value at or before each whole second, as a dict sec -> value, from T0 to 15:30."""
    out, i, last = {}, 0, None
    for s in range(T0, 15 * 3600 + 30 * 60):
        while i < len(series) and series[i][0] <= s:
            last = series[i][1]
            i += 1
        if last is not None:
            out[s] = last
    return out


def bracket(ticks, t_sig):
    """Buy at the ask of the first quote after t_sig; exit at the bid on +T / -S / time. -> (net ₹, exit sec, why)."""
    lo = 0
    hi = len(ticks)
    while lo < hi:  # first tick with time > t_sig
        mid = (lo + hi) // 2
        if ticks[mid][0] <= t_sig:
            lo = mid + 1
        else:
            hi = mid
    if lo >= len(ticks) or ticks[lo][0] - t_sig > 5:
        return None
    t_in, _, e = ticks[lo][0], ticks[lo][1], ticks[lo][2]
    if e < 5:
        return None
    out, t_out, why = None, None, "time"
    for t, b, a, *_ in ticks[lo + 1:]:
        if t - t_in > HOLD or t > TSQ:
            break
        out, t_out = b, t
        if b >= e + T:
            why = "T"
            break
        if b <= e - S:
            why = "S"
            break
    if out is None:
        return None
    pnl = (out - e) * LOT - kite_nfo_charges([(e, LOT, "buy"), (out, LOT, "sell")])["total"]
    return pnl, t_out, why, e


def ema_state(sp):
    """EMA9 / EMA21 of 1-minute closes, known at each second (last completed minute)."""
    e9 = e21 = None
    st = {}
    for m in range(T0 // 60, 15 * 60 + 30):
        c = sp.get(m * 60 + 59)
        if c is not None:
            e9 = c if e9 is None else e9 + (c - e9) * 0.2
            e21 = c if e21 is None else e21 + (c - e21) * 2 / 22
        st[m] = (e9, e21)
    return st


def atm_timeline(D):
    """side -> (times, symbols) of every quote carrying the +0 label, sorted by time."""
    out = {}
    for side in ("CE", "PE"):
        ev = sorted((x[0], sym) for sym, ticks in D["opt"].items() for x in ticks if x[5] == "+0" + side)
        out[side] = ([e[0] for e in ev], [e[1] for e in ev])
    return out


def atm_symbol(TL, t, side):
    """The +0 leg's symbol quoted most recently at or before t (within 30 s)."""
    ts, syms = TL[side]
    i = bisect.bisect_right(ts, t) - 1
    return syms[i] if i >= 0 and ts[i] >= t - 30 else None


def run_day(day, grid):
    D = load(day)
    if len(D["spot"]) < 1000:
        return day, {}
    sp = per_second(D["spot"])
    fu = per_second(D["fut"]) if D["fut"] else {}
    em = ema_state(sp)
    TL = atm_timeline(D)
    res = defaultdict(list)
    for key in grid:
        W, X, P = key
        free = 0
        for s in range(T1, TLAST + 1):
            if s < free or s not in sp or s - W not in sp:
                continue
            e9, e21 = em.get(s // 60 - 1, (None, None))
            if e9 is None:
                continue
            mv = sp[s] - sp[s - W]
            side = "CE" if (e9 > e21 and mv >= X) else "PE" if (e9 < e21 and -mv >= X) else None
            if not side:
                continue
            if W == 300:  # the minute rule's "last 3 closes each beyond the one before", on 1-min closes
                c = [sp.get((s // 60 - k) * 60 - 1) for k in (0, 1, 2)]
                if None in c or not ((c[0] > c[1] > c[2]) if side == "CE" else (c[0] < c[1] < c[2])):
                    continue
            if P:
                r = fu.get(s)
                if r is None or (side == "CE" and r < P) or (side == "PE" and r > 1 / P):
                    continue
            sym = atm_symbol(TL, s, side)
            if not sym:
                continue
            b = bracket(D["opt"][sym], s)
            if not b:
                continue
            res[key].append(b[:3])
            free = int(b[1]) + 1
    for s in range(T1, TLAST + 1, 300):
        for side in ("CE", "PE"):
            sym = atm_symbol(TL, s, side)
            b = bracket(D["opt"][sym], s) if sym else None
            if b:
                res["base"].append(b[:3])
    return day, dict(res)


def summ(lab, rows, nd):
    if not rows:
        return f"{lab}: no trades"
    xs = [r[0] for r in rows]
    t = mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0
    dec = [r for r in rows if r[2] in "TS"]
    hit = sum(1 for r in dec if r[2] == "T") / max(1, len(dec))
    return (f"{lab}: n {len(xs):5d} avg ₹{mean(xs):+5.0f} t {t:+5.1f} won {sum(1 for x in xs if x > 0) / len(xs):4.0%}"
            f" target {hit:4.0%} of decided, time-outs {sum(1 for r in rows if r[2] == 'time') / len(rows):3.0%},"
            f" {len(xs) / nd:4.1f}/day, ₹{sum(xs) / nd:+7,.0f}/day, total ₹{sum(xs):+,.0f}")


def main():
    files = sorted(glob.glob(f"{R}/depth-*.jsonl.gz"))
    with ProcessPoolExecutor(6) as ex:
        days = sorted(ex.map(parse, files))
    grid = [(300, x, p) for x in (10, 15, 20, 30) for p in (0, 1.2)] + [(60, x, p) for x in (8, 12, 16) for p in (0, 1.2)]
    allres = defaultdict(list)
    by_half = defaultdict(lambda: defaultdict(list))
    with ProcessPoolExecutor(6) as ex:
        for day, r in ex.map(run_day, days, [grid] * len(days)):
            for k, v in r.items():
                allres[k] += v
                by_half[k]["Oct-Nov" if day < "2026-12-01" else "Dec-Jan"] += v
    nd = len(days)
    print(f"{nd} recorded days {days[0]} .. {days[-1]}; NIFTY ATM weekly option, buy at ask, sell at bid, "
          f"+{T:.0f} / -{S:.0f}, hold <= {HOLD // 60} min, 1 lot {LOT}, Kite charges. Break-even target rate before"
          f" spread and costs: {S / (S + T):.0%}\n")
    print(summ("baseline, no signal, every 5 min CE + PE", allres["base"], nd))
    for k in grid:
        W, X, P = k
        lab = f"move >= {X:2d} pts in {W:3d}s, pressure {'x' + str(P) if P else 'off '}"
        print(summ(lab, allres[k], nd))
        print("      " + " | ".join(f"{h}: " + (f"n {len(v)} avg ₹{mean(x[0] for x in v):+.0f}" if v else "none")
                                    for h, v in sorted(by_half[k].items(), reverse=True)))


if __name__ == "__main__":
    main()
