#!/usr/bin/env python3
"""Open-print bias as a SCALPER, tick by tick (operator 2 Jan 2027: "also test the open-print bias as a scalper").

Background (27-28 Nov 2026): the exchange's OPEN print for NIFTY options sits above the first real tradable price
(ATM straddle +35 pts on expiry days, OTM legs +9 pts on other days). That made backtests lie. The question here:
is there anything TRADABLE in the opening minutes, using only real quotes (buy at the ask, sell at the bid)?

Data: the app's depth recordings (data/recordings/depth-*.jsonl.gz, 5 Oct 2026 onward), every NIFTY quote
09:15:00-09:45:00. ATM = the strike nearest the first spot print after 09:15:00 (the recorder's own "+0" label is
stale before the open). Previous close = the last spot of the previous recording day.

Setups (1 lot = 65, exchange + broker charges, entry within 5 s of the signal or skipped):
  S_fade  - SELL the ATM CE / PE / straddle at the first real bid at or after 09:15:00 + d (d = 0, 15, 30, 60 s);
            cover at the ask after 60 / 120 / 300 s, or with a stop / target on the ask. Tests "the opening premium is rich".
  B_gap   - BUY the gap-side ATM option (open > prev close -> CE) at the first ask, +10 / -5 on the bid, 30-min cap.
  B_fade  - BUY the opposite side of the gap, same exits.
  B_m60   - at 09:16:00, BUY the side of the first minute's spot move if |move| >= m (0, 10, 20 pts), same exits.
Also prints the average ATM straddle mid and spread by second, 09:15:00-09:20:00 (the decay curve).
Split: first half of days vs second half (pass bar: positive in both halves, t >= 1.5 overall).
"""
from __future__ import annotations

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
C = "/Users/babunalluri/MyWork/atlas_lite/data/depth_open_cache"
LOT = 65
O = 9 * 3600 + 15 * 60
END = 9 * 3600 + 45 * 60


def sec(ts):
    return int(ts[11:13]) * 3600 + int(ts[14:16]) * 60 + float(ts[17:23])


def parse(path):
    day = path.rsplit("depth-", 1)[1][:10]
    out = f"{C}/{day}.pkl"
    if os.path.exists(out):
        return day
    spot, last_spot, opt = [], None, defaultdict(list)
    with gzip.open(path, "rt") as f:
        for line in f:
            if '"index":"nifty"' not in line:
                continue
            d = json.loads(line)
            t = sec(d["ts"])
            if d.get("spot") and t >= O:
                last_spot = float(d["spot"])
            if t < O or t > END:
                continue
            if d.get("spot"):
                spot.append((t, float(d["spot"])))
            leg = d["leg"]
            b, a = d.get("bid") or 0, d.get("ask") or 0
            if leg not in ("fut", "held") and b > 0 and a > b and a - b <= 5:
                opt[(d["strike"], leg[-2:])].append((t, float(b), float(a)))
    os.makedirs(C, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"spot": spot, "opt": dict(opt), "close": last_spot}, f)
    return day


def load(day):
    with open(f"{C}/{day}.pkl", "rb") as f:
        return pickle.load(f)


def first_after(ticks, t, within=5):
    for x in ticks:
        if x[0] >= t:
            return x if x[0] - t <= within else None
    return None


def at_or_before(ticks, t):
    last = None
    for x in ticks:
        if x[0] > t:
            break
        last = x
    return last


def ch(buy, sell):
    return kite_nfo_charges([(buy, LOT, "buy"), (sell, LOT, "sell")])["total"]


def buy_bracket(ticks, t_sig, tgt=10.0, stp=5.0, cap=1800):
    e = first_after(ticks, t_sig)
    if not e or e[2] < 5:
        return None
    t_in, px = e[0], e[2]
    out = None
    for t, b, a in ticks:
        if t <= t_in:
            continue
        if t - t_in > cap:
            break
        out = b
        if b >= px + tgt or b <= px - stp:
            break
    if out is None:
        return None
    return (out - px) * LOT - ch(px, out)


def sell_trade(ticks, t_sig, hold, tgt=None, stp=None):
    e = first_after(ticks, t_sig)
    if not e or e[1] < 5:
        return None
    t_in, px = e[0], e[1]
    out = None
    for t, b, a in ticks:
        if t <= t_in:
            continue
        if t - t_in > hold:
            break
        out = a
        if tgt is not None and a <= px - tgt:
            break
        if stp is not None and a >= px + stp:
            break
    if out is None:
        return None
    return (px - out) * LOT - ch(out, px)


def run_day(args):
    day, prev_close = args
    D = load(day)
    sp = D["spot"]
    if len(sp) < 100 or prev_close is None:
        return day, {}, None
    s0 = sp[0][1]
    strikes = sorted({k for (k, s) in D["opt"]})
    if not strikes:
        return day, {}, None
    K = min(strikes, key=lambda k: abs(k - s0))
    ce, pe = D["opt"].get((K, "CE"), []), D["opt"].get((K, "PE"), [])
    if len(ce) < 50 or len(pe) < 50:
        return day, {}, None
    res = {}
    for d in (0, 15, 30, 60):
        for hold in (60, 120, 300):
            for leg, tk in (("CE", ce), ("PE", pe)):
                res[f"S_fade d{d} h{hold} {leg}"] = sell_trade(tk, O + d, hold)
            a, b = res[f"S_fade d{d} h{hold} CE"], res[f"S_fade d{d} h{hold} PE"]
            res[f"S_fade d{d} h{hold} straddle"] = a + b if a is not None and b is not None else None
        for tgt, stp in ((3, 6), (5, 10), (10, 20)):
            for leg, tk in (("CE", ce), ("PE", pe)):
                res[f"S_fade d{d} tgt{tgt}/stp{stp} {leg}"] = sell_trade(tk, O + d, 1800, tgt, stp)
    gap = s0 - prev_close
    side, other = (ce, pe) if gap > 0 else (pe, ce)
    for tgt, stp in ((10, 5), (5, 5), (20, 10)):
        res[f"B_gap +{tgt}/-{stp}"] = buy_bracket(side, O, tgt, stp)
        res[f"B_fade +{tgt}/-{stp}"] = buy_bracket(other, O, tgt, stp)
        s60 = at_or_before(sp, O + 60)
        mv = s60[1] - s0 if s60 else 0
        for m in (0, 10, 20):
            key = f"B_m60 >={m} +{tgt}/-{stp}"
            if abs(mv) >= m and mv != 0:
                res[key] = buy_bracket(ce if mv > 0 else pe, O + 60, tgt, stp)
    curve = {}
    for s in range(0, 301, 15):
        a, b = at_or_before(ce, O + s), at_or_before(pe, O + s)
        if a and b and a[0] >= O and b[0] >= O:
            curve[s] = ((a[1] + a[2]) / 2 + (b[1] + b[2]) / 2, (a[2] - a[1]) + (b[2] - b[1]))
    return day, res, curve


def main():
    files = sorted(glob.glob(f"{R}/depth-*.jsonl.gz"))
    with ProcessPoolExecutor(6) as ex:
        days = sorted(ex.map(parse, files))
    closes = {d: load(d)["close"] for d in days}
    jobs = [(d, closes[days[i - 1]] if i else None) for i, d in enumerate(days)]
    with ProcessPoolExecutor(6) as ex:
        out = list(ex.map(run_day, jobs))
    out = [o for o in out if o[1]]
    n = len(out)
    print(f"days with an opening: {n} ({out[0][0]} .. {out[-1][0]})")
    half = n // 2
    curves = defaultdict(list)
    for _, _, c in out:
        for s, v in (c or {}).items():
            curves[s].append(v)
    print("\nATM straddle mid / spread by second after 09:15:00 (average of days):")
    base = None
    for s in sorted(curves):
        mids = [v[0] for v in curves[s]]
        spr = [v[1] for v in curves[s]]
        m = mean(mids)
        base = base or m
        print(f"  +{s:3d}s  n={len(mids):2d}  mid {m:7.1f}  vs +0s {m - base:+6.1f}  spread {mean(spr):4.2f}")
    keys = sorted({k for _, r, _ in out for k in r})
    rows = []
    for k in keys:
        a = [r[k] for _, r, _ in out[:half] if r.get(k) is not None]
        b = [r[k] for _, r, _ in out[half:] if r.get(k) is not None]
        allv = a + b
        if len(allv) < 10:
            continue
        sd = pstdev(allv) or 1
        t = mean(allv) / sd * math.sqrt(len(allv))
        rows.append((k, len(allv), mean(allv), t, mean(a) if a else float("nan"), mean(b) if b else float("nan")))
    rows.sort(key=lambda x: -x[3])
    print(f"\n{'setup':34s} {'n':>3s} {'avg Rs':>8s} {'t':>5s} {'half1':>8s} {'half2':>8s}  pass?")
    for k, cnt, m, t, h1, h2 in rows:
        ok = "PASS" if h1 > 0 and h2 > 0 and t >= 1.5 else ""
        print(f"{k:34s} {cnt:3d} {m:8.0f} {t:5.2f} {h1:8.0f} {h2:8.0f}  {ok}")
    print(f"\n{sum(1 for r in rows if r[4] > 0 and r[5] > 0 and r[3] >= 1.5)} of {len(rows)} setups pass "
          "(positive in both halves, t >= 1.5). With this many setups, 1-3 passes are expected by chance.")


if __name__ == "__main__":
    main()
