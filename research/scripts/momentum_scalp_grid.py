#!/usr/bin/env python3
"""Momentum scalper: stop / target sweep, tick by tick (operator 1 Jan 2027: "adjust stop loss and target points if
required and try to find an edge there").

Same signals and data as momentum_scalp_ticks.py (depth recordings, buy at the ask, sell at the bid). Entries are
taken with a 120-second gap after the previous signal of the same setting (not one-at-a-time), so every stop / target
pair is scored on the SAME entries. Targets 3-40 option points, stops 3-30, time stop 30 min (and 10 min).
Honesty: cells are ranked on Oct-Nov (TRAIN) and judged on Dec (TEST); with ~700 cells some look good by luck.
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, pstdev

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
import glob  # noqa: E402

import momentum_scalp_ticks as M  # noqa: E402
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

TS = (3, 5, 8, 10, 15, 20, 30, 40)
SS = (3, 5, 8, 10, 15, 20, 30)
HOLDS = (600, 1800)
GAP = 120
SIGS = [(300, x, p) for x in (10, 20) for p in (0, 1.2)] + [(60, x, p) for x in (8, 12, 16) for p in (0, 1.2)] + \
       [("rand", 0, 0)]


def path(ticks, t_sig):
    import bisect
    i = bisect.bisect_right([x[0] for x in ticks], t_sig) if False else None
    lo, hi = 0, len(ticks)
    while lo < hi:
        mid = (lo + hi) // 2
        if ticks[mid][0] <= t_sig:
            lo = mid + 1
        else:
            hi = mid
    if lo >= len(ticks) or ticks[lo][0] - t_sig > 5 or ticks[lo][2] < 5:
        return None
    t0, e = ticks[lo][0], ticks[lo][2]
    bids = [(t - t0, b) for t, b, *_ in ticks[lo + 1:] if t - t0 <= max(HOLDS) and t <= M.TSQ]
    return (e, bids) if bids else None


def score(e, bids, T, S, hold):
    out = None
    for dt, b in bids:
        if dt > hold:
            break
        out = b
        if b >= e + T or b <= e - S:
            break
    if out is None:
        return None
    return (out - e) * M.LOT - kite_nfo_charges([(e, M.LOT, "buy"), (out, M.LOT, "sell")])["total"]


def day_run(day):
    D = M.load(day)
    if len(D["spot"]) < 1000:
        return day, {}
    sp = M.per_second(D["spot"])
    fu = M.per_second(D["fut"]) if D["fut"] else {}
    em = M.ema_state(sp)
    TL = M.atm_timeline(D)
    res = defaultdict(list)
    for sig in SIGS:
        W, X, P = sig
        last = -10**9
        for s in range(M.T1, M.TLAST + 1):
            if s - last < GAP:
                continue
            if W == "rand":
                if s % 300:
                    continue
                sides = ("CE", "PE")
            else:
                if s not in sp or s - W not in sp:
                    continue
                e9, e21 = em.get(s // 60 - 1, (None, None))
                if e9 is None:
                    continue
                mv = sp[s] - sp[s - W]
                side = "CE" if (e9 > e21 and mv >= X) else "PE" if (e9 < e21 and -mv >= X) else None
                if not side:
                    continue
                if W == 300:
                    c = [sp.get((s // 60 - k) * 60 - 1) for k in (0, 1, 2)]
                    if None in c or not ((c[0] > c[1] > c[2]) if side == "CE" else (c[0] < c[1] < c[2])):
                        continue
                if P:
                    r = fu.get(s)
                    if r is None or (side == "CE" and r < P) or (side == "PE" and r > 1 / P):
                        continue
                sides = (side,)
            for side in sides:
                sym = M.atm_symbol(TL, s, side)
                pth = path(D["opt"][sym], s) if sym else None
                if not pth:
                    continue
                last = s
                for T in TS:
                    for S in SS:
                        for h in HOLDS:
                            v = score(*pth, T, S, h)
                            if v is not None:
                                res[(sig, T, S, h)].append(v)
    return day, dict(res)


def st(xs):
    if len(xs) < 2 or not pstdev(xs):
        return 0, 0
    return mean(xs), mean(xs) / (pstdev(xs) / math.sqrt(len(xs)))


def main():
    days = sorted(f.rsplit("/", 1)[1][:10] for f in glob.glob(f"{M.C}/*.pkl"))
    tr, te = defaultdict(list), defaultdict(list)
    with ProcessPoolExecutor(6) as ex:
        for day, r in ex.map(day_run, days):
            for k, v in r.items():
                (tr if day < "2026-12-01" else te)[k] += v
    keys = sorted(set(tr) | set(te), key=str)
    rows = []
    for k in keys:
        a, b = st(tr[k]), st(te[k])
        rows.append((k, len(tr[k]), a[0], a[1], len(te[k]), b[0], b[1]))
    pos_both = [r for r in rows if r[2] > 0 and r[5] > 0]
    print(f"{len(days)} days; TRAIN Oct-Nov, TEST Dec; {len(rows)} cells (signal x target x stop x hold)")
    print(f"cells positive on TRAIN: {sum(1 for r in rows if r[2] > 0)}; on TEST: {sum(1 for r in rows if r[5] > 0)};"
          f" on both: {len(pos_both)}\n")

    def show(r):
        (sig, T, S, h), n1, m1, t1, n2, m2, t2 = r
        sg = "random every 5 min" if sig[0] == "rand" else f"{sig[1]:2d} pts/{sig[0]:3d}s pressure {sig[2] or 'off'}"
        return (f"  {sg:28s} +{T:<2d}/-{S:<2d} hold {h // 60:2d}m | TRAIN n {n1:5d} ₹{m1:+6.0f} t {t1:+5.1f}"
                f" | TEST n {n2:5d} ₹{m2:+6.0f} t {t2:+5.1f}")
    print("Top 15 on TRAIN (min 100 trades), with their TEST:")
    for r in sorted([r for r in rows if r[1] >= 100], key=lambda r: -r[3])[:15]:
        print(show(r))
    print("\nPositive on both (min 50 trades each), by the weaker t:")
    for r in sorted([r for r in pos_both if r[1] >= 50 and r[4] >= 50], key=lambda r: -min(r[3], r[6]))[:20]:
        print(show(r))
    print("\nBest target / stop per signal, all days pooled (hold 30m):")
    for sig in SIGS:
        cand = [(k, tr[k] + te[k]) for k in keys if k[0] == sig and k[3] == 1800]
        k, xs = max(cand, key=lambda kv: st(kv[1])[1])
        m, t = st(xs)
        print(f"  {str(sig):18s} best +{k[1]}/-{k[2]}: n {len(xs)} ₹{m:+.0f} t {t:+.1f}")


if __name__ == "__main__":
    main()
