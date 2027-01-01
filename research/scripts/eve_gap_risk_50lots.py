#!/usr/bin/env python3
"""Gap risk of the eve-close strangle books at 50 paper lots (SENSEX and NIFTY, +-0.5%, +50% leg stops).

A. Weekly P&L at 50 lots from the real 1-minute backtest (eve_intraday, Aug 2023 - Jul 2026), charges at 50-lot size.
   Block bootstrap (4-week blocks) of 52-week years: worst week, annual P&L and max drawdown percentiles.
B. Overnight gap stress. From the same weeks: how the two legs' first expiry-day prints relate to the index gap
   (eve 15:25 -> expiry 09:15 open). Fit: open value of both legs per unit ~ a + b * max(0, |gap| - 0.5%) * S.
   Apply it to every overnight gap 15:25 -> next 09:15 in the long index minute data (NIFTY Apr 2019 - Nov 2026,
   SENSEX Dec 2023 - Dec 2026) and to fixed shocks 1-5%. A gapped leg is bought back at the open (the stop cannot
   act before it). Fills at 50 lots will be worse than the top-of-book prints used here: a lower bound on the loss."""
import json
import math
import sys
from collections import defaultdict
from statistics import mean, median

import numpy as np

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
import eve_intraday as EI  # noqa: E402

LOTS = 50
DIST, STOP = 0.005, 0.5
BOOKS = {"SENSEX": 20, "NIFTY": 65}
KH = "/Users/babunalluri/MyWork/atlas_lite/data/kite_history"
rng = np.random.default_rng(7)


def gap_legs(sym):
    """Per expiry: S at eve 15:25, expiry 09:15 index open, credit (CE+PE ref) and the legs' first expiry-day opens."""
    idx = EI.load_index(sym)
    out = []
    import glob
    for p in sorted(glob.glob(f"{EI.H}/options_{sym}_*.parquet")):
        exp = p.rsplit("_", 1)[1][:10]
        t, days = EI.load_two_days(p)
        if exp not in days or days.index(exp) == 0:
            continue
        eve = days[days.index(exp) - 1]
        ix, ie = idx.get(eve, {}), idx.get(exp, {})
        sp = [ix[h] for h in sorted(ix) if "15:00" <= h <= "15:25"]
        if not sp or "09:15" not in ie:
            continue
        S, O = sp[-1], ie["09:15"]
        bars = defaultdict(list)
        for r in t:
            d = str(r["trading_day"])[:10]
            if d in (eve, exp):
                bars[(int(r["strike"]), r["option_type"])].append((d, str(r["timestamp"])[11:16], r["open"], r["close"]))
        cred = opn = 0.0
        ok = True
        for typ, tgt in (("CE", S * (1 + DIST)), ("PE", S * (1 - DIST))):
            ks = sorted({k for (k, ot) in bars if ot == typ})
            if not ks:
                ok = False
                break
            k = min(ks, key=lambda x: abs(x - tgt))
            b = sorted(bars[(k, typ)])
            ent = [x for x in b if x[0] == eve and "15:00" <= x[1] <= "15:25"]
            first = [x for x in b if x[0] == exp and x[1] <= "09:20"]
            if not ent or not first:
                ok = False
                break
            cred += ent[-1][3]
            opn += first[0][2]
        if ok:
            out.append(dict(exp=exp, S=S, gap=O / S - 1, cred=cred, opn=opn))
    return out


def fit(rows):
    x = np.array([max(0.0, abs(r["gap"]) - DIST) * r["S"] for r in rows])
    y = np.array([r["opn"] for r in rows])
    c = np.array([r["cred"] for r in rows])
    A = np.vstack([np.ones_like(x), x]).T
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    return a, b, float(np.median(c)), float(np.median(np.array([r["cred"] / r["S"] for r in rows])))


def overnight_gaps(sym):
    f = {"NIFTY": "nifty_1m_long.json", "SENSEX": "sensex_1m_long.json"}[sym]
    bars = json.load(open(f"{KH}/{f}"))["bars"]
    last, first = {}, {}
    for b in bars:
        d, hm = b["t"][:10], b["t"][11:16]
        if hm <= "15:25":
            last[d] = b["c"]
        if d not in first:
            first[d] = b["o"]
    days = sorted(first)
    return np.array([first[d2] / last[d1] - 1 for d1, d2 in zip(days, days[1:]) if d1 in last])


def boot(weekly, years=20000, block=4, n=52):
    w = np.array(weekly)
    nb = math.ceil(n / block)
    starts = rng.integers(0, len(w) - block + 1, size=(years, nb))
    paths = np.concatenate([w[starts + j][:, :, None] for j in range(block)], axis=2).reshape(years, -1)[:, :n]
    cum = paths.cumsum(1)
    dd = (cum - np.maximum.accumulate(np.maximum(cum, 0), axis=1)).min(1)
    return paths.sum(1), dd, paths.min(1)


def rs(x):
    return f"₹{x:,.0f}"


for sym, lot in BOOKS.items():
    q = lot * LOTS
    print(f"\n=== {sym} eve-close strangle, {LOTS} lots = {q} units ===")
    res, why = EI.run(sym, q, DIST, STOP)
    xs = [res[e] for e in sorted(res)]
    print("A. backtest:", EI.summ(res))
    w = np.array(xs)
    print(f"   weekly quantiles  1% {rs(np.quantile(w, .01))}  5% {rs(np.quantile(w, .05))}  median {rs(np.median(w))}"
          f"  worst 3: {', '.join(f'{e} {rs(res[e])}' for e in sorted(res, key=res.get)[:3])}")
    yr, dd, wk = boot(xs)
    print(f"   bootstrap year (4-wk blocks, 20k): P&L 5% {rs(np.quantile(yr, .05))}  median {rs(np.median(yr))}"
          f"  P(loss) {np.mean(yr < 0):.0%}")
    print(f"   max drawdown in a year: median {rs(np.median(dd))}  5% {rs(np.quantile(dd, .05))}  1% {rs(np.quantile(dd, .01))}")
    print(f"   worst week in a year:   median {rs(np.median(wk))}  5% {rs(np.quantile(wk, .05))}")

    rows = gap_legs(sym)
    a, b, cred, cred_pct = fit(rows)
    S_now = median([r["S"] for r in rows[-20:]])
    print(f"B. {len(rows)} weeks with both legs' first expiry prints. median credit {cred:.1f} pts ({cred_pct:.3%} of S);"
          f" legs at open ~ {a:.1f} + {b:.2f} x (|gap| - 0.5%) x S")
    big = sorted(rows, key=lambda r: -abs(r["gap"]))[:3]
    for r in big:
        print(f"   {r['exp']} gap {r['gap']:+.2%}: credit {r['cred']:.1f} -> legs at open {r['opn']:.1f}"
              f" = {rs((r['cred'] - r['opn']) * q)} at 50 lots before charges")
    g = overnight_gaps(sym)

    def loss(gp):
        cost = a + b * max(0.0, abs(gp) - DIST) * S_now
        return (cred_pct * S_now - cost) * q

    L = np.array([loss(x) for x in g])
    print(f"   {len(g)} historical overnights ({'2019' if sym == 'NIFTY' else '2023'}-2026), S ~ {S_now:,.0f}:"
          f" |gap| > 1% {np.mean(np.abs(g) > .01):.1%}, > 2% {np.mean(np.abs(g) > .02):.2%}, biggest {g[np.argmax(np.abs(g))]:+.2%}")
    print(f"   open-only P&L at 50 lots: 1% {rs(np.quantile(L, .01))}  0.1% {rs(np.quantile(L, .001))}  worst {rs(L.min())}")
    print("   shocks: " + "  ".join(f"{s:.0%} {rs(loss(s))}" for s in (0.01, 0.02, 0.03, 0.05)))
