#!/usr/bin/env python3
"""A 'selector' book (operator 1 Jan 2027: "each book is winning at some situation .. can we have a book which can
identify that situation and trade that setup at that time?").

Books with a history back to 2019 (daily NSE option open / high / low / close, data/nifty_opt_ohlc_wide.pkl, as in
sell_stress.py; 1 lot = 65, slippage 1 pt a fill, broker charges):
  EVE   NIFTY eve +-1% strangle, sold at the eve's open, +100% leg stops, held to the expiry close   (dated the eve)
  EXP   expiry-day ATM straddle, sold at the open, +50% leg stops, close                           (expiry days)
  SSTR  ATM straddle sold at the open on other days, +50% leg stops, bought back at the close
  LSTR  ATM straddle bought at the open, sold at the close (every day)
  BRK   opening-range / previous-day / box breakouts as NIFTY futures, +0.4% / -0.2%, 0.067% cost (breakout_genuine.py)
Morning conditions (known before the 09:15 entry): VIX at the open, VIX 5-day change (to yesterday), gap, yesterday's
range / VIX-implied, NIFTY vs its 20-day average, 5-day return, 20-day realised vol / VIX, gamma reading (previous
day's OI), sessions to expiry, weekday.

Pre-registered: rules learned on TRAIN (May 2019 - Dec 2023) only, judged once on TEST (Jan 2024 - Nov 2026).
  S1 per book, the ONE condition (terciles, cut points from TRAIN) whose positive TRAIN cells give the most TRAIN
     profit; trade the book only in cells with a positive TRAIN mean.
  S2 as S1 but a cell is traded only if its TRAIN t >= 2 (strict).
  S3 per book, the best PAIR of conditions (3 x 3 cells, >= 25 TRAIN days a cell), positive TRAIN cells.
Baselines on TEST: CORE = EVE + EXP every week (the passing selling books); ALL = every book every day.
Bar: beat CORE on TEST profit with a worst week no deeper.
"""
from __future__ import annotations

import itertools
import math
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv = sys.argv[:1]
import sell_stress as SS  # noqa: E402

TRAIN_END = "2023-12-31"
QTY, SLIP = SS.QTY, SS.SLIP


def book_series():
    opt, day, vix = SS.load()
    sess = sorted(d for d in day if d in opt and opt[d])
    pnl = defaultdict(dict)  # book -> {date: ₹}
    for w in SS.run(opt, day):
        e = w["expiry"]
        i = sess.index(e) if e in sess else None
        if w.get("eve") is not None and i:
            pnl["EVE"][sess[i - 1]] = w["eve"]
        if w.get("day") is not None:
            pnl["EXP"][e] = w["day"]
    for d in sess:
        rows = opt[d]
        e = rows[0][0]
        L = SS.legs_of(rows)
        ks = sorted({k for (k, t) in L})
        if not ks:
            continue
        k = min(ks, key=lambda s: abs(s - day[d]["o"]))
        if (k, "CE") not in L or (k, "PE") not in L:
            continue
        ce, pe = L[(k, "CE")], L[(k, "PE")]
        if e != d:
            pnl["SSTR"][d] = SS.trade([(ce["o"], [ce]), (pe["o"], [pe])], 0.5, 0.0, 0.0)[0]
        buy = [ce["o"] + SLIP, pe["o"] + SLIP]
        sell = [max(0.05, ce["c"] - SLIP), max(0.05, pe["c"] - SLIP)]
        fills = [(p, QTY, "buy") for p in buy] + [(p, QTY, "sell") for p in sell]
        pnl["LSTR"][d] = (sum(sell) - sum(buy)) * QTY - SS.ch(fills)
    import breakout_genuine as BG
    for r in BG.build():
        d = r["day"]
        if d in day:
            pnl["BRK"][d] = pnl["BRK"].get(d, 0.0) + r["pts"] * day[d]["o"] * QTY
    return pnl, day, vix, sess, opt


def features(day, vix, sess, opt, gamma):
    F = {}
    dl = sorted(day)
    for i, d in enumerate(dl):
        if i < 21 or d not in vix:
            continue
        p = dl[i - 1]
        closes = [day[x]["c"] for x in dl[i - 20:i]]
        rets = np.diff(np.log(closes))
        v = vix[d]
        vprev = [vix.get(x) for x in (dl[i - 1], dl[i - 6])]
        imp = v / 100 / math.sqrt(252)
        e = opt[d][0][0] if d in opt and opt[d] else None
        F[d] = {"vix": v,
                "vix_chg5": (vprev[0] - vprev[1]) if None not in vprev else np.nan,
                "gap": (day[d]["o"] - day[p]["c"]) / day[p]["c"],
                "prev_rng": (day[p]["h"] - day[p]["l"]) / day[p]["c"] / imp,
                "vs_ma20": day[p]["c"] / mean(closes) - 1,
                "ret5": day[p]["c"] / day[dl[i - 6]]["c"] - 1,
                "rv_vix": float(np.std(rets) * math.sqrt(252) * 100 / v),
                "gamma": gamma.get(d, np.nan),
                "to_exp": (sum(1 for x in sess if d <= x < e) if e else np.nan),
                "weekday": date.fromisoformat(d).weekday()}
    return F


def tstat(x):
    return mean(x) / (pstdev(x) / math.sqrt(len(x))) if len(x) > 2 and pstdev(x) else 0.0


def cells_1(train, f, F):
    vals = [F[d][f] for d in train if not np.isnan(F[d][f])]
    if len(set(vals)) < 3:
        return None
    q = np.quantile(vals, [1 / 3, 2 / 3])
    return lambda d: (None if np.isnan(F[d][f]) else int(F[d][f] > q[0]) + int(F[d][f] > q[1]))


def learn(book, P, F, feats, pair, strict):
    train = [d for d in P if d <= TRAIN_END and d in F]
    best = (0.0, None, None, None)  # profit on chosen TRAIN cells, cell function, allowed cells
    combos = itertools.combinations(feats, 2) if pair else ((f,) for f in feats)
    for fs in combos:
        cf = [cells_1(train, f, F) for f in fs]
        if any(c is None for c in cf):
            continue
        key = lambda d, cf=cf: (tuple(c(d) for c in cf) if all(c(d) is not None for c in cf) else None)  # noqa: E731
        by = defaultdict(list)
        for d in train:
            k = key(d)
            if k is not None:
                by[k].append(P[d])
        ok = {k for k, v in by.items() if len(v) >= (25 if pair else 10) and mean(v) > 0 and (not strict or tstat(v) >= 2)}
        prof = sum(sum(by[k]) for k in ok)
        if prof > best[0]:
            best = (prof, key, ok, fs)
    return best


def week(d):
    y, w, _ = date.fromisoformat(d).isocalendar()
    return (y, w)


def report(lab, daily):
    """daily: {date: ₹} on TEST."""
    if not daily:
        print(f"  {lab:40} no trades")
        return
    wk = defaultdict(float)
    for d, v in daily.items():
        wk[week(d)] += v
    eq = pk = dd = 0.0
    for k in sorted(wk):
        eq += wk[k]
        pk = max(pk, eq)
        dd = min(dd, eq - pk)
    w = list(wk.values())
    print(f"  {lab:40} days {len(daily):4d} total ₹{sum(w):+10,.0f} ₹/week {mean(w):+7,.0f} t {tstat(w):+5.2f} "
          f"worst week ₹{min(w):+9,.0f} maxDD ₹{dd:+10,.0f}")


def main():
    import gamma_flip_test as GF
    R, _ = GF.readings()
    gamma = {d: r["share"] for d, r in R.items()}
    pnl, day, vix, sess, opt = book_series()
    F = features(day, vix, sess, opt, gamma)
    feats = ["vix", "vix_chg5", "gap", "prev_rng", "vs_ma20", "ret5", "rv_vix", "gamma", "to_exp", "weekday"]
    books = ["EVE", "EXP", "SSTR", "LSTR", "BRK"]
    print("Books, whole history (₹ a trade, 1 lot):")
    for b in books:
        for lab, lo, hi in (("TRAIN", "0", TRAIN_END), ("TEST", "2024", "9")):
            x = [v for d, v in pnl[b].items() if lo <= d <= hi and d in F]
            print(f"  {b:5} {lab:5} n {len(x):4d} avg ₹{mean(x):+7,.0f} t {tstat(x):+5.2f}")
    test = lambda b: {d: v for d, v in pnl[b].items() if d > TRAIN_END and d in F}  # noqa: E731
    print("\nTEST (Jan 2024 - Nov 2026), summed by week")
    core = defaultdict(float)
    for b in ("EVE", "EXP"):
        for d, v in test(b).items():
            core[d] += v
    report("CORE: EVE + EXP always", core)
    allb = defaultdict(float)
    for b in books:
        for d, v in test(b).items():
            allb[d] += v
    report("ALL books always", allb)
    for b in books:
        report(f"  {b} always", test(b))
    for name, pair, strict in (("S1 best single condition", False, False), ("S2 single, TRAIN t >= 2", False, True),
                               ("S3 best pair of conditions", True, False)):
        print(f"\n{name}")
        sel = defaultdict(float)
        for b in books:
            prof, key, ok, *fs = learn(b, pnl[b], F, feats, pair, strict)
            if key is None:
                print(f"    {b}: no positive cell on TRAIN -> never traded")
                continue
            picked = {d: v for d, v in test(b).items() if key(d) in ok}
            tr_all = sum(v for d, v in pnl[b].items() if d <= TRAIN_END and d in F)
            print(f"    {b}: condition {fs[0]}, cells {sorted(ok)}; TRAIN ₹{prof:+,.0f} vs always ₹{tr_all:+,.0f}; "
                  f"TEST picked {len(picked)} of {len(test(b))} days, ₹{sum(picked.values()):+,.0f} vs always "
                  f"₹{sum(test(b).values()):+,.0f}")
            for d, v in picked.items():
                sel[d] += v
        report(f"{name}: selector book", sel)


if __name__ == "__main__":
    main()
