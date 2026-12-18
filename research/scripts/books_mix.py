#!/usr/bin/env python3
"""Can the books be mixed into an edge? (operator 18 Dec 2026: "can we figure out anything based on all the books we
have .. mix where there is an edge"). Two pre-registered mixes, no new parameters searched:

A  Portfolio: NIFTY eve +-1% strangle (sell_stress model, daily NSE prices) + SENSEX eve-close +-0.5% strangle (real
   1-min) in the same expiry week, Aug 2023 - Jul 2026 (the weeks both exist). Combining two real premiums with
   correlation < 1 should raise the Sharpe without any search.
B  Vol-buy model as a veto on selling: the model forecasts NIFTY's move vs the straddle-implied move (R). Rule fixed
   before running: skip the strangle when R >= the Vol-buy cut (top 10% of 2023-24 R) — the same cut the Vol-buy book
   buys on. SENSEX: R at 14:00 on the eve (before the 15:25 entry; causal). NIFTY: R at 09:30 on the eve (14 min AFTER
   the 09:16 entry, so read it as 'exit at 09:30 when R is high' — approximate).
The buying books (model vote, Supertrend, Darvas, size + colour, LLM) are not mixed in: each tested at AUC ~0.50 and a
blend of coin flips is a coin flip (the model vote already IS a 12-model blend); paper ledgers are 2-4 weeks, far too
short to fit weights on.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import date
from pathlib import Path
from statistics import mean, pstdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eve_intraday as EI  # noqa: E402
import sell_stress as SS  # noqa: E402
from eve_strangle_dsr import dsr, eve_series, exp_max_sr, moments  # noqa: E402


def wk(d):
    y, w, _ = date.fromisoformat(d).isocalendar()
    return (y, w)


def line(lab, x):
    if len(x) < 3:
        print(f"  {lab:46} n {len(x)}")
        return
    sr, sk, ku = moments(x)
    eq = pk = dd = 0.0
    for v in x:
        eq += v
        pk = max(pk, eq)
        dd = min(dd, eq - pk)
    print(f"  {lab:46} weeks {len(x):3d} avg ₹{mean(x):+6,.0f} t {sr * math.sqrt(len(x)):+5.2f} won "
          f"{sum(1 for v in x if v > 0) / len(x):4.0%} worst ₹{min(x):+8,.0f} maxDD ₹{dd:+9,.0f}")


def main():
    opt, day, _ = SS.load()
    nif = {wk(e): (e, v) for e, v in eve_series(opt, day, 0.01, 1.0, 0.0, 0.0)}
    res, _ = EI.run("SENSEX", 20, 0.005, 0.5)
    sen = {wk(e): (e, v) for e, v in res.items()}
    common = sorted(set(nif) & set(sen))
    print(f"A  Portfolio, weeks with both books: {len(common)} ({common[0]} .. {common[-1]})")
    a = [nif[w][1] for w in common]
    b = [sen[w][1] for w in common]
    both = [x + y for x, y in zip(a, b)]
    ma, mb = mean(a), mean(b)
    corr = mean((x - ma) * (y - mb) for x, y in zip(a, b)) / (pstdev(a) * pstdev(b))
    line("NIFTY eve ±1%", a)
    line("SENSEX eve-close ±0.5%", b)
    line("BOTH (sum)", both)
    print(f"  weekly P&L correlation {corr:+.2f}; both lose the same week: "
          f"{sum(1 for x, y in zip(a, b) if x < 0 and y < 0)} of {len(common)}")
    sr, sk, ku = moments(both)
    for n in (150, 1000):  # same trial counts as eve_strangle_dsr; var of Sharpe taken from its 30 NIFTY cells (0.086)
        print(f"  DSR of BOTH at N {n}: {dsr(sr, sk, ku, len(both), exp_max_sr(0.086 ** 2, n)):.3f}")
    h = len(both) // 2
    line("BOTH first half", both[:h])
    line("BOTH second half", both[h:])

    print("\nB  Vol-buy forecast (R) as a veto on selling")
    rows = json.load(open(Path(__file__).resolve().parent / "deep_buy_size_rows_rich.json"))
    R = {(r["d"], r["T"]): r["R"] for r in rows}
    cut = sorted(r["R"] for r in rows if not r["exp"] and r["d"] <= "2024-12-31")
    cut = cut[int(len(cut) * 0.9)]
    sess = sorted(day)
    print(f"  cut R >= {cut:.3f} (top 10% of 2023-24 non-expiry slots)")
    for name, series, slot in (("NIFTY eve ±1% (R 09:30, approx.)", nif, "09:30"),
                               ("SENSEX eve-close (R 14:00, causal)", sen, "14:00")):
        keep, skip, nor = [], [], 0
        for w, (e, v) in sorted(series.items()):
            i = next((j for j, d in enumerate(sess) if d >= e), None)
            eve = sess[i - 1] if i else None
            r = R.get((eve, slot))
            if r is None:
                nor += 1
                continue
            (skip if r >= cut else keep).append(v)
        print(f"  {name} — weeks with an R reading {len(keep) + len(skip)}, no reading {nor}")
        line("    traded (R below cut)", keep)
        line("    skipped (R at or above cut)", skip)
        line("    all (no veto)", keep + skip)


if __name__ == "__main__":
    main()
