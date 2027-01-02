#!/usr/bin/env python3
"""HMM calm filter vs overnight GAP RISK, 2009 - 2026 (operator 2 Jan 2027: "test the HMM calm filter on gap risk").

The eve-close strangle books sell at 15:25 and hold into the next (expiry) day, so their big losses come from the
overnight gap and the next day's move. The frozen HMM in atlas_lite/hmm_regime.py (fitted 20 May 2019 - 31 Jul 2023)
gives a state for each day from the 30 sessions before it, exactly as the books record it. Here it is run on EVERY
trading day, not just eves, over three periods:
  before the fit  Apr 2009 - May 2019  (out of sample, backwards)
  fit period      May 2019 - Jul 2023  (in sample)
  after the fit   Aug 2023 - Dec 2026  (out of sample, forwards)
For day D (the eve): gap = |open(D+1) / close(D) - 1|; move = max |high or low of D+1 / close(D) - 1| (the whole
risk to a short strangle held into D+1).
Does HMM add anything over simple measures? Each baseline flags the SAME share of days as "calm" as the HMM does in
that period, using only data before D: lowest VIX close (D-1), lowest 10-day realized vol, lowest previous-day range.
Data: broker daily NIFTY 50 and India VIX bars (data/kite_history/nifty_vix_daily_ohlc.json).
"""
from __future__ import annotations

import json
import math
import sys

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
from atlas_lite.hmm_regime import state_before  # noqa: E402

RAW = json.load(open("/Users/babunalluri/MyWork/atlas_lite/data/kite_history/nifty_vix_daily_ohlc.json"))
PERIODS = [("before fit 2009-19", "2009-04-15", "2019-05-19"), ("fit 2019-23", "2019-05-20", "2023-07-31"),
           ("after fit 2023-26", "2023-08-01", "2026-12-31")]


def main():
    N, V = RAW["nifty"], RAW["vix"]
    days = sorted(d for d in N if d in V)
    daily = {d: {"o": N[d][0], "h": N[d][1], "l": N[d][2], "c": N[d][3], "vix_close": V[d][3]} for d in days}
    rows = []
    for i in range(40, len(days) - 1):
        d, nx = days[i], days[i + 1]
        window = {x: daily[x] for x in days[i - 31:i]}  # the 30+ sessions before D, like the books' file
        st = state_before(d, window)
        if not st:
            continue
        c = daily[d]["c"]
        gap = abs(daily[nx]["o"] / c - 1) * 100
        move = max(abs(daily[nx]["h"] / c - 1), abs(daily[nx]["l"] / c - 1)) * 100
        p = daily[days[i - 1]]
        rets = [math.log(daily[days[k]]["c"] / daily[days[k - 1]]["c"]) for k in range(i - 10, i)]
        rows.append({"d": d, "state": st["state"], "pcalm": st["p"]["calm"], "gap": gap, "move": move,
                     "vix": p["vix_close"], "rv": math.sqrt(sum(r * r for r in rets) / 10),
                     "rng": (p["h"] - p["l"]) / p["o"]})
    flat = sum(1 for r in rows if r["gap"] < 1e-9)
    print(f"days {len(rows)} ({rows[0]['d']} .. {rows[-1]['d']}); days with open = previous close exactly: {flat}\n")

    def line(name, sel, allr):
        n = len(sel)
        if not n:
            return
        g = sorted(r["gap"] for r in sel)
        for thr in (1.0, 1.5, 2.0):
            pass
        big = {t: sum(r["gap"] > t for r in sel) for t in (1.0, 2.0)}
        mv = {t: sum(r["move"] > t for r in sel) for t in (1.5, 3.0)}
        tot1 = sum(r["gap"] > 1.0 for r in allr)
        print(f"  {name:22s} {n / len(allr):4.0%} of days | median gap {g[n // 2]:.2f}% | gap>1% {big[1.0] / n:5.1%} "
              f"gap>2% {big[2.0] / n:5.1%} | next-day move>1.5% {mv[1.5] / n:5.1%} >3% {mv[3.0] / n:5.1%} | "
              f"holds {big[1.0] / max(1, tot1):4.0%} of all >1% gaps, worst gap {g[-1]:.1f}%")

    for name, a, b in PERIODS:
        R = [r for r in rows if a <= r["d"] <= b]
        if not R:
            continue
        calm = [r for r in R if r["state"] == "calm"]
        k = len(calm)
        print(f"=== {name}: {len(R)} days, {sum(r['gap'] > 1 for r in R)} gaps > 1%, "
              f"{sum(r['gap'] > 2 for r in R)} gaps > 2% ===")
        line("all days", R, R)
        for s in ("calm", "normal", "wild"):
            line(f"HMM {s}", [r for r in R if r["state"] == s], R)
        for key, lab in (("vix", "lowest VIX"), ("rv", "lowest 10-day vol"), ("rng", "lowest prev range")):
            line(f"{lab} (same share)", sorted(R, key=lambda r: r[key])[:k], R)
        # inside the low-VIX half: does HMM calm still separate?
        med = sorted(r["vix"] for r in R)[len(R) // 2]
        lo = [r for r in R if r["vix"] <= med]
        line("low-VIX half & calm", [r for r in lo if r["state"] == "calm"], R)
        line("low-VIX half & not calm", [r for r in lo if r["state"] != "calm"], R)
        print()


if __name__ == "__main__":
    main()
