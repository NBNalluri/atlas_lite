#!/usr/bin/env python3
"""Hero Zero (Sanket Thakar, slide shown at a seminar; operator 15 Dec 2026: "can you backtest this?").

Rules as stated on the slide:
  1 NIFTY weekly options, expiry day only.      2 Start tracking after 09:20.
  3 Buy the CE or PE closest to 0.50 delta when that option shows 10% positive momentum.
  4 Calls and puts evaluated independently (both can trade the same day).
  5 Stop 20% per leg.   6 Target 600% per leg.   7 No re-entry.   8 Square off by 15:15.

The slide does not define "10% positive momentum" or which strike, so three readings are tested:
  A  strike = ATM at 09:20 (nearest 50 to spot, ~0.50 delta), fixed; trigger = option trades 10% above its 09:20 close.
  B  strike = ATM at 09:20, fixed; trigger = option trades 10% above its LOW since 09:20 (a bounce off the low).
  C  strike re-picked every minute (current ATM); trigger = that option 10% above its low since 09:20.
Fills: trigger level + 0.5 (a stop-buy order filled at the level; optimistic) and, as a check, the next minute's
open + 0.5. Stop at entry x 0.80 - 0.5 - 5% of the distance (or the minute's open if it gapped through); target at
entry x 7 - 0.5; else 15:15 close - 0.5. Kite charges, 1 lot (65). Real 1-min option prices (HF), Aug 2023 - May 2026,
146 expiry days. Baseline: same strike and exits, entry at a random minute 09:21-14:30 (500 draws a day-leg).
SEARCH Aug 2023 - Dec 2024 / TEST Jan 2025 on (the slide's numbers were not tuned here, so both periods are out of
sample for this rule set; the 2025-26 period is still marked as the reused one in INDEX.md).
"""
from __future__ import annotations

import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from buy_research_kit import HALF, HM, LOT, fmt, kite_nfo_charges, load, mins, stats  # noqa: E402

START, LAST_ENTRY, SQUARE = mins("09:21"), mins("15:00"), mins("15:15")


def bar(leg, m):
    x = leg.get(HM[m])
    return tuple(float(v) for v in x[:4]) if x else None


def run_leg(leg, entry_m, buy, stop, target, end=SQUARE):
    """Exit of a long bought at `buy` during minute entry_m; stop / target checked from the next minute."""
    lvl, tgt = buy * (1 - stop), buy * (1 + target)
    for m in range(entry_m + 1, end + 1):
        b = bar(leg, m)
        if not b:
            continue
        o, h, lo, c = b
        if lo <= lvl:
            return min(o, lvl) - HALF - 0.05 * max(0.0, buy - lvl)
        if h >= tgt:
            return max(o, tgt) - HALF if o >= tgt else tgt - HALF
    for m in range(end, end - 15, -1):
        b = bar(leg, m)
        if b:
            return b[3] - HALF
    return None


def net(buy, out):
    out = max(0.05, out)
    return (out - buy) * LOT - kite_nfo_charges([(buy, LOT, "buy"), (out, LOT, "sell")])["total"]


def trigger(day, side, mode, mom):
    """First (entry minute, trigger price, strike) for this side, or None."""
    spot920 = day["idx"].get("09:20", day["idx"]["09:15"])[3]
    k0 = round(spot920 / 50) * 50
    leg0 = day["opt"].get((k0, side))
    if mode in ("A", "B") and not leg0:
        return None
    ref = bar(leg0, mins("09:20")) if leg0 else None
    if mode == "A":
        if not ref:
            return None
        lvl = ref[3] * (1 + mom)
        for m in range(START, LAST_ENTRY + 1):
            b = bar(leg0, m)
            if b and b[1] >= lvl:
                return m, max(lvl, b[0]), k0
        return None
    if mode.startswith("D"):  # D<n>f / D<n>r: +mom within the last n minutes; f = 09:20 ATM fixed, r = rolling ATM
        n, rolling = int(mode[1:-1]), mode.endswith("r")
        for m in range(START, LAST_ENTRY + 1):
            spot = day["idx"].get(HM[m])
            if not spot:
                continue
            k = round(spot[3] / 50) * 50 if rolling else k0
            leg = day["opt"].get((k, side))
            b = bar(leg, m) if leg else None
            if not b:
                continue
            past = next((bar(leg, j)[3] for j in range(m - n, m - n - 3, -1) if j >= mins("09:15") and bar(leg, j)),
                        None)
            if past and b[1] >= past * (1 + mom):
                return m, max(past * (1 + mom), b[0]), k
        return None
    lows: dict[int, float] = {}
    for m in range(mins("09:20"), LAST_ENTRY + 1):
        spot = day["idx"].get(HM[m])
        if not spot:
            continue
        k = k0 if mode == "B" else round(spot[3] / 50) * 50
        for kk, lg in day["opt"].items():  # keep running lows of every strike of this side
            if kk[1] != side:
                continue
            b = bar(lg, m)
            if b:
                if m > mins("09:20") and kk[0] == k and kk[0] in lows and b[1] >= lows[kk[0]] * (1 + mom):
                    return m, max(lows[kk[0]] * (1 + mom), b[0]), k
                lows[kk[0]] = min(lows.get(kk[0], b[2]), b[2])
    return None


def period(d):
    return "2023-24" if d < "2025-01-01" else "2025-26"


def main():
    D = load()
    days = sorted(d for d in D if D[d]["expiry_day"])
    print(f"{len(days)} expiry days {days[0]} .. {days[-1]}\n")
    random.seed(7)
    trig = {(d, s, mode): trigger(D[d], s, mode, 0.10) for d in days for s in ("CE", "PE") for mode in "ABC"}

    def evaluate(mode, stop, target, fill="level"):
        res = defaultdict(list)
        for d in days:
            for s in ("CE", "PE"):
                t = trig[(d, s, mode)]
                if not t:
                    continue
                m, px, k = t
                leg = D[d]["opt"][(k, s)]
                if fill == "level":
                    buy, em = px + HALF, m
                else:
                    b = bar(leg, m + 1)
                    if not b:
                        continue
                    buy, em = b[0] + HALF, m + 1
                out = run_leg(leg, em, buy, stop, target)
                if out is not None:
                    res[period(d)].append((d, s, net(buy, out), out / buy - 1))
        return res

    def show(label, res):
        for p in ("2023-24", "2025-26"):
            xs = [r[2] for r in res[p]]
            hits = sum(1 for r in res[p] if r[3] >= 5.9)
            print(f"  {label:44} {p}: {fmt(stats(xs), len(xs))} | 600% hits {hits} | total ₹{sum(xs):+,.0f}")

    print("== Rules as stated (stop 20%, target 600%, 15:15), entry filled at the trigger level")
    for mode, name in (("A", "A 10% over 09:20 close, fixed ATM"), ("B", "B 10% off the low, fixed ATM"),
                       ("C", "C 10% off the low, rolling ATM")):
        show(name, evaluate(mode, 0.20, 6.0))
    print("\n== Same, filled at the NEXT minute's open (a market order after the signal)")
    for mode in "ABC":
        show(f"{mode} next-minute fill", evaluate(mode, 0.20, 6.0, fill="next"))

    print("\n== Reading A by year and by side")
    res = evaluate("A", 0.20, 6.0)
    allr = res["2023-24"] + res["2025-26"]
    for y in ("2023", "2024", "2025", "2026"):
        for s in ("CE", "PE"):
            xs = [r[2] for r in allr if r[0][:4] == y and r[1] == s]
            print(f"  {y} {s}: {fmt(stats(xs), len(xs))}")
    trig_days = sum(1 for d in days if trig[(d, 'CE', 'A')] or trig[(d, 'PE', 'A')])
    print(f"  days with at least one trigger: {trig_days} of {len(days)}; best trades:",
          sorted((round(r[2]) for r in allr), reverse=True)[:5])

    print("\n== Baseline: same strike (09:20 ATM), same exits, RANDOM entry minute 09:21-14:30")
    rnd = defaultdict(list)
    for d in days:
        for s in ("CE", "PE"):
            k0 = round(D[d]["idx"].get("09:20", D[d]["idx"]["09:15"])[3] / 50) * 50
            leg = D[d]["opt"].get((k0, s))
            if not leg:
                continue
            for _ in range(20):
                m = random.randint(START, mins("14:30"))
                b = bar(leg, m)
                if not b:
                    continue
                out = run_leg(leg, m, b[0] + HALF, 0.20, 6.0)
                if out is not None:
                    rnd[period(d)].append(net(b[0] + HALF, out))
    for p in ("2023-24", "2025-26"):
        print(f"  random entry {p}: {fmt(stats(rnd[p]), len(rnd[p]))}")

    print("\n== Grid on reading A (momentum x stop x target), avg ₹ a trade 2023-24 / 2025-26")
    print("  mom  stop  target  |  2023-24           2025-26")
    for mom in (0.05, 0.10, 0.20, 0.30):
        tg = {(d, s): trigger(D[d], s, "A", mom) for d in days for s in ("CE", "PE")}
        for stop in (0.10, 0.20, 0.30, 0.50):
            for target in (1.0, 3.0, 6.0):
                out = defaultdict(list)
                for (d, s), t in tg.items():
                    if not t:
                        continue
                    m, px, k = t
                    buy = px + HALF
                    o = run_leg(D[d]["opt"][(k, s)], m, buy, stop, target)
                    if o is not None:
                        out[period(d)].append(net(buy, o))
                a, b = stats(out["2023-24"]), stats(out["2025-26"])
                print(f"  {mom:4.0%} {stop:4.0%} {target:6.0%}  |  ₹{a[0]:+6,.0f} t{a[1]:+4.1f}   ₹{b[0]:+6,.0f} t{b[1]:+4.1f}"
                      f"   n {len(out['2023-24'])}/{len(out['2025-26'])}")


if __name__ == "__main__":
    main()
