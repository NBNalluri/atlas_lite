#!/usr/bin/env python3
"""Market-making scalper on NIFTY options, tick by tick (operator 2 Jan 2027: "try the market making scalper").

Earlier (18 Dec, hft_tape.py) a one-sided passive bracket at 1 lot lost: ~Rs 70 of charges a round trip (1.08 pts a
unit) is larger than the spread. Brokerage is flat per order, so at 50 lots the charges fall to ~0.37 pts a unit
(STT on the sell, exchange fees, GST). This test quotes BOTH sides passively at size.

Data: app depth recordings (data/depth_tick_cache, 5 Oct 2026 onward), legs ATM-1 / ATM / ATM+1 CE and PE, every quote.
Rules, per leg (one position at a time, 50 lots = 3,250 units):
  - flat, 09:20-15:00, spread >= MIN_SPR: post a bid at the best bid and an offer at the best ask, live 1 s later
    (our quotes are ~1 s late). Cancel and re-post when the best price moves away from ours.
  - the first side filled opens the position (the other is cancelled); then rest an exit at the entry's opposite
    price (long at bid b0 -> offer at a0).
  - stop: the far-side quote moves S pts against the entry -> exit as a taker; time stop H s -> taker; 15:14 square-off.
Fill models (no queue position is recorded):
  through - filled only when the opposite quote trades through our price (ask <= our bid). Conservative.
  touch   - also filled when our price level disappears from the book (best bid drops below our bid). Optimistic:
            it assumes we were at the front of the queue.
Also: WIDE quotes (best bid - OFF / best ask + OFF, re-centred every 5 s), the usual maker answer to being slow.
Reported: gross points a unit (spread earned minus adverse moves), net Rs a trade after charges, trades a day,
split into first half / second half of the days.
"""
from __future__ import annotations

import glob
import math
import os
import pickle
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, pstdev

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

C = "/Users/babunalluri/MyWork/atlas_lite/data/depth_tick_cache"
Q = 65 * 50
DELAY = 1.0
T_ON, T_OFF, T_SQ = 9 * 3600 + 20 * 60, 15 * 3600, 15 * 3600 + 14 * 60
GRID = [(model, ms, s, h, 0.0) for model in ("through", "touch") for ms in (0.1, 0.2, 0.3, 0.5)
        for s in (1.0, 3.0) for h in (60, 300)]
# wider quotes: bid at best bid - OFF, offer at best ask + OFF; exit target = the entry's far side (spread + 2 x OFF away)
GRID += [(model, 0.0, s, h, off) for model in ("through", "touch") for off in (0.5, 1.0, 2.0, 4.0)
         for s in (3.0, 6.0) for h in (60, 300)]


def run_leg(ticks, model, min_spr, stop, hold, off=0.0):
    """ticks: [(t, bid, ask)] sorted. Returns list of (gross pts a unit, entry px, exit px, side)."""
    out = []
    n = len(ticks)
    i = 0
    while i < n:
        t, b, a = ticks[i]
        if t < T_ON or t > T_OFF or a - b < min_spr - 1e-9:
            i += 1
            continue
        pb, pa, live = b - off, a + off, t + DELAY
        j = i + 1
        side = None
        while j < n:
            tj, bj, aj = ticks[j]
            if tj > T_OFF:
                break
            if tj >= live:
                if aj <= pb or (model == "touch" and bj < pb):
                    side, px = "long", pb
                    break
                if bj >= pa or (model == "touch" and aj > pa):
                    side, px = "short", pa
                    break
                if off == 0 and (bj > pb or aj < pa):  # someone improved: we are no longer at the best, re-post
                    break
                if off and tj - live > 5:  # wide quotes are re-centred every 5 s
                    break
            j += 1
        if side is None:
            i = j if j > i else i + 1
            continue
        t_in = ticks[j][0]
        target = pa if side == "long" else pb
        k = j + 1
        ex = None
        while k < n:
            tk, bk, ak = ticks[k]
            if tk >= t_in + DELAY:
                if side == "long":
                    if bk >= target or (model == "touch" and ak > target):
                        ex = target
                    elif bk <= px - stop or tk - t_in > hold or tk > T_SQ:
                        ex = bk
                else:
                    if ak <= target or (model == "touch" and bk < target):
                        ex = target
                    elif ak >= px + stop or tk - t_in > hold or tk > T_SQ:
                        ex = ak
                if ex is not None:
                    break
            k += 1
        if ex is None:
            break
        g = (ex - px) if side == "long" else (px - ex)
        out.append((g, px, ex, side, px - stop if False else None))
        i = k + 1
    return out


def charges(px_in, px_out, side):
    buy, sell = (px_in, px_out) if side == "long" else (px_out, px_in)
    return kite_nfo_charges([(buy, Q, "buy"), (sell, Q, "sell")])["total"]


def run_day(day):
    with open(f"{C}/{day}.pkl", "rb") as f:
        D = pickle.load(f)
    res = defaultdict(list)
    spreads = []
    for sym, tk in D["opt"].items():
        ticks = [(x[0], x[1], x[2]) for x in tk]
        if len(ticks) < 500:
            continue
        spreads += [a - b for _, b, a in ticks[::50]]
        for g in GRID:
            for gross, pi, po, side, _ in run_leg(ticks, *g):
                res[g].append((gross, gross * Q - charges(pi, po, side)))
    return day, dict(res), spreads


def main():
    days = sorted(os.path.basename(f)[:10] for f in glob.glob(f"{C}/*.pkl"))
    with ProcessPoolExecutor(6) as ex:
        out = sorted(ex.map(run_day, days))
    out = [o for o in out if o[1]]
    n = len(out)
    half = n // 2
    sp = [s for _, _, x in out for s in x]
    sp.sort()
    print(f"days {n} ({out[0][0]} .. {out[-1][0]}); recorded legs' spread: median {sp[len(sp) // 2]:.2f}, "
          f"share >= 0.2: {sum(s >= 0.2 - 1e-9 for s in sp) / len(sp):.0%}, >= 0.5: {sum(s >= 0.5 - 1e-9 for s in sp) / len(sp):.0%}")
    print("charges a round trip at 50 lots, premium 150: Rs "
          f"{kite_nfo_charges([(150, Q, 'buy'), (150, Q, 'sell')])['total']:.0f} = "
          f"{kite_nfo_charges([(150, Q, 'buy'), (150, Q, 'sell')])['total'] / Q:.2f} pts a unit\n")
    print(f"{'model':7s} {'off':>4s} {'minSpr':>6s} {'stop':>4s} {'hold':>4s} {'trades/d':>8s} {'gross pts':>9s} "
          f"{'net Rs/trade':>12s} {'t':>5s} {'half1':>7s} {'half2':>7s} {'Rs/day':>8s}")
    for g in GRID:
        a = [x for _, r, _ in out[:half] for x in r.get(g, [])]
        b = [x for _, r, _ in out[half:] for x in r.get(g, [])]
        allv = a + b
        if not allv:
            continue
        net = [x[1] for x in allv]
        sd = pstdev(net) or 1
        t = mean(net) / sd * math.sqrt(len(net))
        print(f"{g[0]:7s} {g[4]:4.1f} {g[1]:6.1f} {g[2]:4.0f} {g[3]:4d} {len(allv) / n:8.0f} {mean(x[0] for x in allv):+9.3f} "
              f"{mean(net):+12,.0f} {t:+5.1f} {mean(x[1] for x in a):+7,.0f} {mean(x[1] for x in b):+7,.0f} "
              f"{sum(net) / n:+8,.0f}")


if __name__ == "__main__":
    main()
