#!/usr/bin/env python3
"""Mind map study 29 (22 Dec 2026): option-BUYING rules from YouTube videos (study 28's web pass could not read
YouTube; here the videos' own descriptions / chapter titles were read with yt-dlp metadata — caption downloads were
refused, HTTP 429). Only videos whose text gives a testable rule; NIFTY only (operator). Rules FROZEN before running;
vague parts fixed to the stated reading. Engine / fills / periods: optchart_kit.py (study 28).
Run: .venv/bin/python research/scripts/youtube_buy_sweep.py

Y1 BTST "50% premium trigger" — Trading Edge by PhonePe Invest (Sanket), youtube.com/watch?v=9IADhg-bMSg (81k views,
   Nov 2026; claims a 2019-26 backtest). From the chapter list: at 09:20 mark one CE and one PE priced ₹50-75 (nearest
   ₹62.50); buy a leg when it trades 50% above its 09:20 price (stop order, until 15:20); stop -50% from entry; target
   +75 premium points; otherwise sell at the next day's 09:25 open; CE and PE independent, once each.
   Reading A: every day whose contract still trades tomorrow (not expiry day). Reading B: only the day before expiry.
   Overnight: stop / target checked on today's and the next morning's 1-min highs / lows (a gap through fills at the
   open). Next-day prices = the same contract in the next day's cache.
Y2 EMA 9/21 cross + VWAP filter, 5-min NIFTY, 1:2 — SAHI (youtube.com/watch?v=Hwq7wsAHjZo, 55k) and the "₹10,000"
   video (youtube.com/watch?v=Lo9vH_CmUxQ, 61k). EMA9 crosses above EMA21 on a 5-min close with the close above VWAP ->
   buy ATM CE next minute (mirror PE); index stop = the signal bar's low (high for PE), target 2x that risk; one at a
   time, 3 a day, 09:20-14:30, out 15:14.
Y3 2-day trend + 09:40 range retest — Trading With Sidhant (youtube.com/watch?v=3uBZItiNeo4, 42k). Trend: the last two
   sessions both closed up (CE only) or both down (PE only), else no trade. Range = 09:15-09:39 high / low. After a
   5-min close beyond the range in the trend's direction, the first 1-min bar that comes back to within 5 pts of the
   broken edge and closes beyond it = retest -> buy ATM next minute; index stop = range middle, target 2x risk; 1 a day,
   until 14:30, out 15:14.
Y4 EMA 9/21 crossover, 15-min NIFTY, intraday — Trading with Groww (youtube.com/watch?v=I-sLWtM1QMw, 105k; their own
   spot backtest +10,855 pts gross 2020-26, 48.5% won, no costs). Cross up -> ATM CE, cross down -> ATM PE, exit on the
   opposite cross (which reverses) or 15:14; EMAs continuous across days.
Y5 Fibonacci 50-61.8% pullback + EMA cloud, 5-min — Dhan Tamil (youtube.com/watch?v=DZipabKhA-k). Cloud = EMA 8 / 21;
   leg = last confirmed 3-bar swing low -> highest high since (up leg; mirror for down); a 5-min bar whose low enters
   the 50-61.8% zone and closes as a rejection candle (green, lower wick >= body, close above the 50% level) with EMA8 >
   EMA21 -> buy ATM CE next minute; index stop = that bar's low, target = the leg high; 3 a day, 09:30-14:30, out 15:14.

Not tested (no rule in the text): Pushkar Raj Thakur "Sniper scalping" (428k; algo-software promo), AbhishekXTrades
"Zero to Hero" (139k), Himanshu Arora "Nifty Sniper" (paid indicator), AlgoTest portfolio (rules only in the video),
Taming Nifty Renko (= study 28 #11, no data); selling videos (The Option School, Kirubakaran Rajendran, S. Sisodiya).
"""
from __future__ import annotations

import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from optchart_kit import (HALF, LOT, OPEN, SQ, Spec, build_days, kite_nfo_charges, line, period,  # noqa: E402
                          resample, run, tstat, x_index_levels)
from outside_buy_sweep import GLOBAL, RND_LVL, M, build_global, g_day, ichart  # noqa: E402


# ------------------------------------------------------------------ Y1 BTST (custom two-day executor)
def btst_day(day, nxt, rng=None):
    """Returns list of (side, net). rng given -> random-baseline version (random entry minute, same exits)."""
    out = []
    m0 = M("09:20")
    for side in ("CE", "PE"):
        K = day.pick(side, m0, lambda p: 50 <= p <= 75, "near:62.5")
        if K is None:
            continue
        b, b2 = day.bars(K, side), nxt.bars(K, side)
        x0 = b[m0 - OPEN] if b else None
        if not x0 or not b2:
            continue
        lv = x0[4] * 1.5
        em, fill = None, None
        if rng is None:
            for x in b[m0 + 1 - OPEN: M("15:20") - OPEN + 1]:
                if x and x[2] >= lv:
                    em, fill = x[0], max(lv, x[1])
                    break
        else:
            em = rng.randrange(m0 + 1, M("15:20"))
            x = b[em - OPEN]
            fill = x[1] if x else None
        if em is None or fill is None:
            continue
        buy = fill + HALF
        sl, tg = buy * 0.5, buy + 75
        res = None
        path = [x for x in b[em + 1 - OPEN:] if x] + [x for x in b2[: M("09:25") - OPEN] if x]
        for x in path:
            if x[3] <= sl:
                f = min(x[1], sl)
                res = f - HALF - 0.05 * (buy - f)
                break
            if x[2] >= tg:
                res = max(x[1], tg) - HALF
                break
        if res is None:
            x = b2[M("09:25") - OPEN]
            if not x:
                continue
            res = x[1] - HALF
        res = max(0.05, res)
        out.append((side, (res - buy) * LOT - kite_nfo_charges([(buy, LOT, "buy"), (res, LOT, "sell")])["total"]))
    return out


def run_btst(days, eve_only):
    rng = random.Random(5)
    tr, rnd, side, daily = defaultdict(list), defaultdict(list), defaultdict(list), []
    for i in range(len(days) - 1):
        day, nxt = days[i], days[i + 1]
        if day.expiry or (eve_only and not nxt.expiry):
            continue
        r = btst_day(day, nxt)
        if not r:
            continue
        p = period(day.d)
        tr[p] += [v for _, v in r]
        daily.append((day.d, sum(v for _, v in r)))
        for s, v in r:
            side[(p, s)].append(v)
        rr = btst_day(day, nxt, rng)
        rnd[p] += [v for _, v in rr][: len(r)]
    perday = defaultdict(list)
    for d, v in daily:
        perday[period(d)].append(v)
    return dict(tr=tr, perday=perday, rnd=rnd, side=side, daily=daily)


# ------------------------------------------------------------------ Y2 EMA9/21 + VWAP, 5-min
def y2(day):
    G, ch = GLOBAL[5], ichart(day, 5)
    idx = g_day(day, 5)
    if len(idx) != len(ch["b"]):
        return []
    e9, e21 = _ema_global(5, 9), _ema_global(5, 21)
    out = []
    for j, i in enumerate(idx):
        r = G["rows"][i]
        m, h, lo, c = r[1], r[3], r[4], r[5]
        v = ch["vw"][j]
        if e9[i - 1] <= e21[i - 1] and e9[i] > e21[i] and c > v and c - lo > 0:
            out.append({"m": m, "side": "CE", "K": day.atm(m), "isl": lo, "itgt": c + 2 * (c - lo)})
        elif e9[i - 1] >= e21[i - 1] and e9[i] < e21[i] and c < v and h - c > 0:
            out.append({"m": m, "side": "PE", "K": day.atm(m), "isl": h, "itgt": c - 2 * (h - c)})
    return out


_EMA = {}


def _ema_global(n, k):
    if (n, k) not in _EMA:
        from optchart_kit import ema
        _EMA[(n, k)] = ema(GLOBAL[n]["c"], k)
    return _EMA[(n, k)]


# ------------------------------------------------------------------ Y3 2-day trend + 09:40 range retest
CLOSES = {}


def y3(day):
    ds = sorted(CLOSES)
    k = ds.index(day.d)
    if k < 3:
        return []
    c1, c2, c3 = CLOSES[ds[k - 1]], CLOSES[ds[k - 2]], CLOSES[ds[k - 3]]
    trend = "CE" if (c1 > c2 > c3) else "PE" if (c1 < c2 < c3) else None
    if not trend:
        return []
    w = [x for x in day.idx[: M("09:40") - OPEN] if x]
    hi, lo = max(x[2] for x in w), min(x[3] for x in w)
    mid = (hi + lo) / 2
    broke = False
    for b in resample(day.idx, 5):
        if not b or b[0] < M("09:44"):
            continue
        if not broke and ((trend == "CE" and b[4] > hi) or (trend == "PE" and b[4] < lo)):
            broke = b[0]
            break
    if not broke:
        return []
    for x in day.idx[broke + 1 - OPEN: M("14:29") - OPEN]:
        if not x:
            continue
        if trend == "CE" and x[3] <= hi + 5 and x[4] >= hi:
            return [{"m": x[0], "side": "CE", "K": day.atm(x[0]), "isl": mid, "itgt": x[4] + 2 * (x[4] - mid)}]
        if trend == "PE" and x[2] >= lo - 5 and x[4] <= lo:
            return [{"m": x[0], "side": "PE", "K": day.atm(x[0]), "isl": mid, "itgt": x[4] - 2 * (mid - x[4])}]
    return []


# ------------------------------------------------------------------ Y4 EMA9/21 crossover 15-min
def y4(day):
    G = GLOBAL[15]
    e9, e21 = _ema_global(15, 9), _ema_global(15, 21)
    out = []
    for i in g_day(day, 15):
        m = G["rows"][i][1]
        if e9[i - 1] <= e21[i - 1] and e9[i] > e21[i]:
            out.append({"m": m, "side": "CE", "K": day.atm(m)})
        elif e9[i - 1] >= e21[i - 1] and e9[i] < e21[i]:
            out.append({"m": m, "side": "PE", "K": day.atm(m)})
    opp = {"CE": {c["m"] for c in out if c["side"] == "PE"}, "PE": {c["m"] for c in out if c["side"] == "CE"}}
    for c in out:
        c["opp"] = opp[c["side"]]
    return out


def x_opp(st, m, ob, ib):
    return ob[4] if m in st["opp"] else None


# ------------------------------------------------------------------ Y5 Fib 50-61.8% pullback + EMA 8/21 cloud
PIV = {}


def y5(day):
    G = GLOBAL[5]
    rows = G["rows"]
    e8, e21 = _ema_global(5, 8), _ema_global(5, 21)
    if "p3" not in PIV:
        hs, ls = [], []
        for k in range(3, len(rows) - 3):
            if rows[k][3] == max(rows[x][3] for x in range(k - 3, k + 4)):
                hs.append((k + 3, k))
            if rows[k][4] == min(rows[x][4] for x in range(k - 3, k + 4)):
                ls.append((k + 3, k))
        PIV["p3"] = (hs, ls)
    hs, ls = PIV["p3"]
    out = []
    for i in g_day(day, 5):
        r = rows[i]
        m, o, h, lo, c = r[1], r[2], r[3], r[4], r[5]
        if not (M("09:29") <= m <= M("14:29")):
            continue
        sl_ = [k for conf, k in ls if conf < i]
        sh_ = [k for conf, k in hs if conf < i]
        if sl_ and e8[i] > e21[i]:
            a = sl_[-1]
            top = max(rows[x][3] for x in range(a, i))
            base = rows[a][4]
            z50, z62 = top - 0.5 * (top - base), top - 0.618 * (top - base)
            body = abs(c - o)
            if top > base and lo <= z50 and lo >= z62 - 1e-9 and c > o and (min(o, c) - lo) >= body and c > z50:
                out.append({"m": m, "side": "CE", "K": day.atm(m), "isl": lo, "itgt": top})
                continue
        if sh_ and e8[i] < e21[i]:
            a = sh_[-1]
            bot = min(rows[x][4] for x in range(a, i))
            base = rows[a][3]
            z50, z62 = bot + 0.5 * (base - bot), bot + 0.618 * (base - bot)
            body = abs(c - o)
            if base > bot and h >= z50 and h <= z62 + 1e-9 and c < o and (h - max(o, c)) >= body and c < z50:
                out.append({"m": m, "side": "PE", "K": day.atm(m), "isl": h, "itgt": bot})
    return out


def main():
    days = build_days()
    build_global(days)
    for d in days:
        x = d.ib(M("15:14"))
        if x:
            CLOSES[d.d] = x[4]
    print(f"{len(days)} days {days[0].d} .. {days[-1].d}\n")
    for name, eve in (("Y1 BTST 50% trigger, ₹50-75 at 09:20, next-day 09:25 (PhonePe Trading Edge) — A all days",
                       False), ("Y1 B: only the day before expiry", True)):
        print(line(name, run_btst(days, eve)), flush=True)
    specs = [
        Spec("Y2 EMA9/21 cross + VWAP, 5-min, 1:2 (SAHI / ₹10k video)", y2, x_index_levels(), ("09:20", "14:30"),
             3, rnd_check=RND_LVL),
        Spec("Y3 2-day trend + 09:40 range retest (Trading With Sidhant)", y3, x_index_levels(), ("09:41", "14:30"),
             1, rnd_check=RND_LVL),
        Spec("Y4 EMA9/21 crossover 15-min, intraday (Trading with Groww)", y4, x_opp, ("09:16", "15:10"), 999,
             rnd_check=RND_LVL),
        Spec("Y5 Fib 50-61.8% pullback + EMA 8/21 cloud (Dhan Tamil)", y5, x_index_levels(), ("09:30", "14:30"), 3,
             rnd_check=RND_LVL),
    ]
    for sp in specs:
        print(line(sp.name, run(sp, days)), flush=True)


if __name__ == "__main__":
    main()
