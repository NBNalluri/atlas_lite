#!/usr/bin/env python3
"""Mind map study 28 (22 Dec 2026): outside option-BUYING strategies from GitHub / TradingView / Quantsapp / AlgoTest /
blogs, catalogued by a web-research pass (operator: "go through all possible sources ... back test on options buying";
"NIFTY is enough"). Rules below were FROZEN before the first full run; where a source is vague the reading chosen is
stated. Engine, fills and periods: optchart_kit.py. Run: .venv/bin/python research/scripts/outside_buy_sweep.py

Not run: #11 premium Renko (needs a >6-DTE contract with 14 days of history; data holds the nearest weekly only);
#25 expiry max-pain (needs OI; empty from 2025; overlaps OI work). YouTube: no video transcript could be fetched, so
none is a source. Proxies: index VWAP = time-weighted (no index volume); "futures volume" = the 09:15-ATM CE+PE
option volume; futures signals use the index (no futures minutes before Dec 2026). Lot scaling (vignesh bots) -> 1 lot.
Day P&L caps are on realised P&L of closed trades. Random baseline: same count a day, random minute / side, ATM,
same exits where they need only the entry (%, points, time); level- and chart-based exits -> -25% / +50%.

A. Option premium chart
 S01 Quantsapp OCO: ATM (09:15 open) CE & PE own 09:15-09:29 high/low; first leg to trade above its high bought at the
     high (stop order); stop = its range low, target = high + 2 x (high - low); 09:30-14:30; 1 a day; out 15:14.
 S02 Quantsapp "Rs 80" breakout: cheapest CE / PE >= 80 within 10 strikes of ATM, picked 09:29 and 12:59; 1-min close
     = new closing high of the day and RSI14 > 60; CE first; windows 09:30-11:00, 13:00-15:00; stop -30%; at +30% stop
     to cost then trail peak - 30% of the buy; 4 a day, one at a time.
 S03 vigneshA46 marked line (NIFTY): ATM from the 09:15 index close; line = the option's own 09:15 close; buy next
     open when a 1-min close > line and line < (O+H+L+C)/4 < close; exit on a close < line; CE and PE independent;
     day stop +50 pts (₹3,250) per side; 09:16-15:14.
 S04 vigneshA46 VWAP: CE 2 strikes ITM (K-100) and PE (K+100) from the 09:15 close; 1-min close > own VWAP -> buy next
     open; exit on a close < VWAP; independent sides; day stop ±₹3,000 per side; 09:16-15:14.
 S05 AlgoTest VWAP mean reversion: CE nearest ₹200 at 09:29; buy when close < 0.99 x VWAP, sell when close > 1.01 x
     VWAP (1-min); no stop; out 15:14. (S05p: the PE mirror, for reference.)
 S06 Scribd same-strike VWAP: ATM (09:15) CE & PE, 5-min; a bar closes above its VWAP (from at/below) -> buy that leg;
     exit on a 5-min close below VWAP; 3 a day, one at a time; 09:20-14:30.
 S07 vigneshA46 red-candle break: cheapest CE & PE > ₹210 at 09:29; level = high of the latest red 1-min candle;
     stop entry at the level (needs a newer red candle after each trigger); -20 / +20 pts; 2 a day shared; 09:30-14:30.
 S08 vigneshA46 EMA9 retest: CE & PE with the highest price <= ₹90 at 09:19; 5-min close crosses above EMA9, the next
     bar touches EMA9 -> buy at EMA9 (limit); stop = last completed EMA9 - 5 (moves); target = next Fib pivot (P, R1-R3
     from the same contract's previous-day H/L/C; skipped when yesterday was an expiry); day stop +₹2,500; 3 a day.
 S09 vigneshA46 EMA-RSI: cheapest CE & PE > ₹200 at 09:15; 5-min EMA9 crosses above EMA21 with RSI14 > 50; buy-stop
     at that bar's high + 2 for the next 3 bars; -20 / +20 pts; 2 a day shared.
 S10 vigneshA46 RSI scalp: cheapest CE & PE >= ₹210 at 09:15; 3-min RSI14 <= 30 arms, next close with RSI > 30 ->
     buy next open; ±10 pts; re-entry allowed; 09:20-15:00.
 S12 TradingView Options Vision: ATM fixed at 09:29; 1-min close making a new closing high of day after a minute that
     did not; the 2nd such break -> buy next open, once per side; no stop / target, out 15:14. S12g: + gate (CE only
     if the index >= its average close since the open; PE only below).
 S13 AlgoTest sample: ATM at 09:17, each leg's 09:17 open; buy a leg at +20% (stop order); stop -20%, moved up 10 pts
     per 10 pts of gain; independent legs, once each; out 15:14.
 S14 Groww 5-min ORB: index 1-min close beyond the 09:15-09:19 range -> buy ATM next open; stop = that option's own
     09:15-09:19 low; target 1:2; 1 a day; 09:20-14:30. S14q Quantsapp: stop 30 / target 60 index points.
 S15 TradingView CE-PE cross: ATM fixed at the open, re-marked after a 100-pt move; 5-min C - P crosses above +25 -> CE,
     below -25 -> PE; stop -25%, half at +30%, half at +50%, out after 120 min; 3 a day.
B. Straddle chart
 S16 AlgoTest / Tradejini straddle VWAP: ATM (09:15) straddle, 5-min combined premium and its VWAP; at a 15-min index
     close beyond the 09:15-09:44 range, with the straddle above its VWAP and higher than 15 min ago -> buy ATM CE / PE;
     stop -25%, exit on a 5-min straddle close below its VWAP; 2 a day; 09:45-14:30.
 S17 TradingView Momentum Gamma Straddle (expiry days): ATM (09:15) straddle 5-min; close > highest high of 12 prior
     bars, >= 2 prior highs within 10% of the lookback range of that level, body >= 50% of range, volume > 1.5x the
     5-bar average, RSI14 > 60; 10:00-14:45 -> buy the straddle; stops not given: hold 60 min; 1 a day.
C. Index / futures signals
 S18 Power of Stocks 5 EMA: buy CE on 15-min (alert bar high < EMA5; a following fully-below bar with a lower-or-equal
     high replaces it; index trading above the alert high during the next bar -> buy next open; index stop = alert
     low, target 1:3); PE mirror on 5-min (alert low > EMA5); 09:30-14:45; 3 a day.
 S19 TradingView EMA9 x VWAP: 5-min index EMA9 crosses VWAP -> CE ATM-50 / PE ATM+50; +8% target or the opposite cross
     (which reverses); 09:20-15:10.
 S20 vigneshA46 VWAP+EMA5: CE / PE cheapest >= ₹250 at 09:19; after the first EMA5-VWAP cross or 09:45; 1-min index
     close > VWAP with EMA5 > VWAP (onset) -> CE, mirror PE; stop 25 pts, from +35 trail peak - 25; exit when the index
     touches VWAP or EMA5 crosses VWAP against; day +₹5,000 / -₹2,500.
 S21 Quantsapp VWAP + RSI-50 + volume: 5-min index RSI14 crosses 50 on the matching side of VWAP, volume > 2x the
     20-bar average; VIX prev close 12-18; 09:30-14:45; stop -27.5%; 50% at +35%, 30% at +70%, 20% runs; out after
     45 min; 4 a day.
 S22 Quantsapp EMA9 + VWAP + RSI windows: 5-min close above EMA9 and VWAP with RSI > 55 -> CE (mirror < 45 -> PE);
     09:20-10:45 and 13:45-15:10; index stop 0.175%; out if the index is not beyond entry after 10 min; at +0.30% book
     half, other half stop to cost then exit on a 5-min close back through EMA9 or VWAP; 2 a day; out 15:10.
 S23 Quantsapp squeeze confluence: 5-min EMA9 crossed above EMA20 within 3 bars and above; close > VWAP; Bollinger
     (20,2) width up 2 bars in a row from the bottom 20% of the prior 100 bars -> CE (mirror PE); -15% / +30%; 4 a day;
     09:30-14:45; day loss stop ₹3,000.
 S24 Quantsapp swing structure (CE only): 5-min 2-bar fractals; last six swings L1 H1 A B C D with A > L1, B > H1,
     C > A; index above D (09:45-14:30) -> buy ATM CE next open; index stop C, target 1:2; 1 a day.
D. Expiry day
 S26 Quantsapp last-hour fade: at 14:29, NIFTY move over the prior 15 min > 0.3% -> buy ATM against at 14:30; -40% /
     +100%; out 15:25. S26b at 0.15%.
 S27 Gamma Blast Detector: 5-min index bar ending 15:14 or 15:19 with range >= 2x the prior 5 bars' average -> ATM in
     its direction next minute; stop -30%; out 15:28.
 S27b Enrich blog: after 13:45, 5-min index close beyond the day's high / low with ATM option volume > 2x the prior 5
     bars -> ATM in that direction; stop -30%; out 15:14; 1 a day.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean, pstdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
from optchart_kit import (OPEN, SQ, HM, Spec, build_days, dsr, ema, line, mins, resample, rsi, run, tstat,  # noqa
                          vwap, x_any, x_hold, x_index_levels, x_levels, x_pct, x_pts)

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
VIX = json.load(open(ROOT / "data/kite_history/vix_daily_long.json"))
RND_LVL = x_pct(0.25, 0.50)


def M(hm):
    return mins(hm)


def chart(day, K, side, n):
    key = ("ch", K, side, n)
    if key not in day.cache:
        b1 = day.bars(K, side)
        if not b1:
            day.cache[key] = None
        else:
            bs = b1 if n == 1 else resample(b1, n)
            bs = [b for b in bs if b]
            cl = [b[4] for b in bs]
            day.cache[key] = {"b": bs, "c": cl, "vw": vwap(bs), "m": [b[0] for b in bs],
                              "at": {b[0]: i for i, b in enumerate(bs)}}
    return day.cache[key]


def ichart(day, n):
    key = ("ich", n)
    if key not in day.cache:
        bs = [b for b in (day.idx if n == 1 else resample(day.idx, n)) if b]
        day.cache[key] = {"b": bs, "c": [b[4] for b in bs], "vw": vwap(bs, weighted=False),
                          "at": {b[0]: i for i, b in enumerate(bs)}}
    return day.cache[key]


# --------------------------------------------------------------- continuous index 5-min / 15-min (multi-day warm-up)
GLOBAL = {}


def build_global(days):
    for n in (5, 15):
        rows = []
        for day in days:
            for b in resample(day.idx, n):
                if b:
                    rows.append((day.d,) + b)
        cl = [r[5] for r in rows]
        e5, e9, e20 = ema(cl, 5), ema(cl, 9), ema(cl, 20)
        r14 = rsi(cl, 14)
        bbw = []
        for i in range(len(cl)):
            w = cl[max(0, i - 19):i + 1]
            mu = mean(w)
            bbw.append(4 * pstdev(w) / mu if len(w) == 20 else None)
        byday = {}
        for i, r in enumerate(rows):
            byday.setdefault(r[0], []).append(i)
        GLOBAL[n] = dict(rows=rows, c=cl, e5=e5, e9=e9, e20=e20, rsi=r14, bbw=bbw, byday=byday)


def g_day(day, n):
    return GLOBAL[n]["byday"].get(day.d, [])


# ================================================================= A. option premium chart
def s01(day):
    K = day.atm(OPEN, fld=1)
    rng = {}
    for side in ("CE", "PE"):
        b = day.bars(K, side)
        if not b:
            return []
        w = [x for x in b[:15] if x]
        if not w:
            return []
        rng[side] = (max(x[2] for x in w), min(x[3] for x in w), b)
    for m in range(M("09:30"), M("14:30") + 1):
        for side in ("CE", "PE"):
            hi, lo, b = rng[side]
            x = b[m - OPEN]
            if x and x[2] > hi and hi - lo > 0:
                return [{"m": m, "side": side, "K": K, "px": hi, "sl_px": lo, "tgt_px": hi + 2 * (hi - lo)}]
    return []


def s02(day):
    out = []
    for w0, w1, pick_m in (("09:30", "11:00", "09:29"), ("13:00", "15:00", "12:59")):
        pm = M(pick_m)
        atm = day.atm(pm)
        for side in ("CE", "PE"):
            K = day.pick(side, pm, lambda p: p >= 80, "low")
            if K is None or abs(K - atm) > 500:
                continue
            ch = chart(day, K, side, 1)
            r = rsi(ch["c"], 14)
            best = -1e9
            for i, b in enumerate(ch["b"]):
                if M(w0) - 1 <= b[0] <= M(w1) - 1 and i and b[4] > best and r[i] is not None and r[i] > 60:
                    out.append({"m": b[0], "side": side, "K": K, "pri": 0 if side == "CE" else 1})
                best = max(best, b[4])
    out.sort(key=lambda c: (c["m"], c["pri"]))
    return out


def s03(day):
    K = day.atm(OPEN)
    out = []
    for side in ("CE", "PE"):
        b = day.bars(K, side)
        if not b or not b[0]:
            continue
        ln = b[0][4]
        for x in b[1:]:
            if x and x[0] <= SQ:
                a4 = (x[1] + x[2] + x[3] + x[4]) / 4
                if x[4] > ln and ln < a4 < x[4]:
                    out.append({"m": x[0], "side": side, "K": K, "line": ln})
    return out


def x_line(st, m, ob, ib):
    return ob[4] if ob[4] < st["line"] else None


def s04(day):
    K0 = day.atm(OPEN)
    out = []
    for side, K in (("CE", K0 - 100), ("PE", K0 + 100)):
        ch = chart(day, K, side, 1)
        if not ch:
            continue
        for i, b in enumerate(ch["b"]):
            if b[0] > OPEN and b[4] > ch["vw"][i]:
                out.append({"m": b[0], "side": side, "K": K, "vwm": dict(zip(ch["m"], ch["vw"]))})
    return out


def x_below_vwap(k=1.0):
    def f(st, m, ob, ib):
        v = st["vwm"].get(m)
        return ob[4] if v is not None and ob[4] < v * k else None
    return f


def x_above_vwap(k):
    def f(st, m, ob, ib):
        v = st["vwm"].get(m)
        return ob[4] if v is not None and ob[4] > v * k else None
    return f


def s05(day, side="CE"):
    K = day.pick(side, M("09:29"), lambda p: p > 0, "near:200")
    if K is None:
        return []
    ch = chart(day, K, side, 1)
    vwm = dict(zip(ch["m"], ch["vw"]))
    return [{"m": b[0], "side": side, "K": K, "vwm": vwm} for i, b in enumerate(ch["b"])
            if b[0] >= M("09:30") and b[4] < 0.99 * ch["vw"][i]]


def s06(day):
    K = day.atm(OPEN)
    out = []
    for side in ("CE", "PE"):
        ch = chart(day, K, side, 5)
        if not ch:
            continue
        vwm = dict(zip(ch["m"], ch["vw"]))
        for i in range(1, len(ch["b"])):
            if ch["c"][i - 1] <= ch["vw"][i - 1] and ch["c"][i] > ch["vw"][i]:
                out.append({"m": ch["b"][i][0], "side": side, "K": K, "vwm": vwm})
    return out


def s07(day):
    out = []
    for side in ("CE", "PE"):
        K = day.pick(side, M("09:29"), lambda p: p > 210, "low")
        b = day.bars(K, side) if K else None
        if not b:
            continue
        lvl = None
        for x in b:
            if not x:
                continue
            if x[0] >= M("09:30") and lvl is not None and x[2] > lvl:
                out.append({"m": x[0], "side": side, "K": K, "px": lvl})
                lvl = None
            if x[1] > x[4]:
                lvl = x[2]
    return out


def s08(day):
    if day.prev is None:
        return []
    out = []
    for side in ("CE", "PE"):
        K = day.pick(side, M("09:19"), lambda p: p <= 90, "high")
        if K is None:
            continue
        pv = day.prev["opt"].get((K, side))
        ch = chart(day, K, side, 5)
        if not pv or not ch:
            continue
        vals = list(pv.values())
        H, L, C = max(v[1] for v in vals), min(v[2] for v in vals), pv[max(pv)][3]
        P = (H + L + C) / 3
        piv = sorted([P, P + 0.382 * (H - L), P + 0.618 * (H - L), P + (H - L)])
        e9 = ema(ch["c"], 9)
        emam = {}
        for i, b in enumerate(ch["b"]):
            for mm in range(b[0] + 1, b[0] + 6):
                emam[mm] = e9[i]
        b1 = day.bars(K, side)
        for i in range(1, len(ch["b"]) - 1):
            if ch["c"][i - 1] <= e9[i - 1] and ch["c"][i] > e9[i]:
                lv = e9[i]
                for mm in range(ch["b"][i][0] + 1, ch["b"][i][0] + 6):
                    x = b1[mm - OPEN] if mm - OPEN < len(b1) else None
                    if x and x[3] <= lv:
                        tg = next((p for p in piv if p > lv * 1.02), None)
                        if tg:
                            out.append({"m": mm, "side": side, "K": K, "px": lv, "limit": True, "tgt_px": tg,
                                        "emam": emam})
                        break
    return out


def x_ema_stop(st, m, ob, ib):
    e = st["emam"].get(m)
    if e is not None and ob[3] <= e - 5:
        return min(ob[1], e - 5)
    return None


def s09(day):
    out = []
    for side in ("CE", "PE"):
        K = day.pick(side, M("09:15"), lambda p: p > 200, "low")
        ch = chart(day, K, side, 5) if K else None
        if not ch:
            continue
        e9, e21, r = ema(ch["c"], 9), ema(ch["c"], 21), rsi(ch["c"], 14)
        b1 = day.bars(K, side)
        for i in range(1, len(ch["b"])):
            if e9[i - 1] <= e21[i - 1] and e9[i] > e21[i] and r[i] is not None and r[i] > 50:
                lv = ch["b"][i][2] + 2
                for mm in range(ch["b"][i][0] + 1, min(ch["b"][i][0] + 16, SQ)):
                    x = b1[mm - OPEN]
                    if x and x[2] >= lv:
                        out.append({"m": mm, "side": side, "K": K, "px": lv})
                        break
    return out


def s10(day):
    out = []
    for side in ("CE", "PE"):
        K = day.pick(side, M("09:15"), lambda p: p >= 210, "low")
        ch = chart(day, K, side, 3) if K else None
        if not ch:
            continue
        r = rsi(ch["c"], 14)
        armed = False
        for i, b in enumerate(ch["b"]):
            if r[i] is None:
                continue
            if r[i] <= 30:
                armed = True
            elif armed:
                out.append({"m": b[0], "side": side, "K": K})
                armed = False
    return out


def s12(day, gate=False):
    K = day.atm(M("09:29"))
    ich = ichart(day, 1)
    avg, s = {}, 0.0
    for i, b in enumerate(ich["b"]):
        s += b[4]
        avg[b[0]] = (s / (i + 1), b[4])
    out = []
    for side in ("CE", "PE"):
        ch = chart(day, K, side, 1)
        if not ch:
            continue
        best, prev_hi, nb = -1e9, True, 0
        for b in ch["b"]:
            hi = b[4] > best
            if b[0] >= M("09:30") and hi and not prev_hi:
                nb += 1
                if nb == 2:
                    a = avg.get(b[0])
                    ok = not gate or (a and ((side == "CE" and a[1] >= a[0]) or (side == "PE" and a[1] < a[0])))
                    if ok:
                        out.append({"m": b[0], "side": side, "K": K})
                    break
            best = max(best, b[4])
            prev_hi = hi
    return out


def s13(day):
    K = day.atm(M("09:17"))
    out = []
    for side in ("CE", "PE"):
        b = day.bars(K, side)
        x0 = b[M("09:17") - OPEN] if b else None
        if not x0:
            continue
        lv = x0[1] * 1.2
        for x in b[M("09:18") - OPEN:]:
            if x and x[0] <= M("15:00") and x[2] >= lv:
                out.append({"m": x[0], "side": side, "K": K, "px": lv})
                break
    return out


def s14(day, quants=False):
    w = [x for x in day.idx[:5] if x]
    if len(w) < 5:
        return []
    hi, lo = max(x[2] for x in w), min(x[3] for x in w)
    for x in day.idx[5:]:
        if not x or x[0] > M("14:29"):
            break
        side = "CE" if x[4] > hi else "PE" if x[4] < lo else None
        if side:
            K = day.atm(x[0])
            c = {"m": x[0], "side": side, "K": K}
            if quants:
                c.update(isl=x[4] - 30 if side == "CE" else x[4] + 30, itgt=x[4] + 60 if side == "CE" else x[4] - 60)
            else:
                b = day.bars(K, side)
                if not b:
                    return []
                ow = [y for y in b[:5] if y]
                if not ow:
                    return []
                sl = min(y[3] for y in ow)
                nx = b[x[0] + 1 - OPEN]
                if not nx or nx[1] <= sl:
                    return []
                c.update(sl_px=sl, tgt_px=nx[1] + 0.5 + 2 * (nx[1] + 0.5 - sl))
            return [c]
    return []


def s15(day):
    K = day.atm(OPEN)
    out = []
    prev = None
    for m in range(OPEN + 4, SQ, 5):
        s = day.spot(m)
        if s is None:
            continue
        if abs(s - K) > 100:
            K, prev = round(s / 50) * 50, None
            continue
        c, p = day.px(K, "CE", m), day.px(K, "PE", m)
        if c is None or p is None:
            prev = None
            continue
        dlt = c - p
        if prev is not None:
            if prev <= 25 < dlt:
                out.append({"m": m, "side": "CE", "K": K})
            elif prev >= -25 > dlt:
                out.append({"m": m, "side": "PE", "K": K})
        prev = dlt
    return out


# ================================================================= B. straddle chart
def straddle_chart(day, K, n=5):
    key = ("st", K, n)
    if key not in day.cache:
        a, b = chart(day, K, "CE", n), chart(day, K, "PE", n)
        if not a or not b:
            day.cache[key] = None
        else:
            bm = {x[0]: x for x in b["b"]}
            bs = [(x[0], x[1] + bm[x[0]][1], x[2] + bm[x[0]][2], x[3] + bm[x[0]][3],
                   x[4] + bm[x[0]][4], x[5] + bm[x[0]][5]) for x in a["b"] if x[0] in bm]
            day.cache[key] = {"b": bs, "c": [x[4] for x in bs], "vw": vwap(bs), "m": [x[0] for x in bs]}
    return day.cache[key]


def s16(day):
    K0 = day.atm(OPEN)
    st = straddle_chart(day, K0)
    if not st:
        return []
    vwm = dict(zip(st["m"], st["vw"]))
    cm = dict(zip(st["m"], st["c"]))
    w = [x for x in day.idx[:30] if x]
    hi, lo = max(x[2] for x in w), min(x[3] for x in w)
    out = []
    for m in range(M("09:44"), M("14:29"), 15):
        x = day.ib(m)
        if not x or m not in cm or (m - 15) not in cm:
            continue
        rising = cm[m] > vwm[m] and cm[m] > cm[m - 15]
        side = "CE" if x[4] > hi else "PE" if x[4] < lo else None
        if side and rising:
            out.append({"m": m, "side": side, "K": day.atm(m), "svw": vwm, "sc": cm})
    return out


def x_straddle_below(st, m, ob, ib):
    if m in st["sc"] and st["sc"][m] < st["svw"][m]:
        return ob[4]
    return None


def s17(day):
    K = day.atm(OPEN)
    st = straddle_chart(day, K)
    if not st:
        return []
    bs, r = st["b"], rsi(st["c"], 14)
    for i in range(12, len(bs)):
        b = bs[i]
        if not (M("09:59") <= b[0] <= M("14:44")):
            continue
        look = bs[i - 12:i]
        lvl = max(x[2] for x in look)
        span = lvl - min(x[3] for x in look)
        touches = sum(1 for x in look if x[2] >= lvl - 0.1 * span)
        body = abs(b[4] - b[1]) / (b[2] - b[3]) if b[2] > b[3] else 0
        va = mean(x[5] for x in bs[i - 5:i])
        if b[4] > lvl and touches >= 2 and body >= 0.5 and va and b[5] > 1.5 * va and r[i] and r[i] > 60:
            return [{"m": b[0], "side": "CE", "K": K}]
    return []


# ================================================================= C. index / futures signals
def s18(day):
    out = []
    for n, side in ((15, "CE"), (5, "PE")):
        G = GLOBAL[n]
        idx = g_day(day, n)
        alert = None
        for i in idx:
            r = G["rows"][i]
            m, h, lo_, c = r[1], r[3], r[4], r[5]
            if alert is not None:
                ah, al = alert
                # a break during this bar? scan its minutes
                hit = None
                for mm in range(m - n + 1, m + 1):
                    x = day.ib(mm)
                    if x and ((side == "CE" and x[2] > ah) or (side == "PE" and x[3] < al)):
                        hit = mm
                        break
                if hit is not None:
                    if side == "CE":
                        out.append({"m": hit, "side": side, "K": day.atm(hit), "isl": al, "itgt": ah + 3 * (ah - al)})
                    else:
                        out.append({"m": hit, "side": side, "K": day.atm(hit), "isl": ah, "itgt": al - 3 * (ah - al)})
                    alert = None
                    continue
            e = G["e5"][i]
            if side == "CE" and h < e:
                alert = (h, lo_)
            elif side == "PE" and lo_ > e:
                alert = (h, lo_)
            else:
                alert = None
    out.sort(key=lambda c: c["m"])
    return out


def s19(day):
    ch = ichart(day, 5)
    e9 = [GLOBAL[5]["e9"][i] for i in g_day(day, 5)]
    if len(e9) != len(ch["b"]):
        return []
    out = []
    for i in range(1, len(ch["b"])):
        a0, a1 = e9[i - 1] - ch["vw"][i - 1], e9[i] - ch["vw"][i]
        m = ch["b"][i][0]
        if a0 <= 0 < a1:
            out.append({"m": m, "side": "CE", "K": day.atm(m) - 50})
        elif a0 >= 0 > a1:
            out.append({"m": m, "side": "PE", "K": day.atm(m) + 50})
    opp = {"CE": {c["m"] for c in out if c["side"] == "PE"}, "PE": {c["m"] for c in out if c["side"] == "CE"}}
    for c in out:
        c["opp"] = opp[c["side"]]
    return out


def x_opp(st, m, ob, ib):
    return ob[4] if m in st["opp"] else None


def s20(day):
    ch = ichart(day, 1)
    e5 = ema(ch["c"], 5)
    vw = ch["vw"]
    Ks = {s: day.pick(s, M("09:19"), lambda p: p >= 250, "low") for s in ("CE", "PE")}
    start = M("09:45")
    for i in range(1, len(ch["b"])):
        if (e5[i - 1] - vw[i - 1]) * (e5[i] - vw[i]) < 0:
            start = min(start, ch["b"][i][0])
            break
    st = {"vwm": {b[0]: vw[i] for i, b in enumerate(ch["b"])}, "e5m": {b[0]: e5[i] for i, b in enumerate(ch["b"])}}
    out, prev = [], None
    for i, b in enumerate(ch["b"]):
        cond = "CE" if (b[4] > vw[i] and e5[i] > vw[i]) else "PE" if (b[4] < vw[i] and e5[i] < vw[i]) else None
        if b[0] >= start and cond and cond != prev and Ks[cond]:
            out.append({"m": b[0], "side": cond, "K": Ks[cond], **st})
        prev = cond
    return out


def x_s20(st, m, ob, ib):
    v, e = st["vwm"].get(m), st["e5m"].get(m)
    if ib is None or v is None:
        return None
    if st["side"] == "CE" and (ib[3] <= v or e < v):
        return ob[4]
    if st["side"] == "PE" and (ib[2] >= v or e > v):
        return ob[4]
    return None


def opt_vol5(day):
    K = day.atm(OPEN)
    a, b = chart(day, K, "CE", 5), chart(day, K, "PE", 5)
    if not a or not b:
        return {}
    bm = {x[0]: x[5] for x in b["b"]}
    return {x[0]: x[5] + bm.get(x[0], 0) for x in a["b"]}


def s21(day):
    pv = max((d for d in VIX if d < day.d), default=None)
    if not pv or not (12 <= VIX[pv] <= 18):
        return []
    G, ch = GLOBAL[5], ichart(day, 5)
    idx = g_day(day, 5)
    vol = opt_vol5(day)
    vl = [vol.get(G["rows"][i][1]) for i in idx]
    out = []
    for j in range(20, len(idx)):
        i = idx[j]
        m = G["rows"][i][1]
        if not (M("09:29") <= m <= M("14:44")) or vl[j] is None:
            continue
        av = mean(v for v in vl[j - 20:j] if v is not None) if any(v is not None for v in vl[j - 20:j]) else None
        r0, r1 = G["rsi"][i - 1], G["rsi"][i]
        c, v = G["c"][i], ch["vw"][j]
        if not av or vl[j] <= 2 * av or r0 is None:
            continue
        if r0 <= 50 < r1 and c > v:
            out.append({"m": m, "side": "CE", "K": day.atm(m)})
        elif r0 >= 50 > r1 and c < v:
            out.append({"m": m, "side": "PE", "K": day.atm(m)})
    return out


def s22(day):
    G, ch = GLOBAL[5], ichart(day, 5)
    idx = g_day(day, 5)
    if len(idx) != len(ch["b"]):
        return []
    e9m, vwm, cm = {}, {}, {}
    out = []
    for j, i in enumerate(idx):
        m, c = G["rows"][i][1], G["c"][i]
        e9, v, r = G["e9"][i], ch["vw"][j], G["rsi"][i]
        e9m[m], vwm[m], cm[m] = e9, v, c
        inwin = M("09:19") <= m <= M("10:44") or M("13:44") <= m <= M("15:09")
        if not inwin or r is None:
            continue
        if c > e9 and c > v and r > 55:
            out.append({"m": m, "side": "CE", "K": day.atm(m), "ient": c})
        elif c < e9 and c < v and r < 45:
            out.append({"m": m, "side": "PE", "K": day.atm(m), "ient": c})
    for c in out:
        c.update(e9m=e9m, vwm=vwm, cm=cm)
    return out


def x_s22(runner):
    def f(st, m, ob, ib):
        if ib is None:
            return None
        up = st["side"] == "CE"
        e = st["ient"]
        mv = (ib[4] - e) / e * (1 if up else -1)
        adv = ((ib[3] - e) if up else (e - ib[2])) / e
        fav = ((ib[2] - e) if up else (e - ib[3])) / e
        st["best"] = max(st.get("best", 0.0), fav)
        stop = 0.0 if (runner and st["best"] >= 0.003) else -0.00175
        if adv <= stop:
            return ob[4]
        if m >= st["em"] + 10 and st.get("best", 0) <= 0 and mv <= 0:
            return ob[4]
        if not runner and fav >= 0.003:
            return ob[4]
        if runner and st["best"] >= 0.003 and m in st["cm"]:
            c = st["cm"][m]
            if (up and (c < st["e9m"][m] or c < st["vwm"][m])) or (not up and (c > st["e9m"][m] or c > st["vwm"][m])):
                return ob[4]
        return None
    return f


def s23(day):
    G, ch = GLOBAL[5], ichart(day, 5)
    idx = g_day(day, 5)
    if len(idx) != len(ch["b"]):
        return []
    out = []
    for j, i in enumerate(idx):
        m = G["rows"][i][1]
        if not (M("09:29") <= m <= M("14:44")) or i < 105:
            continue
        w = G["bbw"]
        if None in (w[i], w[i - 1], w[i - 2]):
            continue
        prior = sorted(x for x in w[i - 102:i - 2] if x is not None)
        if not prior or not (w[i] > w[i - 1] > w[i - 2] and w[i - 2] <= prior[int(0.2 * len(prior))]):
            continue
        e9, e20, c, v = G["e9"], G["e20"], G["c"][i], ch["vw"][j]
        up_x = any(e9[k - 1] <= e20[k - 1] and e9[k] > e20[k] for k in range(i - 2, i + 1))
        dn_x = any(e9[k - 1] >= e20[k - 1] and e9[k] < e20[k] for k in range(i - 2, i + 1))
        if up_x and e9[i] > e20[i] and c > v:
            out.append({"m": m, "side": "CE", "K": day.atm(m)})
        elif dn_x and e9[i] < e20[i] and c < v:
            out.append({"m": m, "side": "PE", "K": day.atm(m)})
    return out


def swings_upto(n_i):
    """Confirmed 2-bar fractal pivots on the global 5-min series, alternating (extremes merged)."""
    G = GLOBAL[5]
    rows = G["rows"]
    if "piv" not in G:
        piv = []
        for k in range(2, len(rows) - 2):
            h = [rows[x][3] for x in range(k - 2, k + 3)]
            lo = [rows[x][4] for x in range(k - 2, k + 3)]
            if h[2] == max(h) and h[2] > max(h[0], h[1], h[3], h[4]) - 1e-9:
                piv.append((k + 2, "H", rows[k][3]))
            if lo[2] == min(lo):
                piv.append((k + 2, "L", rows[k][4]))
        G["piv"] = piv
    return G["piv"]


def s24(day):
    G = GLOBAL[5]
    piv = swings_upto(0)
    idx = g_day(day, 5)
    if not idx:
        return []
    lo_i, hi_i = idx[0], idx[-1]
    for i in idx:
        m = G["rows"][i][1]
        if not (M("09:44") <= m <= M("14:29")):
            continue
        # alternating swings confirmed by bar i
        seq = []
        for c_i, t, v in piv:
            if c_i > i:
                break
            if seq and seq[-1][0] == t:
                if (t == "H" and v > seq[-1][1]) or (t == "L" and v < seq[-1][1]):
                    seq[-1] = (t, v)
            else:
                seq.append((t, v))
        if len(seq) < 6 or seq[-1][0] != "H":
            continue
        L1, H1, A, B, C, D = [s[1] for s in seq[-6:]]
        if not (A > L1 and B > H1 and C > A and G["c"][i] <= D):
            continue
        for mm in range(m + 1, min(m + 6, M("14:30")) + 1):
            x = day.ib(mm)
            if x and x[2] > D:
                return [{"m": mm, "side": "CE", "K": day.atm(mm), "isl": C, "itgt": D + 2 * (D - C)}]
    return []


# ================================================================= D. expiry day
def s26(day, th=0.003):
    a, b = day.spot(M("14:14")), day.spot(M("14:29"))
    if not a or not b or abs(b / a - 1) <= th:
        return []
    side = "PE" if b > a else "CE"
    return [{"m": M("14:29"), "side": side, "K": day.atm(M("14:29"))}]


def s27(day):
    bs = [b for b in resample(day.idx, 5) if b]
    for i in range(5, len(bs)):
        b = bs[i]
        if b[0] in (M("15:14"), M("15:19")):
            avg = mean(x[2] - x[3] for x in bs[i - 5:i])
            if avg and b[2] - b[3] >= 2 * avg and b[4] != b[1]:
                side = "CE" if b[4] > b[1] else "PE"
                return [{"m": b[0], "side": side, "K": day.atm(b[0]), "min_px": 0.5}]  # expiry 15:15 ATM can be < 5
    return []


def s27b(day):
    bs = [b for b in resample(day.idx, 5) if b]
    vol = opt_vol5(day)
    hi = lo = None
    for i, b in enumerate(bs):
        if i >= 5 and b[0] >= M("13:49") and b[0] <= M("14:59"):
            vs = [vol.get(x[0]) for x in bs[i - 5:i]]
            v = vol.get(b[0])
            if v and all(vs) and v > 2 * mean(vs):
                if b[4] > hi:
                    return [{"m": b[0], "side": "CE", "K": day.atm(b[0])}]
                if b[4] < lo:
                    return [{"m": b[0], "side": "PE", "K": day.atm(b[0])}]
        hi = b[2] if hi is None else max(hi, b[2])
        lo = b[3] if lo is None else min(lo, b[3])
    return []


# ================================================================= registry
def specs():
    P = x_pct
    big = 10 ** 9
    return [
        Spec("S01 OCO own 15-min range (Quantsapp)", s01, x_levels(), ("09:30", "14:30"), 1, rnd_check=RND_LVL),
        Spec("S02 Rs-80 premium day-high + RSI>60 (Quantsapp)", s02, P(0.30, be_at=(0.30, 0.30)), ("09:30", "15:00"), 4),
        Spec("S03 marked line, first 1-min close (vigneshA46)", s03, x_line, ("09:16", "15:14"), 999,
             day_cap=(3250, big), indep_sides=True, rnd_check=RND_LVL),
        Spec("S04 option VWAP cross, 2-ITM (vigneshA46)", s04, x_below_vwap(), ("09:16", "15:14"), 999,
             day_cap=(3000, 3000), indep_sides=True, rnd_check=RND_LVL),
        Spec("S05 CE below VWAP -1% mean reversion (AlgoTest)", s05, x_above_vwap(1.01), ("09:30", "15:14"), 999, rnd_check=RND_LVL),
        Spec("S05p same, PE (reference)", lambda d: s05(d, "PE"), x_above_vwap(1.01), ("09:30", "15:14"), 999, rnd_check=RND_LVL),
        Spec("S06 same-strike CE/PE 5-min VWAP (Scribd)", s06, x_below_vwap(), ("09:20", "14:30"), 3, rnd_check=RND_LVL),
        Spec("S07 red-candle-high break >210 (vigneshA46)", s07, x_pts(20, 20), ("09:30", "14:30"), 2),
        Spec("S08 EMA9 retest <=90, Fib pivot target (vigneshA46)", s08, x_any(x_ema_stop, x_levels()),
             ("09:25", "14:30"), 3, day_cap=(2500, big), rnd_check=RND_LVL),
        Spec("S09 option EMA9/21 + RSI>50, buy-stop (vigneshA46)", s09, x_pts(20, 20), ("09:20", "14:30"), 2),
        Spec("S10 option 3-min RSI 30 recovery (vigneshA46)", s10, x_pts(10, 10), ("09:20", "15:00"), 999),
        Spec("S12 2nd premium new-high break (Options Vision)", s12, P(None), ("09:30", "14:30"), 2,
             indep_sides=True),
        Spec("S12g same + index vs average gate", lambda d: s12(d, True), P(None), ("09:30", "14:30"), 2,
             indep_sides=True),
        Spec("S13 +20% from 09:17, step trail (AlgoTest)", s13, P(0.20, step=10), ("09:18", "15:00"), 1,
             indep_sides=True),
        Spec("S14 index 5-min ORB, option-candle stop 1:2 (Groww)", s14, x_levels(), ("09:20", "14:30"), 1,
             rnd_check=RND_LVL),
        Spec("S14q index 5-min ORB, 30/60 index pts (Quantsapp)", lambda d: s14(d, True), x_index_levels(),
             ("09:20", "14:30"), 1, rnd_check=RND_LVL),
        Spec("S15 CE-PE premium cross ±25 (TradingView)", s15, None, ("09:20", "14:30"), 3,
             parts=[(0.5, x_any(P(0.25, 0.30), x_hold(120))), (0.5, x_any(P(0.25, 0.50), x_hold(120)))]),
        Spec("S16 straddle above VWAP + index range break (AlgoTest/Tradejini)", s16,
             x_any(P(0.25), x_straddle_below), ("09:45", "14:30"), 2, rnd_check=RND_LVL),
        Spec("S17 expiry straddle-chart breakout (TradingView)", s17, x_hold(60), ("10:00", "14:45"), 1,
             expiry_only=True, straddle=True),
        Spec("S18 Power of Stocks 5 EMA (15m CE / 5m PE)", s18, x_index_levels(), ("09:30", "14:45"), 3,
             rnd_check=RND_LVL),
        Spec("S19 index EMA9 x VWAP, 1-ITM, +8% (TradingView)", s19, x_any(P(None, 0.08), x_opp),
             ("09:20", "15:10"), 999, rnd_check=RND_LVL),
        Spec("S20 index VWAP + EMA5, >=250 premium (vigneshA46)", s20,
             x_any(x_pts(25), lambda st, m, ob, ib: (min(ob[1], st["peak"] - 25) if st["peak"] - st["buy"] >= 35
                                                     and ob[3] <= st["peak"] - 25 else None), x_s20),
             ("09:16", "15:14"), 999, day_cap=(5000, 2500), rnd_check=RND_LVL),
        Spec("S21 VWAP + RSI-50 + volume 2x, VIX 12-18 (Quantsapp)", s21, None, ("09:30", "14:45"), 4,
             parts=[(0.5, x_any(P(0.275, 0.35), x_hold(45))), (0.3, x_any(P(0.275, 0.70), x_hold(45))),
                    (0.2, x_any(P(0.275), x_hold(45)))]),
        Spec("S22 EMA9 + VWAP + RSI 55/45 in 2 windows (Quantsapp)", s22, None, ("09:20", "15:10"), 2,
             sq=M("15:10"), parts=[(0.5, x_s22(False)), (0.5, x_s22(True))], rnd_check=RND_LVL),
        Spec("S23 EMA9/20 + VWAP + BB squeeze release (Quantsapp)", s23, P(0.15, 0.30), ("09:30", "14:45"), 4,
             day_cap=(big, 3000)),
        Spec("S24 rising swing structure, CE only (Quantsapp)", s24, x_index_levels(), ("09:45", "14:30"), 1,
             rnd_check=RND_LVL),
        Spec("S26 expiry 14:30 fade of a >0.3% 15-min move (Quantsapp)", s26, P(0.40, 1.0), ("14:30", "14:30"), 1,
             expiry_only=True, sq=M("15:25")),
        Spec("S26b same at 0.15%", lambda d: s26(d, 0.0015), P(0.40, 1.0), ("14:30", "14:30"), 1,
             expiry_only=True, sq=M("15:25")),
        Spec("S27 expiry 15:10-15:20 gamma blast candle (TradingView)", s27, P(0.30), ("15:15", "15:20"), 1,
             expiry_only=True, sq=M("15:28")),
        Spec("S27b expiry after 13:45 breakout + volume (Enrich blog)", s27b, P(0.30), ("13:50", "15:00"), 1,
             expiry_only=True),
    ]


def main():
    days = build_days()
    build_global(days)
    import os
    if os.environ.get("SMOKE"):
        days = days[:: int(os.environ["SMOKE"])]
    print(f"{len(days)} days {days[0].d} .. {days[-1].d}; expiry days {sum(d.expiry for d in days)}\n")
    srs, res = [], []
    only = sys.argv[1:]
    for sp in specs():
        if only and not any(sp.name.startswith(o) for o in only):
            continue
        o = run(sp, days)
        print(line(sp.name, o), flush=True)
        dd = [v for _, v in o["daily"]]
        if len(dd) > 2 and pstdev(dd):
            srs.append(mean(dd) / pstdev(dd))
        res.append((sp.name, o))
    if len(srs) > 2:
        var = pstdev(srs) ** 2
        print("\nDeflated Sharpe on per-day totals (all periods), N = this sweep / ~ +500 earlier buying trials:")
        for name, o in res:
            dd = [v for _, v in o["daily"]]
            if len(dd) > 2:
                print(f"  {name[:60]:60s} days {len(dd):4d} t {tstat(dd):+4.1f} DSR "
                      f"{dsr(dd, len(srs), var):.2f} / {dsr(dd, 500, var):.2f}")


if __name__ == "__main__":
    main()
