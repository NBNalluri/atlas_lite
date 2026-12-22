#!/usr/bin/env python3
"""Published option-SELLING rules (22 Dec 2026 web sweep: AlgoTest, TradesViz, marketcalls, TradingQnA, Tradetron,
AlgoBulls, Samco, OpenAlgo, a Medium post, a Stackademic post, Cboe-style rules, an academic overnight test),
each run as stated on REAL 1-minute NIFTY option prices, Aug 2023 - Jul 2026 (buy_research_kit / sell_engine fills:
sell open - 0.5, buy close + 0.5, stops at level + 0.5 + 5% of the distance, broker charges, 1 lot of 65).
SEARCH Aug 2023 - Dec 2024 / TEST Jan 2025 - Jul 2026. Where a source is vague, every reading listed is run.

Not testable here (stated in the output): monthly / 30-60-day strangles, Cboe PUT / CNDR / BFLY (no intraday data
for non-nearest expiries; weekly positional selling was covered in selling-search.md families A-G), highest-OI strikes
(no OI after 2024), delta-triggered adjustments (no greeks per minute), the 'Survivor' ladder (rules incomplete).
"""
from __future__ import annotations

import sys
from statistics import mean

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
import adjusting_straddle as adj  # noqa: E402
from sell_engine import (HALF, HM, LOT, SEARCH, TEST, _last_close, kite_nfo_charges, load, max_dd, mins,  # noqa: E402
                         run_day, run_day_repeat, stats)

S = lambda side, pick, short=True: {"side": side, "pick": pick, "short": short}  # noqa: E731
STRAD = [S("CE", ("atm",)), S("PE", ("atm",))]
STRANG = lambda p: [S("CE", ("pts", p)), S("PE", ("pts", p))]  # noqa: E731
PREM = lambda r: [S("CE", ("prem", r)), S("PE", ("prem", r))]  # noqa: E731


# ---------------- signal entries on the rolling ATM combined-premium chart ----------------

def combined_series(day, step=1):
    """[(minute, K, combined close, volume)] for the strike ATM at each minute (rolling chart), 09:16-15:20."""
    out = []
    for m in range(mins("09:16"), mins("15:20") + 1):
        bar = day["idx"].get(HM[m])
        if not bar:
            continue
        K = round(bar[3] / 50) * 50
        c, p = day["opt"].get((K, "CE")), day["opt"].get((K, "PE"))
        if not c or not p:
            continue
        a, b = _last_close(c, m, 3), _last_close(p, m, 3)
        if a is None or b is None:
            continue
        v = (c.get(HM[m]) or (0, 0, 0, 0, 0))[4] + (p.get(HM[m]) or (0, 0, 0, 0, 0))[4]
        out.append((m, K, a + b, v))
    if step > 1:  # 5-minute closes; volume summed
        agg, cur = [], None
        for m, K, x, v in out:
            slot = (m - mins("09:15")) // step
            if cur and cur[0] == slot:
                cur = (slot, m, K, x, cur[4] + v, max(cur[5], x), min(cur[6], x))
            else:
                if cur:
                    agg.append(cur)
                cur = (slot, m, K, x, v, x, x)
            # (slot, last minute, K at the bar's close, close, volume, high, low)
        if cur:
            agg.append(cur)
        return [(a[1], a[2], a[3], a[4], a[5], a[6]) for a in agg]
    return [(m, K, x, v, x, x) for m, K, x, v in out]


def straddle_pnl(day, K, m_in, m_out):
    """Sell CE + PE at strike K at minute m_in's open (next print), buy back at m_out's close."""
    c, p = day["opt"].get((K, "CE")), day["opt"].get((K, "PE"))
    if not c or not p:
        return None
    oc = c.get(HM[m_in]) or None
    op = p.get(HM[m_in]) or None
    sc = (float(oc[0]) if oc else _last_close(c, m_in, 3))
    sp = (float(op[0]) if op else _last_close(p, m_in, 3))
    bc, bp = _last_close(c, m_out, 10), _last_close(p, m_out, 10)
    if None in (sc, sp, bc, bp):
        return None
    sc, sp, bc, bp = sc - HALF, sp - HALF, bc + HALF, bp + HALF
    ch = kite_nfo_charges([(sc, LOT, "sell"), (sp, LOT, "sell"), (bc, LOT, "buy"), (bp, LOT, "buy")])["total"]
    return (sc + sp - bc - bp) * LOT - ch


def vwap_straddle(day, step=1, last_signal="15:00"):
    ser = combined_series(day, step)
    if len(ser) < 5:
        return None
    pv = vv = 0.0
    vw = []
    for m, K, x, v, hi, lo in ser:
        pv += x * max(v, 1)
        vv += max(v, 1)
        vw.append(pv / vv)
    total, pos, n = 0.0, None, 0
    for i in range(1, len(ser)):
        m, K, x = ser[i][0], ser[i][1], ser[i][2]
        if pos is None:
            if m <= mins(last_signal) and ser[i - 1][2] > vw[i - 1] and x < vw[i]:
                pos = (K, m + 1)
        elif x > vw[i]:
            r = straddle_pnl(day, pos[0], pos[1], m)
            total, n, pos = total + (r or 0.0), n + 1, None
    if pos is not None:
        r = straddle_pnl(day, pos[0], pos[1], mins("15:15"))
        total, n = total + (r or 0.0), n + 1
    return total if n else 0.0


def supertrend_straddle(day, step=5, period=10, mult=3.0, last_signal="15:00"):
    ser = combined_series(day, step)
    if len(ser) < period + 2:
        return None
    trs, up, dn, trend, line = [], None, None, 1, []
    prev = ser[0][2]
    for i, (m, K, x, v, hi, lo) in enumerate(ser):
        tr = max(hi - lo, abs(hi - prev), abs(lo - prev))
        trs.append(tr)
        atr = mean(trs[-period:])
        mid = (hi + lo) / 2
        bu, bd = mid + mult * atr, mid - mult * atr
        up = bu if up is None or bu < up or prev > up else up
        dn = bd if dn is None or bd > dn or prev < dn else dn
        if trend == 1 and x < dn:
            trend = -1
        elif trend == -1 and x > up:
            trend = 1
        line.append(trend)
        prev = x
    total, pos, n = 0.0, None, 0
    for i in range(period, len(ser)):
        m, K = ser[i][0], ser[i][1]
        if pos is None and line[i] == -1 and line[i - 1] == 1 and m <= mins(last_signal):
            pos = (K, m + 1)
        elif pos is not None and line[i] == 1 and line[i - 1] == -1:
            r = straddle_pnl(day, pos[0], pos[1], m)
            total, n, pos = total + (r or 0.0), n + 1, None
    if pos is not None:
        r = straddle_pnl(day, pos[0], pos[1], mins("15:15"))
        total, n = total + (r or 0.0), n + 1
    return total if n else 0.0


def momentum_straddle(day, drop=("pct", 5), last_signal="14:00"):
    bar = day["idx"].get("09:19")
    if not bar:
        return None
    K = round(bar[3] / 50) * 50
    c, p = day["opt"].get((K, "CE")), day["opt"].get((K, "PE"))
    if not c or not p:
        return None
    a, b = _last_close(c, mins("09:20"), 3), _last_close(p, mins("09:20"), 3)
    if a is None or b is None:
        return None
    c0 = a + b
    lvl = c0 * (1 - drop[1] / 100) if drop[0] == "pct" else c0 - drop[1]
    for m in range(mins("09:21"), mins(last_signal) + 1):
        x, y = _last_close(c, m, 1), _last_close(p, m, 1)
        if x is not None and y is not None and x + y <= lvl:
            return straddle_pnl(day, K, m + 1, mins("15:15"))
    return 0.0


# ---------------- overnight (close -> next open), the academic test ----------------

def overnight(days, ds, i, offset=0, exit_hm="09:16", entry_hm="15:20"):
    d, d2 = ds[i], ds[i + 1] if i + 1 < len(ds) else None
    if d2 is None or days[d]["expiry_day"]:
        return None
    day, nxt = days[d], days[d2]
    bar = day["idx"].get(entry_hm) or day["idx"].get("15:14")
    if not bar:
        return None
    K = round(bar[3] / 50) * 50
    tot, fills = 0.0, []
    for side, k in (("CE", K + offset), ("PE", K - offset)):
        a, b = day["opt"].get((k, side)), nxt["opt"].get((k, side))
        if not a or not b:
            return None
        s = _last_close(a, mins(entry_hm), 10)
        bb = b.get(exit_hm)
        e = float(bb[0]) if bb and exit_hm == "09:16" else _last_close(b, mins(exit_hm), 10)
        if s is None or e is None:
            return None
        s, e = s - HALF, e + HALF
        tot += s - e
        fills += [(s, LOT, "sell"), (e, LOT, "buy")]
    return tot * LOT - kite_nfo_charges(fills)["total"]


# ---------------- the rules ----------------

def engine(st, rep=False):
    return lambda day: (run_day_repeat(day, st) if rep else run_day(day, st))


RULES = [
    # (id, source, description, day filter, fn)
    ("1", "AlgoTest 920", "09:20 ATM straddle, 25% leg SL, exit 15:10", "all", engine({"entry": "09:20", "exit": "15:10", "legs": STRAD, "leg_sl": 0.25})),
    ("1b", "AlgoTest 920 on SENSEX-style expiry use", "same, expiry days only", "E0", engine({"entry": "09:20", "exit": "15:10", "legs": STRAD, "leg_sl": 0.25})),
    ("2", "marketcalls", "09:20 straddle, 35% leg SL, exit 15:15", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRAD, "leg_sl": 0.35})),
    ("2b", "marketcalls", "10:30 straddle, 35% leg SL", "all", engine({"entry": "10:30", "exit": "15:15", "legs": STRAD, "leg_sl": 0.35})),
    ("3", "TradingQnA 5-yr", "09:20 straddle, 25% leg SL, to close", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRAD, "leg_sl": 0.25})),
    ("4", "TradingQnA Dec-24", "09:20 cheapest straddle, no stop, 15:15", "all", engine({"entry": "09:20", "exit": "15:15", "legs": [S("CE", ("cheapest",)), S("PE", ("cheapest",))]})),
    ("5", "TradesViz", "09:20 straddle, no stop, 15:15", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRAD})),
    ("6a", "TradesViz", "09:20 straddle, 50% stop read as per leg", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRAD, "leg_sl": 0.5})),
    ("6b", "TradesViz", "09:20 straddle, 50% stop read as combined", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRAD, "comb_sl": 0.5})),
    ("7", "TradesViz", "09:20 straddle, Rs 3,000 MTM stop", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRAD, "mtm_sl": 3000})),
    ("8a", "TradesViz", "09:20 strangle +-100, no stop", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRANG(100)})),
    ("8b", "TradesViz", "09:20 strangle +-200, no stop", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRANG(200)})),
    ("9a", "TradesViz", "09:20 iron condor +-100 / wings +-300", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRANG(100) + [S("CE", ("pts", 300), False), S("PE", ("pts", 300), False)]})),
    ("9b", "TradesViz", "09:20 iron condor +-200 / wings +-400", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRANG(200) + [S("CE", ("pts", 400), False), S("PE", ("pts", 400), False)]})),
    ("11a", "Medium 'optimized 920'", "09:30 straddle, 15% leg SL", "all", engine({"entry": "09:30", "exit": "15:15", "legs": STRAD, "leg_sl": 0.15})),
    ("11b", "Medium 'optimized 920'", "09:18 straddle, 70% leg SL", "all", engine({"entry": "09:18", "exit": "15:15", "legs": STRAD, "leg_sl": 0.7})),
    ("12", "multibagg", "09:16 straddle, 25% leg SL", "all", engine({"entry": "09:16", "exit": "15:15", "legs": STRAD, "leg_sl": 0.25})),
    ("13", "TradingQnA", "13:00 straddle, 25% leg SL, exit 15:00", "all", engine({"entry": "13:00", "exit": "15:00", "legs": STRAD, "leg_sl": 0.25})),
]
for off in (50, 100, 150):
    for cap in (1000, 3000, 5000):
        RULES.append((f"14-{off}-{cap}", "Stackademic 9:30 strangle", f"09:30 strangle +-{off}, MTM stop Rs {cap}", "all",
                      engine({"entry": "09:30", "exit": "15:15", "legs": STRANG(off), "mtm_sl": cap})))
RULES += [
    ("15", "AlgoTest trail", "09:20 straddle, 25% leg SL, trail other leg to cost", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRAD, "leg_sl": 0.25, "trail_cost": True})),
    ("16", "AlgoTest re-entry", "09:20 straddle, 25% leg SL, re-enter at cost x3", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRAD, "leg_sl": 0.25, "reentry": 3})),
    ("17", "Tradetron Rs150", "09:45 Rs150 strangle, leg SL 50 pts, leg target 50 pts, re-entry at cost", "all", engine({"entry": "09:45", "exit": "15:15", "legs": PREM(150), "leg_sl_pts": 50, "leg_tg_pts": 50, "reentry": 3})),
    ("18", "webinar", "09:20 straddle, each leg's SL = combined credit", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRAD, "leg_sl_comb": True})),
    ("19", "Samco", "09:20 straddle, 50% leg SL (1.5x)", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRAD, "leg_sl": 0.5})),
    ("20a", "AlgoBulls", "09:20 straddle, combined SL 1.5x, target -20%, re-enter after every exit", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRAD, "comb_sl": 0.5, "tgt": 0.2}, rep=True)),
    ("20b", "AlgoBulls aggressive", "same, target -35%", "all", engine({"entry": "09:20", "exit": "15:15", "legs": STRAD, "comb_sl": 0.5, "tgt": 0.35}, rep=True)),
    ("21", "Tradetron caps", "09:17 straddle, MTM target Rs 5,100 / stop Rs 2,800 (VWAP exit not public)", "all", engine({"entry": "09:17", "exit": "15:15", "legs": STRAD, "mtm_sl": 2800, "mtm_tg": 5100})),
    ("22a", "AlgoTest VWAP straddle", "1-min combined chart, sell under VWAP, out above", "E0", lambda d: vwap_straddle(d, 1)),
    ("22b", "AlgoTest VWAP straddle", "5-min combined chart", "E0", lambda d: vwap_straddle(d, 5)),
    ("22c", "AlgoTest VWAP straddle", "5-min, all days", "all", lambda d: vwap_straddle(d, 5)),
    ("24a", "AlgoTest SuperTrend straddle", "SuperTrend(10,3) on 5-min combined chart", "E0", lambda d: supertrend_straddle(d, 5)),
    ("24b", "AlgoTest SuperTrend straddle", "SuperTrend(10,3) on 1-min combined chart", "E0", lambda d: supertrend_straddle(d, 1)),
    ("25a", "AlgoTest momentum straddle", "sell when combined falls 5% below its 09:20 level", "E0", lambda d: momentum_straddle(d, ("pct", 5))),
    ("25b", "AlgoTest momentum straddle", "same, 5 points", "E0", lambda d: momentum_straddle(d, ("pts", 5))),
    ("25c", "AlgoTest momentum straddle", "5%, all days", "all", lambda d: momentum_straddle(d, ("pct", 5))),
    ("26", "OpenAlgo rolling", "10:00 straddle, roll on a 0.4% move, max 3 straddles", "all",
     lambda d: (adj.run_day(d, entry="10:00", trig=("pct", 0.4), max_adj=2) or (None,))[0]),
    ("27a", "BankNifty adjustment guide (NIFTY scale)", "09:20 straddle, shift after 100 pts, max 2 shifts", "all",
     lambda d: (adj.run_day(d, entry="09:20", trig=("pts", 100), max_adj=2) or (None,))[0]),
    ("27b", "BankNifty adjustment guide", "09:20 straddle, shift after 200 pts, max 2 shifts", "all",
     lambda d: (adj.run_day(d, entry="09:20", trig=("pts", 200), max_adj=2) or (None,))[0]),
    ("37", "Kotak expiry strangle", "expiry day 09:20 strangle +-200, combined SL 1.9x, hold", "E0", engine({"entry": "09:20", "exit": "15:15", "legs": STRANG(200), "comb_sl": 0.9})),
]


def report_row(rid, src, desc, rows):
    out = []
    for name, (a, b) in (("SEARCH", SEARCH), ("TEST", TEST)):
        xs = [rows[d] for d in sorted(rows) if a <= d <= b]
        s = stats(xs)
        out.append((len(xs), s[0], s[1], s[2], s[4], max_dd(xs)))
    both = out[0][1] > 0 and out[1][1] > 0
    print(f"{rid:<12} {src[:30]:<30} {desc[:62]:<62} "
          + " | ".join(f"n {o[0]:3d} ₹{o[1]:+6,.0f} t {o[2]:+4.1f} won {o[3]:3.0%} worst ₹{o[4]:+7,.0f} dd ₹{o[5]:+9,.0f}" for o in out)
          + ("  <- positive in both" if both else ""), flush=True)
    return out


def main():
    days = load()
    ds = sorted(days)
    print("rule         source                         rule as tested                                                 "
          "SEARCH Aug23-Dec24 (per day) | TEST Jan25-Jul26\n")
    res = {}
    for rid, src, desc, filt, fn in RULES:
        rows = {}
        for d in ds:
            if filt == "E0" and not days[d]["expiry_day"]:
                continue
            if filt == "nonE0" and days[d]["expiry_day"]:
                continue
            r = fn(days[d])
            if r is not None:
                rows[d] = r
        res[rid] = report_row(rid, src, desc + (" [expiry days]" if filt == "E0" else ""), rows)
    print("\nOvernight (academic: Bhat, Pandey & Rao 2024; AlgoTest BTST): sell at 15:20, buy back next day")
    for off, ex, lab in ((0, "09:16", "ATM straddle, out 09:16 open"), (200, "09:16", "strangle +-200, out 09:16 open"),
                         (0, "09:30", "ATM straddle, out 09:30"), (0, "15:14", "ATM straddle, held to next day 15:14")):
        rows = {}
        for i, d in enumerate(ds):
            r = overnight(days, ds, i, off, ex)
            if r is not None:
                rows[d] = r
        res[f"ON {lab}"] = report_row("ON", "overnight", lab, rows)
    n_both = sum(1 for v in res.values() if v[0][1] > 0 and v[1][1] > 0)
    n_tpass = sum(1 for v in res.values() if v[0][2] >= 3 and v[1][2] >= 3)
    print(f"\n{len(res)} rules: {n_both} positive in both periods, {n_tpass} with t >= 3 in both.")
    print("Not testable on this data: monthly / 30-60-day strangles (PhonePe, 1-SD, tastytrade 45-day 16-delta), Cboe PUT /"
          " CNDR / BFLY, highest-OI strikes (no OI after 2024), delta-triggered adjustments, the 'Survivor' ladder.")


if __name__ == "__main__":
    main()
