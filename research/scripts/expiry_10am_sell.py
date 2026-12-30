#!/usr/bin/env python3
"""Expiry-day option selling, operator's rule (23 Dec 2026): sell at 10:00 on the expiry day (NIFTY: Tuesday,
SENSEX: Thursday, as they are now), no stop, leave it to the broker's intraday square-off (~15:25). Also the buyer's
side of the same trade, and a 15:15 exit as a check.

Part A, real 1-minute last-trade prices (data/hf_options, Aug 2023 - Jul 2026, nearest weekly expiry): every NIFTY and
SENSEX expiry day whatever its weekday, split into periods; the current weekdays start Sep 2025. Fills as the other
selling studies: sell at the 10:00 minute's open - 0.5, buy back at the exit minute's close + 0.5 (buyer: buy open
+ 0.5, sell close - 0.5). Part B (expiry_10am_sell_bidask.py) repeats it on 1-minute bid / ask, Aug - Dec 2026.

Structures: ATM straddle, strangles 0.5% and 1% out of the money (strike nearest to spot +- that %). 1 lot at today's
size (NIFTY 65, SENSEX 20), Kite charges (NSE rates for both; BSE's are a little lower).
Usage: .venv-style python with no extra packages:  python3 research/scripts/expiry_10am_sell.py
"""
from __future__ import annotations

import glob
import pickle
import sys
from datetime import date
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

H = ROOT / "data/hf_options"
HALF = 0.5
IDX = {"NIFTY": {"step": 50, "lot": 65, "now_from": "2025-09-01"},
       "SENSEX": {"step": 100, "lot": 20, "now_from": "2025-09-01"}}
STRUCTS = {"ATM straddle": 0.0, "0.5% strangle": 0.5, "1% strangle": 1.0}
PERIODS = [("Aug 2023 - Dec 2024", "2023-08-01", "2024-12-31"), ("Jan - Aug 2025", "2025-01-01", "2025-08-31"),
           ("Sep 2025 - Jul 2026 (Tue / Thu)", "2025-09-01", "2026-12-31")]


def hm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


def px(leg, t, field, back=0):
    m = int(t[:2]) * 60 + int(t[3:])
    for k in range(back + 1):
        x = leg.get(hm(m - k))
        if x:
            return float(x[field])
    return None


def load(name):
    days = pickle.loads((H / f"_{name.lower()}_days_full.pkl").read_bytes())
    exps = {Path(f).name.rsplit("_", 1)[1][:10] for f in glob.glob(str(H / f"options_{name}_*.parquet"))}
    ohlc = pickle.loads((H / "_nifty_index_ohlc.pkl").read_bytes()) if name == "NIFTY" else None
    out = {}
    for d in sorted(days):
        if d not in exps:
            continue
        if name == "NIFTY":
            bars = {b[0]: b for b in ohlc.get(d) or []}
            s = bars.get("09:59")
            spot = s[4] if s else None
        else:
            s = days[d]["spot"].get("09:59")
            spot = s[2] if s else None
        if spot:
            out[d] = (spot, days[d]["opt"])
    return out


def trade(opt, spot, step, lot, pct, exit_t, short=True):
    atm = round(spot / step) * step
    off = round(spot * pct / 100 / step) * step
    legs = [(atm + off, "CE"), (atm - off, "PE")]
    pnl, fills = 0.0, []
    for k, side in legs:
        leg = opt.get((k, side))
        if not leg:
            return None
        o = px(leg, "10:00", 0)
        if o is None:
            o = px(leg, "10:00", 3, back=2)
        c = px(leg, exit_t, 3, back=10)
        if o is None or c is None:
            return None
        if short:
            sell, buy = o - HALF, c + HALF
        else:
            buy, sell = o + HALF, max(0.05, c - HALF)
        pnl += (sell - buy) * lot
        fills += [(sell, lot, "sell"), (buy, lot, "buy")]
    return pnl - kite_nfo_charges(fills)["total"]


def summary(xs):
    if not xs:
        return "no days"
    n, m = len(xs), mean(xs)
    t = m / (pstdev(xs) / n ** 0.5) if n > 1 and pstdev(xs) > 0 else 0.0
    eq = dd = peak = 0.0
    for x in xs:
        eq += x
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    return (f"{n:3d} days  avg {m:+8,.0f}  t {t:+5.1f}  won {sum(x > 0 for x in xs) / n:4.0%}  "
            f"total {sum(xs):+10,.0f}  best {max(xs):+8,.0f}  worst {min(xs):+9,.0f}  maxDD {dd:+9,.0f}")


def main():
    for name, cfg in IDX.items():
        days = load(name)
        print(f"\n===== {name} expiry days in the data: {len(days)} ({min(days)} .. {max(days)}), lot {cfg['lot']}")
        for sname, pct in STRUCTS.items():
            for side, short in (("SELL", True), ("BUY", False)):
                for exit_t in ("15:25", "15:15"):
                    if not short and exit_t != "15:25":
                        continue
                    res = {d: trade(opt, spot, cfg["step"], cfg["lot"], pct, exit_t, short) for d, (spot, opt) in days.items()}
                    miss = [d for d, v in res.items() if v is None]
                    print(f"--- {side} {sname}, 10:00 -> {exit_t}" + (f"  (skipped {len(miss)}: strike not traded)" if miss else ""))
                    for lab, a, b in PERIODS + [("ALL", "0000", "9999")]:
                        xs = [v for d, v in res.items() if v is not None and a <= d <= b]
                        print(f"    {lab:32s} {summary(xs)}")
                    if short and exit_t == "15:25":
                        yrs = {}
                        for d, v in res.items():
                            if v is not None:
                                yrs.setdefault(d[:4], []).append(v)
                        print("    by year: " + ", ".join(f"{y} {sum(v):+,.0f} ({len(v)})" for y, v in sorted(yrs.items())))
                        wd = {}
                        for d, v in res.items():
                            if v is not None and d >= cfg["now_from"]:
                                wd.setdefault(date.fromisoformat(d).strftime("%a"), []).append(v)
                        print("    current period by weekday: " + ", ".join(f"{k} {len(v)} days avg {mean(v):+,.0f}" for k, v in wd.items()))


if __name__ == "__main__":
    main()
