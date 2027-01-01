#!/usr/bin/env python3
"""Vol-buy book replayed on fresh data (operator 1 Jan 2027: "can you try this"): the live book's own code path
(atlas_lite/paper_vol_buy.py: TreeModel, build_inputs, the 2023-24 R cut, trading_days_after) on 19 Aug - 22 Dec 2026,
data the model never saw (trained 2019-22, cut set on 2023-24, research tested to Jul 2026).

Inputs: NIFTY and VIX 1-min candles from the broker (data/kite_history/*_1m_recent.json); option prices from the second
broker's 1-min BEST BID / ASK (data/nubra/parquet/1m/nifty_opt, nearest expiry). As the book: slots 09:30 / 10:00 /
11:00 / 12:00 / 13:00 / 14:00 on non-expiry days, R = forecast / implied (straddle mid x sqrt(min to 15:10 / min to
expiry)), R >= cut -> buy ATM CE + PE at the asks, one trade a day; exit when the straddle at the bids is worth +50% /
-25% of cost, else 15:10 at the bids. 1 lot 65, broker charges. Also reports every slot's R, to compare with the live
ledger on the overlapping days.
Usage (from atlas_lite/): data/nubra/venv/bin/python research/scripts/vol_buy_replay.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from statistics import mean, pstdev

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402
from atlas_lite.paper_vol_buy import (EXIT_AT, SLOTS, STOP, TAKE_PROFIT, TreeModel, _hm, _mins,  # noqa: E402
                                      build_inputs, trading_days_after)

LOT = 65


def minutes(name):
    days = defaultdict(list)
    for b in json.loads((ROOT / "data/kite_history" / name).read_text())["bars"]:
        d, t = b["t"][:10], b["t"][11:16]
        if "09:15" <= t <= "15:29":
            days[d].append({"t": b["t"], "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"]})
    return days


def main():
    model = TreeModel()
    nifty, vix = minutes("nifty_1m_recent.json"), minutes("vix_1m_recent.json")
    sess = sorted(d for d in nifty if len(nifty[d]) > 300 and d in vix)
    daily = {d: {"o": nifty[d][0]["o"], "h": max(b["h"] for b in nifty[d]), "l": min(b["l"] for b in nifty[d]),
                 "c": nifty[d][-1]["c"], "vix_close": vix[d][-1]["c"]} for d in sess}
    files = sorted((ROOT / "data/nubra/parquet/1m/nifty_opt").glob("*.parquet"))
    trades, slots_seen = [], 0
    for f in files:
        d = f.stem
        if d not in nifty or d not in vix or sess.index(d) < 5:
            continue
        o = pd.read_parquet(f, columns=["ts", "kind", "expiry", "strike", "bid", "ask"])
        o = o[o["kind"].isin(["CE", "PE"])]
        exp = o["expiry"].dropna().min()
        if pd.isna(exp):
            continue
        exp = exp.date().isoformat() if hasattr(exp, "date") else str(exp)[:10]
        if exp == d:
            continue  # expiry day: the book does not trade
        o = o[o["expiry"].astype(str).str[:10] == exp]
        o["hm"] = o["ts"].dt.strftime("%H:%M")
        q = {(r.strike, r.kind, r.hm): (r.bid, r.ask) for r in o.itertuples()}
        prev = [daily[x] for x in sess[sess.index(d) - 5:sess.index(d)]]
        vmin = {b["t"][11:16]: b["c"] for b in vix[d]}
        v_open = vix[d][0]["o"]
        for hm in SLOTS:
            tm = _mins(hm)
            bars = [b for b in nifty[d] if b["t"][11:16] < hm]
            vk = [k for k in vmin if k < hm]
            if len(bars) < 10 or not vk:
                continue
            v = vmin[max(vk)]
            v15k = [k for k in vmin if k < _hm(tm - 15)]
            v15 = vmin[max(v15k)] if v15k else v_open
            x = build_inputs(bars, prev, float(v), float(v - v_open), float(v15), bars[-1]["t"][11:16],
                             date.fromisoformat(d).weekday(), tm)
            if x is None:
                continue
            spot = bars[-1]["c"]
            K = int(round(spot / 50) * 50)
            ce, pe = q.get((float(K), "CE", hm)), q.get((float(K), "PE", hm))
            if not ce or not pe or not all(y and y > 0 for y in (*ce, *pe)):
                continue
            slots_seen += 1
            mid = (ce[0] + ce[1]) / 2 + (pe[0] + pe[1]) / 2
            left = (_mins("15:30") - tm) + 375 * trading_days_after(date.fromisoformat(d), date.fromisoformat(exp))
            implied = mid * math.sqrt((_mins(EXIT_AT) - tm) / left)
            fc = model.predict(x)
            R = fc / implied if implied > 0 else 0.0
            if R < model.r_cut:
                continue
            cost = ce[1] + pe[1]
            out, why = None, "exit_1510"
            for m in range(tm + 1, _mins(EXIT_AT) + 1):
                a, b = q.get((float(K), "CE", _hm(m))), q.get((float(K), "PE", _hm(m)))
                if not a or not b or not (a[0] and b[0]) or a[0] <= 0 or b[0] <= 0:
                    continue
                val = a[0] + b[0]
                if val >= cost * (1 + TAKE_PROFIT):
                    out, why = (a[0], b[0]), "take_profit"
                    break
                if val <= cost * (1 - STOP):
                    out, why = (a[0], b[0]), "stop"
                    break
                out = (a[0], b[0])
            if out is None:
                continue
            fills = [(ce[1], LOT, "buy"), (pe[1], LOT, "buy"), (out[0], LOT, "sell"), (out[1], LOT, "sell")]
            pnl = (sum(out) - cost) * LOT - kite_nfo_charges(fills)["total"]
            trades.append({"d": d, "hm": hm, "K": K, "R": round(R, 3), "fc": round(fc, 1), "imp": round(implied, 1),
                           "cost": round(cost, 2), "exit": round(sum(out), 2), "why": why, "pnl": round(pnl)})
            break
    print(f"slots with a quote: {slots_seen}; trades: {len(trades)} (R cut {model.r_cut:.3f})")
    for t in trades:
        print(f"  {t['d']} {t['hm']} K {t['K']} R {t['R']:.2f} ({t['fc']:.0f} vs {t['imp']:.0f} pts) cost {t['cost']:.1f} "
              f"-> {t['exit']:.1f} {t['why']:11} ₹{t['pnl']:+,}")
    p = [t["pnl"] for t in trades]
    if len(p) > 1:
        print(f"total ₹{sum(p):+,} avg ₹{mean(p):+,.0f} t {mean(p) / (pstdev(p) / math.sqrt(len(p))):+.2f} "
              f"won {sum(x > 0 for x in p)}/{len(p)}")
    json.dump(trades, open(Path(__file__).with_name("vol_buy_replay_trades.json"), "w"))


if __name__ == "__main__":
    main()
