#!/usr/bin/env python3
"""Monte Carlo fair value vs the market price: an edge for option BUYERS? (operator 1 Jan 2027, after a Monte Carlo
explainer: "Can you see if this can find an edge on options buying?")

Rule, fixed before running. Buy a NIFTY weekly option k = 0-3 sessions before its expiry at 09:30 or 13:00 and hold
it to expiry, so the payoff is the intrinsic value at the expiry close and needs no model. Its Monte Carlo value is the
average payoff over simulated NIFTY paths: the same window (entry time -> close k sessions later) taken from the last
500 completed windows, each log-return scaled by VIX now / VIX then ('vol-scaled historical simulation'; a second
model leaves the returns unscaled). Causal: only windows that ended before the entry day. Buy when MC value >= 1.2 x
the ask; also shown at 1.0 and 1.5 and by bins. Strikes: ATM, 0.5%, 1%, 2% out of the money, calls and puts.

Prices: HF 1-min last trades (Aug 2023 - Jul 2026; data/hf_options, all strikes), ask = last + max(0.5, 1%); index and
VIX from the 7.5-year 1-min files. 1 lot = 65, buy charges plus STT 0.125% on an in-the-money expiry.
Usage (from atlas_lite/): data/nubra/venv/bin/python research/scripts/mc_buy_test.py
"""
from __future__ import annotations

import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

LOT, LOOKBACK, TIMES, KS = 65, 500, ("09:30", "13:00"), (0, 1, 2, 3)
OTM = (0.0, 0.005, 0.01, 0.02)
PERIODS = (("2023-24", "2023-01-01", "2024-12-31"), ("2025-26", "2025-01-01", "2026-12-31"))


def minutes(name):
    days = defaultdict(dict)
    for b in json.loads((ROOT / "data/kite_history" / name).read_text())["bars"]:
        d, t = b["t"][:10], b["t"][11:16]
        if "09:15" <= t <= "15:29":
            days[d][t] = b["c"]
    return days


def at(day, t):
    """Last close at or before t (within 10 minutes)."""
    h, m = int(t[:2]), int(t[3:])
    for back in range(11):
        mm = h * 60 + m - back
        k = f"{mm // 60:02d}:{mm % 60:02d}"
        if k in day:
            return day[k]
    return None


def close(day):
    return day[max(day)]


def main():
    nifty, vix = minutes("nifty_1m_long.json"), minutes("vix_1m_long.json")
    sess = sorted(d for d in nifty if len(nifty[d]) > 300 and d in vix)
    pos = {d: i for i, d in enumerate(sess)}
    # historical windows: (entry date, end date, log return, vix at entry) per (time, k)
    win = {}
    for t in TIMES:
        for k in KS:
            rows = []
            for i in range(len(sess) - k):
                s0, v0 = at(nifty[sess[i]], t), at(vix[sess[i]], t)
                if s0 and v0:
                    rows.append((sess[i], sess[i + k], math.log(close(nifty[sess[i + k]]) / s0), v0))
            win[(t, k)] = rows
    trades = []
    for f in sorted(glob.glob(str(ROOT / "data/hf_options/options_NIFTY_*.parquet"))):
        e = f.rsplit("_", 1)[1][:10]
        if e not in pos:
            continue
        o = pd.read_parquet(f, columns=["timestamp", "close", "trading_day", "strike", "option_type"])
        o["mi"] = o["timestamp"].dt.hour * 60 + o["timestamp"].dt.minute
        S_e = close(nifty[e])
        for k in KS:
            i = pos[e] - k
            if i < 0:
                continue
            d = sess[i]
            od = o[o["trading_day"] == d]
            if od.empty:
                continue
            for t in TIMES:
                S, v = at(nifty[d], t), at(vix[d], t)
                if not S or not v:
                    continue
                hist = [(r, vv) for (d0, d1, r, vv) in win[(t, k)] if d1 < d][-LOOKBACK:]
                if len(hist) < 250:
                    continue
                R = np.array([r for r, _ in hist])
                Rs = R * v / np.array([vv for _, vv in hist])
                tm = int(t[:2]) * 60 + int(t[3:])
                before = od[(od["mi"] <= tm) & (od["mi"] >= tm - 10)]
                if before.empty:
                    continue
                g = before.sort_values("timestamp").groupby(["strike", "option_type"])
                last, last_mi = g["close"].last(), g["mi"].last()
                for typ in ("CE", "PE"):
                    ks = sorted(k_ for (k_, ty) in last.index if ty == typ)
                    if not ks:
                        continue
                    for m in OTM:
                        target = S * (1 + m) if typ == "CE" else S * (1 - m)
                        K = min(ks, key=lambda x: abs(x - target))
                        if abs(K - target) > 60:
                            continue
                        p = float(last[(K, typ)])
                        if p <= 0.5:
                            continue
                        ask = p + max(0.5, 0.01 * p)
                        pay = (lambda x: np.maximum(x - K, 0)) if typ == "CE" else (lambda x: np.maximum(K - x, 0))
                        mc_s, mc_u = float(pay(S * np.exp(Rs)).mean()), float(pay(S * np.exp(R)).mean())
                        mc_d = float(pay(S * np.exp(Rs - Rs.mean())).mean())  # same, drift removed
                        payoff = float(pay(np.array([S_e]))[0])
                        ch = kite_nfo_charges([(ask, LOT, "buy")])["total"] + 0.00125 * payoff * LOT
                        trades.append({"d": d, "k": k, "t": t, "typ": typ, "m": m, "ask": ask, "mc": mc_s, "mcu": mc_u, "mcd": mc_d, "age": int(tm - last_mi[(K, typ)]), "e": e,
                                       "payoff": payoff, "pnl": (payoff - ask) * LOT - ch})
    print(f"buys evaluated: {len(trades)} ({min(x['d'] for x in trades)} .. {max(x['d'] for x in trades)})")

    def line(lab, xs):
        if len(xs) < 5:
            print(f"    {lab:34} n {len(xs)}")
            return
        p = [x["pnl"] for x in xs]
        t = mean(p) / (pstdev(p) / math.sqrt(len(p))) if pstdev(p) else 0
        p5 = sorted(p)[max(0, int(len(p) * 0.05) - 1)]
        print(f"    {lab:34} n {len(p):5d} avg ₹{mean(p):+7,.0f} t {t:+5.1f} won {sum(v > 0 for v in p) / len(p):4.0%} "
              f"payoff/ask {mean(x['payoff'] for x in xs) / mean(x['ask'] for x in xs):5.2f} worst-5% ₹{p5:+8,.0f}")

    for name, a, b in PERIODS:
        P = [x for x in trades if a <= x["d"] <= b]
        print(f"\n{name}")
        line("every buy (no filter)", P)
        print("  MC value / ask bins (vol-scaled model): is the MC value informative?")
        for lo, hi in ((0, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.2), (1.2, 1.5), (1.5, 99)):
            line(f"  {lo:.1f} - {hi:.1f}", [x for x in P if lo <= x["mc"] / x["ask"] < hi])
        for key, lab in (("mc", "vol-scaled"), ("mcu", "unscaled")):
            for cut in (1.0, 1.2, 1.5):
                line(f"  RULE {lab} MC >= {cut:.1f} x ask", [x for x in P if x[key] >= cut * x["ask"]])
        print("  RULE vol-scaled >= 1.2, by piece")
        for typ in ("CE", "PE"):
            line(f"    {typ}", [x for x in P if x["typ"] == typ and x["mc"] >= 1.2 * x["ask"]])
        for m in OTM:
            line(f"    {m:.1%} OTM", [x for x in P if x["m"] == m and x["mc"] >= 1.2 * x["ask"]])
        for k in KS:
            line(f"    k {k} sessions to expiry", [x for x in P if x["k"] == k and x["mc"] >= 1.2 * x["ask"]])
    json.dump(trades, open(HERE / "mc_buy_test_trades.json", "w"))


if __name__ == "__main__":
    main()
