#!/usr/bin/env python3
"""Operator's overnight straddle (27 Dec 2026): ATM straddle at 15:00, close at 09:30 the next session; long and
short. NIFTY and SENSEX, the nearest weekly expiry that is still alive the next morning (on an expiry day: next week's).
ATM = strike nearest to the index at 14:59. 1 lot (NIFTY 65, SENSEX 20), Kite charges (NSE rates for both).

A: real 1-min last trades (data/hf_options raw per-expiry files, Aug 2023 - Jul 2026). Fills: at the 15:00 and 09:30
minutes' open, +- 0.5 pt against us (long: buy +0.5 / sell -0.5; short: sell -0.5 / buy +0.5).
B: 1-min bid / ask (second broker, Aug - Dec 2026): long buys the ask and sells the bid, short the reverse.
Splits: periods, entry day type (expiry day / expiry eve / other), weekend or holiday gap.
Usage: data/nubra/venv/bin/python research/scripts/overnight_straddle.py
"""
from __future__ import annotations

import glob
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expiry_10am_sell import ROOT, kite_nfo_charges, summary  # noqa: E402

H = ROOT / "data/hf_options"
PQ = ROOT / "data/nubra/parquet/1m"
CFG = {"NIFTY": (50, 65), "SENSEX": (100, 20)}
T_IN, T_OUT = "15:00", "09:30"
PERIODS = [("Aug 2023 - Dec 2024", "2023-08-01", "2024-12-31"), ("2025", "2025-01-01", "2025-12-31"),
           ("2026", "2026-01-01", "2026-12-31")]


def pnl(cin, pin, cout, pout, lot, long, half):
    if long:
        buy, sell = (cin + half, pin + half), (max(0.05, cout - half), max(0.05, pout - half))
    else:
        sell, buy = (cin - half, pin - half), (cout + half, pout + half)
    fills = [(buy[0], lot, "buy"), (buy[1], lot, "buy"), (sell[0], lot, "sell"), (sell[1], lot, "sell")]
    return (sum(sell) - sum(buy)) * lot - kite_nfo_charges(fills)["total"]


def report(title, res, exps, periods=True):
    print(f"\n===== {title}")
    for side in ("LONG", "SHORT"):
        v = res[side]
        print(f"--- {side} ATM straddle {T_IN} -> next session {T_OUT}")
        rows = [("ALL", lambda d, g: True)]
        if periods:
            rows += [(lab, (lambda a, b: lambda d, g: a <= d <= b)(a, b)) for lab, a, b in PERIODS]
        rows += [("entry on an expiry day", lambda d, g: d in exps),
                 ("entry on an expiry eve", lambda d, g: d not in exps and g[1] in exps),
                 ("other days", lambda d, g: d not in exps and g[1] not in exps),
                 ("held over a weekend / holiday", lambda d, g: g[2] > 1)]
        for lab, f in rows:
            print(f"    {lab:30s} {summary([x for d, (x, g) in v.items() if f(d, g)])}")


def part_a(name):
    step, lot = CFG[name]
    idx = pd.read_parquet(H / f"index_{name}.parquet")
    idx["day"], idx["hm"] = idx["trading_day"].astype(str).str[:10], idx["timestamp"].dt.strftime("%H:%M")
    spot = {d: g.set_index("hm")["close"] for d, g in idx.groupby("day")}
    exps = sorted(Path(f).name.rsplit("_", 1)[1][:10] for f in glob.glob(str(H / f"options_{name}_*.parquet")))
    sess = sorted(d for d in spot if exps[0] <= d <= exps[-1])
    res = {"LONG": {}, "SHORT": {}}
    for e_prev, e in zip([None] + exps[:-1], exps):
        raw = pd.read_parquet(H / f"options_{name}_{e}.parquet", columns=["timestamp", "open", "close", "strike", "option_type", "trading_day"])
        raw["day"], raw["hm"] = raw["trading_day"].astype(str).str[:10], raw["timestamp"].dt.strftime("%H:%M")
        # entry days that use this contract: after the previous expiry's morning ... the day before this expiry,
        # plus the previous expiry day itself (its own contract dies that day)
        for d in [s for s in sess if (e_prev is None or s >= e_prev) and s < e]:
            i = sess.index(d)
            if i + 1 >= len(sess) or "14:59" not in spot[d].index:
                continue
            d2 = sess[i + 1]
            atm = int(round(spot[d]["14:59"] / step) * step)
            sub = raw[(raw["strike"] == atm) & raw["day"].isin([d, d2])]
            q = {(r.day, r.option_type, r.hm): (r.open, r.close) for r in sub.itertuples()}

            def at(day, typ, t):
                if (day, typ, t) in q:
                    return q[(day, typ, t)][0]
                h, m = int(t[:2]), int(t[3:])
                for k in range(1, 4):  # last close up to 3 minutes before
                    mm = h * 60 + m - k
                    x = q.get((day, typ, f"{mm // 60:02d}:{mm % 60:02d}"))
                    if x:
                        return x[1]
                return None

            px = [at(d, "CE", T_IN), at(d, "PE", T_IN), at(d2, "CE", T_OUT), at(d2, "PE", T_OUT)]
            if any(p is None or p <= 0 for p in px):
                continue
            gap = (date.fromisoformat(d2) - date.fromisoformat(d)).days
            for side in ("LONG", "SHORT"):
                res[side][d] = (pnl(*px, lot, side == "LONG", 0.5), (d, d2, gap))
    report(f"A {name}: real 1-min last trades, {len(res['LONG'])} nights ({min(res['LONG'])} .. {max(res['LONG'])}), lot {lot}", res, set(exps))


def part_b(name):
    step, lot = CFG[name]
    g = name.lower()
    days = sorted(p.stem for p in (PQ / f"{g}_idx").glob("*.parquet"))
    tz = "Asia/Kolkata"

    def quotes(d):
        fr = [pd.read_parquet(p) for p in (PQ / f"{g}_opt" / f"{d}.parquet", PQ / f"{g}_opt2" / f"{d}.parquet") if p.exists()]
        return pd.concat(fr) if fr else None

    def last_at(df, t):
        return df[df["ts"] <= t].sort_values("ts").groupby(["strike", "kind"], observed=True).tail(1).set_index(["strike", "kind"])

    exps, res = set(), {"LONG": {}, "SHORT": {}}
    cache = {}
    for d in days:
        q = quotes(d)
        if q is not None:
            cache[d] = q
            ex = pd.to_datetime(q["expiry"]).dt.strftime("%Y-%m-%d")
            if (ex == d).any():
                exps.add(d)
    for i, d in enumerate(days[:-1]):
        d2 = days[i + 1]
        if d not in cache or d2 not in cache:
            continue
        s = pd.read_parquet(PQ / f"{g}_idx" / f"{d}.parquet")
        t_in = pd.Timestamp(f"{d} 14:59", tz=tz)
        s = s[(s["ts"] <= t_in) & s["last"].notna()].sort_values("ts")
        if s.empty:
            continue
        atm = float(round(float(s["last"].iloc[-1]) / step) * step)
        q1, q2 = cache[d], cache[d2]
        e1 = pd.to_datetime(q1["expiry"]).dt.strftime("%Y-%m-%d")
        alive = sorted(x for x in e1.unique() if x > d)
        if not alive:
            continue
        e = alive[0]
        a = last_at(q1[e1 == e], pd.Timestamp(f"{d} {T_IN}", tz=tz))
        b = last_at(q2[pd.to_datetime(q2["expiry"]).dt.strftime("%Y-%m-%d") == e], pd.Timestamp(f"{d2} {T_OUT}", tz=tz))
        try:
            ci, pi, co, po = a.loc[(atm, "CE")], a.loc[(atm, "PE")], b.loc[(atm, "CE")], b.loc[(atm, "PE")]
        except KeyError:
            continue
        gap = (date.fromisoformat(d2) - date.fromisoformat(d)).days
        # long: buy at the ask, sell at the bid; short: sell at the bid, buy at the ask (half = 0, quotes are the fills)
        lp = pnl(ci["ask"], pi["ask"], co["bid"], po["bid"], lot, True, 0.0)
        sp = pnl(ci["bid"], pi["bid"], co["ask"], po["ask"], lot, False, 0.0)
        if all(x > 0 for x in (ci["ask"], pi["ask"], co["bid"], po["bid"], ci["bid"], pi["bid"], co["ask"], po["ask"])):
            res["LONG"][d], res["SHORT"][d] = (lp, (d, d2, gap)), (sp, (d, d2, gap))
    report(f"B {name}: 1-min bid / ask, {len(res['LONG'])} nights ({min(res['LONG'])} .. {max(res['LONG'])}), lot {lot}", res, exps, periods=False)


if __name__ == "__main__":
    for n in ("NIFTY", "SENSEX"):
        part_a(n)
    for n in ("NIFTY", "SENSEX"):
        part_b(n)
