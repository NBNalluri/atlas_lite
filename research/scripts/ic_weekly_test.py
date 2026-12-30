#!/usr/bin/env python3
"""Operator's iron condor (screenshot, 23 Dec 2026, NIFTY 29 Dec expiry, spot 25,526): buy 24750 PE, sell 25100 PE,
sell 26000 CE, buy 26350 CE; credit 24.5 pts (Rs 1,593 a lot), held to expiry.
Same shape on every NIFTY weekly expiry: short put 1.67% below spot, short call 1.86% above, wings 1.37% (350 pts)
beyond the shorts, strikes rounded to 50, set from spot at the entry minute k sessions before the expiry (k = 1..4;
the screenshot is k 3, a normal Wednesday before a Tuesday expiry is k 4). No stop, no adjustment; settles at the
expiry's 15:29 index close at intrinsic, STT on an in-the-money long leg's exercise (0.125% of intrinsic).
A: 1-min last trades (data/hf_options raw per-expiry files, every strike, Aug 2023 - Jul 2026): sell at the entry minute's open - 0.5, buy at open + 0.5.
B: 1-min bid / ask (second broker, Aug - Dec 2026): sell at the bid, buy at the ask.
1 lot = 65, Kite charges. Usage: data/nubra/venv/bin/python research/scripts/ic_weekly_test.py
"""
from __future__ import annotations

import glob
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expiry_10am_sell import PERIODS, ROOT, kite_nfo_charges, px, summary  # noqa: E402

H = ROOT / "data/hf_options"
PQ = ROOT / "data/nubra/parquet/1m"
LOT, STEP = 65, 50
SP, SC, WING = 1.67, 1.86, 1.37  # % from spot
ENTRIES = ("10:00", "15:15")


def strikes(spot):
    r = lambda x: int(round(x / STEP) * STEP)  # noqa: E731
    sp, sc = r(spot * (1 - SP / 100)), r(spot * (1 + SC / 100))
    w = r(spot * WING / 100)
    return [(sp - w, "PE", +1), (sp, "PE", -1), (sc, "CE", -1), (sc + w, "CE", +1)]  # +1 long, -1 short


def settle(legs, fills, close):
    """legs: [(K, side, sign, entry px)]; returns rupees after charges."""
    pnl, stt = 0.0, 0.0
    for k, side, sign, p in legs:
        iv = max(0.0, close - k) if side == "CE" else max(0.0, k - close)
        pnl += sign * (iv - p) * LOT
        if sign > 0 and iv > 0:
            stt += 0.00125 * iv * LOT
    return pnl - kite_nfo_charges(fills)["total"] - stt


def part_a():
    ohlc = pickle.loads((H / "_nifty_index_ohlc.pkl").read_bytes())
    exps = sorted({Path(f).name.rsplit("_", 1)[1][:10] for f in glob.glob(str(H / "options_NIFTY_*.parquet"))})
    sess = sorted(d for d in ohlc if ohlc.get(d))
    res = {}
    for e in exps:
        if e not in sess or not ohlc.get(e):
            continue
        close = ohlc[e][-1][4]
        raw = pd.read_parquet(H / f"options_NIFTY_{e}.parquet")  # every strike of this expiry, every day it traded
        raw["hm"] = raw["timestamp"].dt.strftime("%H:%M")
        raw["day"] = raw["trading_day"].astype(str).str[:10]
        book = {key: {r.hm: (r.open, r.high, r.low, r.close) for r in g.itertuples()}
                for key, g in raw.groupby(["day", "strike", "option_type"])}
        i = sess.index(e)
        for k in (1, 2, 3, 4):
            if i - k < 0:
                continue
            d = sess[i - k]
            bars = {b[0]: b for b in ohlc[d]}
            for t in ENTRIES:
                prev = f"{t[:3]}{int(t[3:]) - 1:02d}" if t[3:] != "00" else f"{int(t[:2]) - 1:02d}:59"
                if prev not in bars:
                    continue
                spot = bars[prev][4]
                legs, fills, ok = [], [], True
                for K, side, sign in strikes(spot):
                    leg = book.get((d, K, side))
                    o = (px(leg, t, 0) or px(leg, t, 3, back=3)) if leg else None
                    if not o:
                        ok = False
                        break
                    p = o + 0.5 if sign > 0 else o - 0.5
                    legs.append((K, side, sign, p))
                    fills.append((p, LOT, "buy" if sign > 0 else "sell"))
                res.setdefault((k, t), {})[e] = (settle(legs, fills, close), sum(-s * p for _, _, s, p in legs)) if ok else None
    print("===== A: 1-min last trades, NIFTY weekly expiries Aug 2023 - Jul 2026, held to expiry")
    for (k, t), v in sorted(res.items()):
        miss = sum(x is None for x in v.values())
        cr = [x[1] for x in v.values() if x]
        print(f"--- entry {k} session(s) before expiry at {t}  (median credit {sorted(cr)[len(cr) // 2]:.1f} pts"
              + (f"; skipped {miss}: a strike not traded)" if miss else ")"))
        for lab, a, b in PERIODS + [("ALL", "0000", "9999")]:
            print(f"    {lab:32s} {summary([x[0] for d, x in v.items() if x and a <= d <= b])}")
    return res


def part_b():
    exp_days = sorted(p.stem for p in (PQ / "nifty_idx").glob("*.parquet"))
    tz = "Asia/Kolkata"
    idx = {d: pd.read_parquet(PQ / "nifty_idx" / f"{d}.parquet") for d in exp_days}
    res = {}
    for e in exp_days:
        o = pd.read_parquet(PQ / "nifty_opt" / f"{e}.parquet")
        if not (pd.to_datetime(o["expiry"]).dt.strftime("%Y-%m-%d") == e).any():
            continue  # not an expiry day
        s = idx[e][idx[e]["last"].notna()].sort_values("ts")
        close = float(s["last"].iloc[-1])
        i = exp_days.index(e)
        for k in (1, 2, 3, 4):
            if i - k < 0:
                continue
            d = exp_days[i - k]
            frames = [pd.read_parquet(p) for p in (PQ / "nifty_opt" / f"{d}.parquet", PQ / "nifty_opt2" / f"{d}.parquet") if p.exists()]
            q = pd.concat(frames)
            q = q[pd.to_datetime(q["expiry"]).dt.strftime("%Y-%m-%d") == e]
            if q.empty:
                continue
            for t in ENTRIES:
                ts = pd.Timestamp(f"{d} {t}", tz=tz)
                si = idx[d][(idx[d]["ts"] <= ts) & idx[d]["last"].notna()].sort_values("ts")
                spot = float(si["last"].iloc[-1])
                last = q[q["ts"] <= ts].sort_values("ts").groupby("symbol", observed=True).tail(1).set_index(["strike", "kind"])
                legs, fills, ok = [], [], True
                for K, side, sign in strikes(spot):
                    try:
                        r = last.loc[(float(K), side)]
                    except KeyError:
                        ok = False
                        break
                    p = float(r["ask"] if sign > 0 else r["bid"])
                    if not p > 0:
                        ok = False
                        break
                    legs.append((K, side, sign, p))
                    fills.append((p, LOT, "buy" if sign > 0 else "sell"))
                res.setdefault((k, t), {})[e] = (settle(legs, fills, close), sum(-s * p for _, _, s, p in legs)) if ok else None
    print("\n===== B: 1-min bid / ask, NIFTY Tuesday expiries Aug - Dec 2026, held to expiry")
    for (k, t), v in sorted(res.items()):
        miss = sum(x is None for x in v.values())
        cr = [x[1] for x in v.values() if x]
        print(f"--- entry {k} session(s) before at {t}  (median credit {sorted(cr)[len(cr) // 2]:.1f} pts" + (f"; skipped {miss})" if miss else ")"))
        print(f"    {summary([x[0] for x in v.values() if x])}")
        print("    " + ", ".join(f"{d[5:]} {x[0]:+,.0f}" for d, x in sorted(v.items()) if x))


if __name__ == "__main__":
    part_a()
    part_b()
