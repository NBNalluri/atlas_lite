#!/usr/bin/env python3
"""Part B of expiry_10am_sell.py: the same rule (sell at 10:00 on the expiry day, no stop, broker square-off ~15:25)
on the second broker's 1-minute best bid / ask, 19 Aug - 22 Dec 2026 (NIFTY Tuesday, SENSEX Thursday expiries).
Sell at the bid, buy back at the ask (buyer: buy at the ask, sell at the bid), quotes as of the 10:00 and exit
minutes (carried forward). Same structures, lots and charges as Part A.
Usage: data/nubra/venv/bin/python research/scripts/expiry_10am_sell_bidask.py   (after nubra_to_parquet.py --interval 1m)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expiry_10am_sell import IDX, STRUCTS, summary  # noqa: E402
from expiry_10am_sell import kite_nfo_charges  # noqa: E402

PQ = Path(__file__).resolve().parents[2] / "data/nubra/parquet/1m"


def at(df, t):
    """Last row at or before t for each symbol (quotes carried forward)."""
    x = df[df["ts"] <= t].sort_values("ts").groupby("symbol", observed=True).tail(1)
    return x.set_index(["strike", "kind"])


def day_quotes(g, d):
    frames = [pd.read_parquet(p) for p in (PQ / f"{g}_opt" / f"{d}.parquet", PQ / f"{g}_opt2" / f"{d}.parquet") if p.exists()]
    if not frames:
        return None
    o = pd.concat(frames)
    o = o[pd.to_datetime(o["expiry"]).dt.strftime("%Y-%m-%d") == d]
    return o if len(o) else None


def spot_at(g, d, t):
    p = PQ / f"{g}_idx" / f"{d}.parquet"
    if not p.exists():
        return None
    s = pd.read_parquet(p)
    s = s[(s["ts"] <= t) & s["last"].notna()]
    return float(s.sort_values("ts")["last"].iloc[-1]) if len(s) else None


def main():
    for name, cfg in IDX.items():
        g = name.lower()
        days = sorted(p.stem for p in (PQ / f"{g}_idx").glob("*.parquet"))
        res = {}
        for d in days:
            o = day_quotes(g, d)
            if o is None:
                continue
            tz = "Asia/Kolkata"
            t_in, t_out = pd.Timestamp(f"{d} 10:00", tz=tz), {e: pd.Timestamp(f"{d} {e}", tz=tz) for e in ("15:25", "15:15")}
            spot = spot_at(g, d, t_in)
            if spot is None:
                continue
            qin = at(o, t_in)
            qout = {e: at(o, t) for e, t in t_out.items()}
            step, lot = cfg["step"], cfg["lot"]
            atm = round(spot / step) * step
            for sname, pct in STRUCTS.items():
                off = round(spot * pct / 100 / step) * step
                for short in (True, False):
                    for e in ("15:25", "15:15"):
                        pnl, fills, ok = 0.0, [], True
                        for k, side in ((atm + off, "CE"), (atm - off, "PE")):
                            try:
                                a, b = qin.loc[(float(k), side)], qout[e].loc[(float(k), side)]
                            except KeyError:
                                ok = False
                                break
                            if short:
                                sell, buy = a["bid"], b["ask"]
                            else:
                                buy, sell = a["ask"], max(0.05, b["bid"])
                            if not (sell > 0 and buy > 0):
                                ok = False
                                break
                            pnl += (sell - buy) * lot
                            fills += [(sell, lot, "sell"), (buy, lot, "buy")]
                        key = (sname, "SELL" if short else "BUY", e)
                        res.setdefault(key, {})[d] = (pnl - kite_nfo_charges(fills)["total"]) if ok else None
        exp_days = sorted({d for v in res.values() for d in v})
        print(f"\n===== {name}: {len(exp_days)} expiry days with quotes ({exp_days[0]} .. {exp_days[-1]}), lot {cfg['lot']}")
        for (sname, side, e), v in res.items():
            if side == "BUY" and e != "15:25":
                continue
            xs = [x for x in v.values() if x is not None]
            miss = sum(x is None for x in v.values())
            print(f"--- {side} {sname}, 10:00 -> {e}" + (f" (skipped {miss})" if miss else ""))
            print(f"    {summary(xs)}")
            if side == "SELL" and e == "15:25":
                print("    days: " + ", ".join(f"{d[5:]} {x:+,.0f}" for d, x in sorted(v.items()) if x is not None))


if __name__ == "__main__":
    main()
