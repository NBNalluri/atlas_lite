#!/usr/bin/env python3
"""NSE-BSE stock arbitrage on Nubra's 1-second best bid / ask (data/nubra/parquet/1s/stocks), reopened 22 Dec 2026.

Nov 2026 on Kite (live quotes, paper fills): ~40% of signals had no fresh quote within 2 s, one-leg fills, every
delay lost; verdict: the gaps are mostly stale quotes on thin stocks.

Here, per stock and second (09:15:30-15:10): gap A = BSE bid - NSE ask (buy NSE, sell BSE), gap B = NSE bid - BSE ask.
Size: Rs 1 lakh of the stock (as in Nov). A signal fires when gap x qty minus the round trip's charges >= THR.
Both legs fill L seconds later (L = 0 / 1 / 2 / 5) at the quotes then showing (no partial fills; one position per
stock). Exit: the first second the unwind (sell where bought at the bid, buy where sold at the ask) is >= 0, else
15:15. Charges: nubra_kit.eq_order on all four orders.
Also: how long each signal's gap lasts (seconds it stays open) and whether each exchange traded in the signal second
(a stale quote seldom has trades behind it).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nubra_kit as nk  # noqa: E402
from nubra_to_parquet import PQ  # noqa: E402

THRS = (1.0, 100.0, 300.0, 500.0)
LATS = (0, 1, 2, 5)
NOTIONAL = 100_000.0
UNIV = json.load(open(Path(__file__).resolve().parents[2] / "data" / "arb_universe.json"))
GROUP = {e["nse"]: g for g, es in UNIV.items() for e in es}


def grid(df, sym, day):
    s = df[df["symbol"] == sym].set_index("ts")[["bid", "ask", "traded"]]
    s = s[~s.index.duplicated(keep="last")]
    g = pd.date_range(pd.Timestamp(f"{day} 09:15:00", tz="Asia/Kolkata"), pd.Timestamp(f"{day} 15:29:59", tz="Asia/Kolkata"), freq="1s")
    out = s.reindex(s.index.union(g))
    out[["bid", "ask"]] = out[["bid", "ask"]].ffill()
    # a 0 bid / ask = no orders on that side (e.g. a stock at its price band): no quote, not a price of Rs 0
    out[["bid", "ask"]] = out[["bid", "ask"]].where(out[["bid", "ask"]] > 0)
    out["traded"] = out["traded"].fillna(False)
    return out.reindex(g)


START, STOP, FLAT = 30, 21300, 21600  # seconds after 09:15:00: 09:15:30, 15:10 (last signal), 15:15 (forced exit)


def charges4(buy, sell, out_sell, out_buy, qty, bx, sx):
    return (nk.eq_order(buy, qty, "buy", bx) + nk.eq_order(sell, qty, "sell", sx)
            + nk.eq_order(out_sell, qty, "sell", bx) + nk.eq_order(out_buy, qty, "buy", sx))


def run_pair(n, b, thr, lat):
    """n, b: 1s grids (NSE, BSE). Returns trades: (net Rs, held s, gap lasted s, NSE traded, BSE traded)."""
    nb, na, bb, ba = (x.to_numpy(float) for x in (n["bid"], n["ask"], b["bid"], b["ask"]))
    ntr, btr = n["traded"].to_numpy(bool), b["traded"].to_numpy(bool)
    gA, gB = bb - na, nb - ba  # A: buy NSE / sell BSE; B: buy BSE / sell NSE
    ref = np.nanmedian(na)
    if not np.isfinite(ref) or ref <= 0 or NOTIONAL // ref < 1:
        return []
    qty = int(NOTIONAL // ref)
    trades, t = [], START
    while t < STOP:
        side = None
        for sd, g in (("A", gA), ("B", gB)):
            if not np.isfinite(g[t]) or g[t] <= 0:
                continue
            buy, sell = (na[t], bb[t]) if sd == "A" else (ba[t], nb[t])
            bx, sx = ("NSE", "BSE") if sd == "A" else ("BSE", "NSE")
            # the unwind at no gap: assume the far legs come back at the same prices
            est = g[t] * qty - charges4(buy, sell, sell, buy, qty, bx, sx)
            if est >= thr:
                side = sd
                break
        if side is None:
            t += 1
            continue
        g = gA if side == "A" else gB
        k = t
        while k < len(g) and np.isfinite(g[k]) and g[k] > 0:
            k += 1
        lasted = k - t
        e = t + lat
        buy, sell = (na[e], bb[e]) if side == "A" else (ba[e], nb[e])
        bx, sx = ("NSE", "BSE") if side == "A" else ("BSE", "NSE")
        if not (np.isfinite(buy) and np.isfinite(sell)):  # a quote gone by the fill: no trade
            t = k + 1 if k > t else t + 1
            continue
        rev = gB if side == "A" else gA  # unwind: sell where bought at its bid, buy back where sold at its ask
        u = e + 1
        while u < FLAT and not (np.isfinite(rev[u]) and rev[u] >= 0):
            u += 1
        exs, exb = (nb, ba) if side == "A" else (bb, na)
        if not (np.isfinite(exs[u]) and np.isfinite(exb[u])):  # a side empty at the exit: nearest valid quotes
            later = [k for k in range(u, len(exs)) if np.isfinite(exs[k]) and np.isfinite(exb[k])]
            earlier = [k for k in range(u, e, -1) if np.isfinite(exs[k]) and np.isfinite(exb[k])]
            u = later[0] if later else (earlier[0] if earlier else None)
        if u is None:  # never a two-sided exit quote all day: assume it unwinds at the entry prices (no gain)
            u, out_sell, out_buy = FLAT, buy, sell
        else:
            out_sell, out_buy = exs[u], exb[u]
        gross = (sell - buy + out_sell - out_buy) * qty
        trades.append((gross - charges4(buy, sell, out_sell, out_buy, qty, bx, sx), u - e, lasted,
                       bool(ntr[t]), bool(btr[t])))
        t = u + 1
    return trades


def main():
    root = PQ / "1s" / "stocks"
    days = sorted(p.stem for p in root.glob("*.parquet"))
    if not days:
        raise SystemExit("no 1s stock data converted yet (run nubra_to_parquet.py)")
    res = defaultdict(list)  # (group, thr, lat) -> trades
    per_day = defaultdict(float)
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None  # e.g. small
    for day in days:
        df = pd.read_parquet(root / f"{day}.parquet", columns=["ts", "symbol", "bid", "ask", "traded"])
        df["symbol"] = df["symbol"].astype(str)
        syms = {s.split(":", 1)[1] for s in df["symbol"].unique() if s.startswith("NSE:")}
        pairs = [s for s in syms if f"BSE:{s}" in set(df["symbol"].unique())]
        print(f"{day}: {len(pairs)} pairs", flush=True)
        for s in pairs:
            if only and GROUP.get(s, "other") not in only:
                continue
            n, b = grid(df, f"NSE:{s}", day), grid(df, f"BSE:{s}", day)
            for thr in THRS:
                for lat in LATS:
                    tr = run_pair(n, b, thr, lat)
                    res[(GROUP.get(s, "other"), thr, lat)] += tr
                    if thr == 500.0 and lat == 1:
                        per_day[day] += sum(x[0] for x in tr)
    print(f"\n{len(days)} days ({days[0]} .. {days[-1]}); Rs 1 lakh a trade; nets after all 4 orders' charges")
    print(f"{'group':<6} {'thr':>5} {'lat':>3} {'trades':>7} {'net Rs':>10} {'per trade':>9} {'won':>5} "
          f"{'held s (med)':>12} {'gap lasted s (med)':>18} {'NSE traded':>10} {'BSE traded':>10}")
    for (g, thr, lat), tr in sorted(res.items()):
        if not tr:
            continue
        nets = [x[0] for x in tr]
        print(f"{g:<6} {thr:5.0f} {lat:3d} {len(tr):7d} {sum(nets):10,.0f} {mean(nets):9,.0f} "
              f"{sum(1 for x in nets if x > 0) / len(nets):5.0%} {median(x[1] for x in tr):12.0f} "
              f"{median(x[2] for x in tr):18.0f} {sum(x[3] for x in tr) / len(tr):10.0%} {sum(x[4] for x in tr) / len(tr):10.0%}")
    print("\nper day, Rs 500 bar, 1 s delay, all groups:", {d: round(v) for d, v in per_day.items()})


if __name__ == "__main__":
    main()
