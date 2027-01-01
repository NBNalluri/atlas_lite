#!/usr/bin/env python3
"""Gamma flip test (operator 1 Jan 2027: "What is Gamma flip strategy .. did we test that?" -> "yes").

Dealer gamma for NIFTY each morning from the PREVIOUS trading day's NSE open interest (expiries <= 40 days), Black-76
gamma at the day's 09:15 open with India VIX (09:15) as sigma, US sign convention (dealers long calls, short puts), as
atlas_lite/gamma_regime.py. Known before the open, so every use below is causal.
  share = net / total gamma (> 0: 'long gamma', dealers' hedging damps moves; < 0: 'short gamma', hedging chases them)
  flip  = the NIFTY level where net gamma crosses zero (nearest to the open within +-6%); above it = long gamma side

Pre-registered (written before running), judged on 2019-22 and 2023-26 separately; a claim passes only if both halves
point the same way with |t| >= 2 on the difference:
  H1 long-gamma days are calmer: day range / VIX-implied move lower, 13:00-15:14 range lower, first-hour move less
     continued (more mean reversion).
  H2 the same split by the open vs the flip level (above = calmer).
  H3 selling books earn more on long-gamma days: NIFTY eve +-1% strangle and expiry-day ATM straddle (daily NSE
     prices, sell_stress.py), SENSEX eve-close +-0.5% (real 1-min, eve_intraday.py; NIFTY's gamma as the proxy).
  H4 opening-range / previous-day / box breakouts (breakout_genuine.py events) are more often genuine and earn more
     on short-gamma days.
Inputs: data/nifty_opt_oi_long.pkl (gamma_oi_history.py), data/kite_history/nifty_1m_long.json, vix_1m_long.json.
Usage (from atlas_lite/): .venv-with-pandas python research/scripts/gamma_flip_test.py
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.argv = sys.argv[:1]  # breakout_genuine reads optional argv at import
PERIODS = (("2019-22", "2019-01-01", "2022-12-31"), ("2023-26", "2023-01-01", "2026-12-31"))
GRID = np.arange(-0.06, 0.0601, 0.001)


def bars(name):
    days = defaultdict(list)
    for b in json.loads((ROOT / "data/kite_history" / name).read_text())["bars"]:
        d, t = b["t"][:10], b["t"][11:16]
        if "09:15" <= t <= "15:29":
            days[d].append((t, b["o"], b["h"], b["l"], b["c"]))
    return days


def net_gamma(rows, spots, sigma, now):
    """Net and total gamma (rupee-per-1% units x OI) for each spot in ``spots``."""
    exp = np.array([(datetime.fromisoformat(r[0] + "T15:30") - now).total_seconds() / (365 * 86400) for r in rows])
    ok = exp > 0
    if not ok.any():
        return None, None
    K = np.array([r[1] for r in rows], float)[ok]
    sg = np.array([1.0 if r[2] == "CE" else -1.0 for r in rows])[ok]
    oi = np.array([r[3] for r in rows], float)[ok]
    T = exp[ok]
    S = np.asarray(spots, float)[:, None]
    vol = sigma * np.sqrt(T)[None, :]
    d1 = (np.log(S / K[None, :]) + 0.5 * vol ** 2) / vol
    g = np.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi) / (S * vol) * oi[None, :] * S ** 2 * 0.01
    return (g * sg[None, :]).sum(1), g.sum(1)


def readings():
    store = pickle.loads((ROOT / "data/nifty_opt_oi_long.pkl").read_bytes())["days"]
    nifty, vix = bars("nifty_1m_long.json"), bars("vix_1m_long.json")
    oi_days = sorted(d for d in store if store[d])
    out = {}
    j = 0
    for d in sorted(nifty):
        while j + 1 < len(oi_days) and oi_days[j + 1] < d:
            j += 1
        if not oi_days or oi_days[j] >= d or d not in vix or len(nifty[d]) < 300:
            continue
        prev = oi_days[j]
        if (date.fromisoformat(d) - date.fromisoformat(prev)).days > 5:
            continue
        rows = [r for r in store[prev] if r[0] >= d]
        o, v = nifty[d][0][1], vix[d][0][1]
        now = datetime.fromisoformat(d + "T09:15")
        spots = o * (1 + GRID)
        net, tot = net_gamma(rows, spots, v / 100, now)
        if net is None:
            continue
        i0 = int(np.argmin(np.abs(GRID)))
        flip = None
        cross = np.flatnonzero(np.sign(net[:-1]) != np.sign(net[1:]))
        if len(cross):
            c = cross[np.argmin(np.abs(cross - i0))]
            x0, x1, y0, y1 = spots[c], spots[c + 1], net[c], net[c + 1]
            flip = x0 - y0 * (x1 - x0) / (y1 - y0)
        out[d] = {"share": net[i0] / tot[i0], "flip": flip, "above": None if flip is None else (o - flip) / o,
                  "vix": v, "expiry": any(r[0] == d for r in rows)}
    return out, nifty


def outcomes(nifty, d, vix):
    s = nifty[d]
    o = s[0][1]
    H, L = max(b[2] for b in s), min(b[3] for b in s)
    c = [b for b in s if b[0] <= "15:14"][-1][4]
    imp = vix / 100 / math.sqrt(252)
    aft = [b for b in s if "13:00" <= b[0] <= "15:14"]
    fh = [b for b in s if b[0] <= "10:14"]
    r1 = (fh[-1][4] - o) / o
    r2 = (c - fh[-1][4]) / fh[-1][4]
    return {"rng": (H - L) / o / imp,
            "aft": (max(b[2] for b in aft) - min(b[3] for b in aft)) / aft[0][1] / (imp * math.sqrt(135 / 375)),
            "cont": (1 if r1 > 0 else -1) * r2 * 1e4}


def tt(x):
    return mean(x) / (pstdev(x) / math.sqrt(len(x))) if len(x) > 2 and pstdev(x) else float("nan")


def diff_t(a, b):
    if len(a) < 3 or len(b) < 3:
        return float("nan")
    se = math.sqrt(pstdev(a) ** 2 / len(a) + pstdev(b) ** 2 / len(b))
    return (mean(a) - mean(b)) / se if se else float("nan")


def split(label, rows, key, fmt="{:+.3f}"):
    """rows: [(day, group_is_long, value)]"""
    print(f"  {label}")
    for name, a, b in PERIODS:
        L = [v for d, g, v in rows if a <= d <= b and g]
        S = [v for d, g, v in rows if a <= d <= b and not g]
        if not L or not S:
            print(f"    {name}: n/a")
            continue
        print(f"    {name}: long-gamma n {len(L):4d} avg {fmt.format(mean(L))} | short-gamma n {len(S):4d} avg "
              f"{fmt.format(mean(S))} | difference t {diff_t(L, S):+.2f}")


def main():
    R, nifty = readings()
    ds = sorted(R)
    print(f"days with a reading: {len(ds)} ({ds[0]} .. {ds[-1]}); long-gamma share "
          f"{sum(R[d]['share'] > 0 for d in ds) / len(ds):.0%}; flip found on {sum(R[d]['flip'] is not None for d in ds)}")
    for name, a, b in PERIODS:
        x = [R[d]["share"] for d in ds if a <= d <= b]
        if not x:
            continue
        print(f"  {name}: {len(x)} days, long-gamma {sum(v > 0 for v in x) / len(x):.0%}, median share {np.median(x):+.2f}")
    O = {d: outcomes(nifty, d, R[d]["vix"]) for d in ds}
    nonexp = [d for d in ds if not R[d]["expiry"]]
    print("\nH1  long vs short gamma (share > 0), non-expiry days")
    for k, lab in (("rng", "day range / VIX-implied day move"), ("aft", "13:00-15:14 range / implied"),
                   ("cont", "first-hour move continued, bp (+ = trend, - = reversal)")):
        split(lab, [(d, R[d]["share"] > 0, O[d][k]) for d in nonexp], k, "{:+.2f}" if k == "cont" else "{:.3f}")
    print("  expiry days only")
    split("day range / implied", [(d, R[d]["share"] > 0, O[d]["rng"]) for d in ds if R[d]["expiry"]], "rng", "{:.3f}")
    print("  strongest vs weakest third of share (non-expiry), day range / implied")
    q = np.quantile([R[d]["share"] for d in nonexp], [1 / 3, 2 / 3])
    split("top third (long) vs bottom third", [(d, R[d]["share"] > q[1], O[d]["rng"]) for d in nonexp
                                              if R[d]["share"] > q[1] or R[d]["share"] < q[0]], "rng", "{:.3f}")

    print("\nH2  open above vs below the flip level, non-expiry days (group 'long' = above)")
    fl = [d for d in nonexp if R[d]["above"] is not None]
    for k, lab in (("rng", "day range / implied"), ("aft", "13:00-15:14 range / implied"), ("cont", "first hour continued, bp")):
        split(lab, [(d, R[d]["above"] > 0, O[d][k]) for d in fl], k, "{:+.2f}" if k == "cont" else "{:.3f}")
    near = [d for d in fl if abs(R[d]["above"]) <= 0.005]
    print(f"  open within 0.5% of the flip: {len(near)} days")
    split("  day range / implied, near-flip days vs the rest", [(d, abs(R[d]["above"] or 9) <= 0.005, O[d]["rng"]) for d in fl],
          "rng", "{:.3f}")

    print("\nH3  selling books by the gamma reading (₹ a week, 1 lot, charges)")
    import sell_stress as SS
    import eve_intraday as EI
    opt, day, _ = SS.load()
    sess = sorted(day)
    weeks = SS.run(opt, day)

    def eve_of(e):
        i = next((j for j, x in enumerate(sess) if x >= e), None)
        return sess[i - 1] if i else None

    for key, lab, when in (("eve", "NIFTY eve ±1% strangle (eve open → expiry)", "eve"),
                           ("day", "NIFTY expiry-day ATM straddle, +50% stops", "exp")):
        rows = []
        for w in weeks:
            if w.get(key) is None:
                continue
            d = eve_of(w["expiry"]) if when == "eve" else w["expiry"]
            if d in R:
                rows.append((d, R[d]["share"] > 0, w[key]))
        split(lab, rows, key, "{:+8,.0f}")
    res, _ = EI.run("SENSEX", 20, 0.005, 0.5)
    rows = []
    for e, v in res.items():
        d = eve_of(e)
        if d in R:
            rows.append((d, R[d]["share"] > 0, v))
    split("SENSEX eve-close ±0.5% (NIFTY gamma at the eve's open; 2023-26 only)", rows, "sx", "{:+8,.0f}")

    print("\nH4  breakouts by the gamma reading (TEST-style: all events; traded as futures, 0.067% cost)")
    import breakout_genuine as BG
    ev = BG.build()
    rows_g = [(r["day"], R[r["day"]]["share"] > 0, float(r["genuine"])) for r in ev if r["day"] in R]
    rows_p = [(r["day"], R[r["day"]]["share"] > 0, r["pts"] * 1e4) for r in ev if r["day"] in R]
    split("genuine rate (+0.4% before -0.2%)", rows_g, "g", "{:.3f}")
    split("trade result, bp after cost", rows_p, "p", "{:+.2f}")
    for kind in ("ORB", "PDHL", "BOX"):
        split(f"  {kind} only, bp", [(r["day"], R[r["day"]]["share"] > 0, r["pts"] * 1e4) for r in ev
                                     if r["day"] in R and r["kind"] == kind], "p", "{:+.2f}")


if __name__ == "__main__":
    main()
