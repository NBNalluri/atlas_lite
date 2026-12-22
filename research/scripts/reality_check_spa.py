#!/usr/bin/env python3
"""White's Reality Check (Econometrica 2000) and Hansen's SPA test (JBES 2005) on a universe of buying strategies.

Question: after allowing for the whole set of buying rules tried, does the BEST one beat "don't trade" (P&L 0)?
H0: no strategy in the universe has a positive expected daily P&L. Small p = some strategy beats not trading.

Universe (frozen before running), all on real 1-min NIFTY option prices, 712 days Aug 2023 - Jul 2026, Kite charges,
1 lot, fills from buy_research_kit (buy at open + 0.5, sell at close - 0.5):
  entry T = 09:16, 09:30, then every 15 min to 14:45 (22 times) x hold 15 / 30 / 60 min / to 15:14 (4)
  x 7 rules: ATM straddle, ATM CE, ATM PE, follow the last 15 min (CE if up, PE if down), fade it,
             follow the move since 09:15, fade it
  x 3 day filters: all days, expiry days only, non-expiry days only  -> up to 1,848 strategies
  + the 48 Vol-buy exit cells (deep_buy_exits.run on the Vol-buy signal days; vol_buy_dsr.py)
Each strategy's daily P&L is 0 on days it does not trade. Columns that trade on fewer than 20 days are dropped.

Tests: stationary bootstrap (Politis & Romano 1994), mean block 5 days, B = 3,000.
  RC  : V = max_k sqrt(n) mean_k ;  V*_b = max_k sqrt(n) (mean*_k - mean_k)
  SPA : T = max(0, max_k sqrt(n) mean_k / w_k), w_k = bootstrap sd of sqrt(n) mean*_k; recentring
        SPA_c g_k = mean_k if sqrt(n) mean_k / w_k >= -sqrt(2 log log n) else 0; SPA_l g_k = max(mean_k, 0);
        SPA_u g_k = mean_k. p = share of T*_b >= T.
Run on the whole period, SEARCH (Aug 2023 - Dec 2024) and TEST (Jan 2025 - Jul 2026).
Cache: scratchpad/rc_spa_matrix.pkl (delete it to rebuild).
"""
import itertools
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HM, SEARCH, TEST, load, mins, trade  # noqa: E402
from deep_buy_exits import run as vb_run  # noqa: E402

CACHE = Path("/Users/babunalluri/MyWork/atlas_lite/scratchpad/rc_spa_matrix.pkl")
B, BLOCK, SEED = 3000, 5, 20261222


def build():
    days = load()
    ds = sorted(days)
    Ts = ["09:16", "09:30"] + [HM[m] for m in range(mins("09:45"), mins("14:45") + 1, 15)]
    holds = (15, 30, 60, None)
    rules = ("straddle", "CE", "PE", "mom_follow", "mom_fade", "open_follow", "open_fade")
    cols = {(r, T, h, f): {} for r in rules for T in Ts for h in holds for f in ("all", "E0", "nonE0")}
    for n, d in enumerate(ds):
        day, idx = days[d], days[d]["idx"]
        e0 = day["expiry_day"]
        for T in Ts:
            prev, back = HM[mins(T) - 1], HM[mins(T) - 16]
            if prev not in idx:
                continue
            spot = idx[prev][3]
            K = round(spot / 50) * 50
            mom = spot - idx[back][3] if back in idx else 0.0
            opn = spot - idx["09:15"][0]
            for h in holds:
                X = "15:14" if h is None else HM[min(mins(T) + h, mins("15:14"))]
                if X <= T:
                    continue
                ce, pe = trade(day, "CE", K, T, X), trade(day, "PE", K, T, X)
                if ce is None or pe is None:
                    continue
                val = {"straddle": ce + pe, "CE": ce, "PE": pe,
                       "mom_follow": (ce if mom > 0 else pe) if mom else None,
                       "mom_fade": (pe if mom > 0 else ce) if mom else None,
                       "open_follow": (ce if opn > 0 else pe) if opn else None,
                       "open_fade": (pe if opn > 0 else ce) if opn else None}
                for r, v in val.items():
                    if v is None:
                        continue
                    cols[(r, T, h, "all")][d] = v
                    cols[(r, T, h, "E0" if e0 else "nonE0")][d] = v
        if n % 100 == 0:
            print(f"  built {n}/{len(ds)} days", flush=True)
    # Vol-buy: 48 exit cells on its signal days (same construction as vol_buy_dsr.py)
    rows = [r for r in json.load(open("/Users/babunalluri/MyWork/atlas_lite/research/scripts/deep_buy_size_rows_rich.json")) if not r["exp"]]
    srch = sorted(r["R"] for r in rows if r["d"] <= "2024-12-31")
    cut = srch[int(len(srch) * 0.9)]
    first = {}
    for r in sorted(rows, key=lambda r: (r["d"], r["T"])):
        if r["R"] >= cut and r["d"] not in first:
            first[r["d"]] = r
    for cfg in itertools.product((0.3, 0.5, 1.0, None), (0.25, 0.4, None), (True, False), (None, 120)):
        out = {}
        for d, r in first.items():
            prev = HM[mins(r["T"]) - 1]
            if d in days and prev in days[d]["idx"]:
                K = round(days[d]["idx"][prev][3] / 50) * 50
                v = vb_run(days[d], K, r["T"], *cfg)
                if v is not None:
                    out[d] = v
        cols[("volbuy",) + cfg] = out
    names = [k for k, v in cols.items() if len(v) >= 20]
    M = np.array([[cols[k].get(d, 0.0) for k in names] for d in ds], dtype=float)
    return ds, names, M


def stationary_idx(n, rng):
    """One stationary-bootstrap resample of 0..n-1 (geometric blocks, mean length BLOCK, wrap-around)."""
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(n)
    new = rng.random(n) < 1.0 / BLOCK
    starts = rng.integers(n, size=n)
    for t in range(1, n):
        idx[t] = starts[t] if new[t] else (idx[t - 1] + 1) % n
    return idx


def tests(M, label, names):
    n, k = M.shape
    keep = (M != 0).sum(0) >= 20
    M, nm = M[:, keep], [x for x, f in zip(names, keep) if f]
    n, k = M.shape
    rng = np.random.default_rng(SEED)
    mu = M.mean(0)
    rootn = math.sqrt(n)
    boots = np.empty((B, k))
    for b in range(B):
        boots[b] = M[stationary_idx(n, rng)].mean(0)
    w = (rootn * boots).std(0)
    w[w == 0] = np.inf
    # Reality Check
    V = rootn * mu.max()
    Vb = (rootn * (boots - mu)).max(1)
    p_rc = (Vb >= V).mean()
    # SPA
    tstat = rootn * mu / w
    Tobs = max(0.0, tstat.max())
    thr = -math.sqrt(2 * math.log(math.log(n)))
    ps = {}
    for nmx, g in (("SPA_c", np.where(tstat >= thr, mu, 0.0)), ("SPA_l", np.maximum(mu, 0.0)), ("SPA_u", mu)):
        Tb = np.maximum(0.0, (rootn * (boots - g) / w).max(1))
        ps[nmx] = (Tb >= Tobs).mean()
    best = int(np.argmax(tstat))
    best_mu = int(np.argmax(mu))
    npos = int((mu > 0).sum())
    print(f"\n== {label}: {n} days, {k} strategies, {npos} with mean > 0 ==")
    print(f"  best by mean : {nm[best_mu]}  ₹{mu[best_mu]:+,.0f} a day (t {tstat[best_mu]:.2f}, trades {(M[:, best_mu] != 0).sum()})")
    print(f"  best by t    : {nm[best]}  ₹{mu[best]:+,.0f} a day (t {tstat[best]:.2f}, trades {(M[:, best] != 0).sum()})")
    print(f"  White Reality Check p = {p_rc:.3f}")
    print(f"  Hansen SPA p: consistent {ps['SPA_c']:.3f} | lower {ps['SPA_l']:.3f} | upper {ps['SPA_u']:.3f}")
    # Vol-buy family alone (48 cells) and the chosen Vol-buy cell
    vb = [i for i, x in enumerate(nm) if x[0] == "volbuy"]
    return {"label": label, "days": n, "k": k, "npos": npos, "best_mu": [str(nm[best_mu]), float(mu[best_mu]), float(tstat[best_mu])],
            "best_t": [str(nm[best]), float(mu[best]), float(tstat[best])], "rc": float(p_rc),
            "spa_c": float(ps["SPA_c"]), "spa_l": float(ps["SPA_l"]), "spa_u": float(ps["SPA_u"]), "n_volbuy": len(vb)}


def main():
    if CACHE.exists():
        ds, names, M = pickle.loads(CACHE.read_bytes())
    else:
        ds, names, M = build()
        CACHE.write_bytes(pickle.dumps((ds, names, M)))
    print(f"matrix: {M.shape[0]} days x {M.shape[1]} strategies")
    dsa = np.array(ds)
    out = [tests(M, "whole period Aug 2023 - Jul 2026", names)]
    for lab, (a, b) in (("SEARCH Aug 2023 - Dec 2024", SEARCH), ("TEST Jan 2025 - Jul 2026", TEST)):
        sel = (dsa >= a) & (dsa <= b)
        out.append(tests(M[sel], lab, names))
    # the Vol-buy family on its own (its 48 exit variants): does the best exit beat not trading?
    vb = [i for i, x in enumerate(names) if x[0] == "volbuy"]
    out.append(tests(M[:, vb], "Vol-buy family only (48 exit variants), whole period", [names[i] for i in vb]))
    json.dump(out, open("/Users/babunalluri/MyWork/atlas_lite/research/scripts/reality_check_spa.json", "w"), indent=1)


if __name__ == "__main__":
    main()
