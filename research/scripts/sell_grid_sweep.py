#!/usr/bin/env python3
"""Every intraday selling rule we could think of, on real 1-minute NIFTY option prices (sell_engine.py),
then White's Reality Check and Hansen's SPA over the whole set (reality_check_spa.tests).

Grid (frozen before running):
  entry      09:16 09:20 09:30 10:00 11:00 12:00 13:00 14:00            (exit 15:15)
  structure  ATM straddle; strangles +-100 / 200 / 300 pts; strangles at premium Rs 20 / 50 / 100;
             iron fly (ATM + wings 200 / 400); iron condor (+-200 + wings 200 further)
  stops      none; leg 20 / 25 / 30 / 40 / 50 / 100%; leg 25 / 30 / 50% + trail to cost; leg 25 / 30% + 1 re-entry;
             combined premium 20 / 30 / 50%                                 (15)
  target     none; 30% / 50% of the credit                                  (3)
  days       all / expiry day / other days (split of the same daily rows)
Each cell's daily P&L is 0 on days it has no trade. Output: scratchpad/sell_grid_matrix.pkl, sell_grid_sweep.log.
"""
from __future__ import annotations

import itertools
import math
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from sell_engine import SEARCH, TEST, load, run_day, stats  # noqa: E402

CACHE = Path("/Users/babunalluri/MyWork/atlas_lite/scratchpad/sell_grid_matrix.pkl")
ENTRIES = ["09:16", "09:20", "09:30", "10:00", "11:00", "12:00", "13:00", "14:00"]
S = lambda side, pick, short=True: {"side": side, "pick": pick, "short": short}  # noqa: E731
STRUCT = {
    "straddle": [S("CE", ("atm",)), S("PE", ("atm",))],
    "strangle100": [S("CE", ("pts", 100)), S("PE", ("pts", 100))],
    "strangle200": [S("CE", ("pts", 200)), S("PE", ("pts", 200))],
    "strangle300": [S("CE", ("pts", 300)), S("PE", ("pts", 300))],
    "prem20": [S("CE", ("prem", 20)), S("PE", ("prem", 20))],
    "prem50": [S("CE", ("prem", 50)), S("PE", ("prem", 50))],
    "prem100": [S("CE", ("prem", 100)), S("PE", ("prem", 100))],
    "ironfly200": [S("CE", ("atm",)), S("PE", ("atm",)), S("CE", ("pts", 200), False), S("PE", ("pts", 200), False)],
    "ironfly400": [S("CE", ("atm",)), S("PE", ("atm",)), S("CE", ("pts", 400), False), S("PE", ("pts", 400), False)],
    "condor200": [S("CE", ("pts", 200)), S("PE", ("pts", 200)), S("CE", ("pts", 400), False), S("PE", ("pts", 400), False)],
}
STOPS = {
    "none": {}, "sl20": {"leg_sl": 0.2}, "sl25": {"leg_sl": 0.25}, "sl30": {"leg_sl": 0.3}, "sl40": {"leg_sl": 0.4},
    "sl50": {"leg_sl": 0.5}, "sl100": {"leg_sl": 1.0},
    "sl25trail": {"leg_sl": 0.25, "trail_cost": True}, "sl30trail": {"leg_sl": 0.3, "trail_cost": True},
    "sl50trail": {"leg_sl": 0.5, "trail_cost": True},
    "sl25re1": {"leg_sl": 0.25, "reentry": 1}, "sl30re1": {"leg_sl": 0.3, "reentry": 1},
    "comb20": {"comb_sl": 0.2}, "comb30": {"comb_sl": 0.3}, "comb50": {"comb_sl": 0.5},
}
TARGETS = {"notgt": {}, "tg30": {"tgt": 0.3}, "tg50": {"tgt": 0.5}}

_DAYS = None


def _init():
    global _DAYS
    _DAYS = load()


def _cell(key):
    e, s, sl, tg = key
    st = {"entry": e, "exit": "15:15", "legs": STRUCT[s], **STOPS[sl], **TARGETS[tg]}
    out = {}
    for d in sorted(_DAYS):
        r = run_day(_DAYS[d], st)
        if r is not None:
            out[d] = r
    return key, out


def build():
    keys = list(itertools.product(ENTRIES, STRUCT, STOPS, TARGETS))
    part = CACHE.with_suffix(".partial.pkl")  # checkpoint, so a stopped run resumes
    res = pickle.loads(part.read_bytes()) if part.exists() else {}
    todo = [k for k in keys if k not in res]
    print(f"{len(keys)} rules, {len(res)} already done", flush=True)
    with Pool(initializer=_init) as p:
        for i, (k, v) in enumerate(p.imap_unordered(_cell, todo, chunksize=4), 1):
            res[k] = v
            if i % 100 == 0 or i == len(todo):
                part.write_bytes(pickle.dumps(res))
                print(f"  {len(res)}/{len(keys)}", flush=True)
    days = load()
    return sorted(days), {d: days[d]["expiry_day"] for d in days}, res


def main():
    if CACHE.exists():
        ds, e0, res = pickle.loads(CACHE.read_bytes())
    else:
        ds, e0, res = build()
        CACHE.write_bytes(pickle.dumps((ds, e0, res)))
    from reality_check_spa import tests

    names, cols = [], []
    for k, v in res.items():
        for f in ("all", "E0", "nonE0"):
            col = [v.get(d, 0.0) if (f == "all" or (f == "E0") == e0[d]) else 0.0 for d in ds]
            if sum(1 for x in col if x) >= 20:
                names.append(k + (f,))
                cols.append(col)
    M = np.array(cols, dtype=float).T
    print(f"matrix {M.shape[0]} days x {M.shape[1]} rule x day-filter columns")
    dsa = np.array(ds)

    # per-period table: rules positive in BOTH periods, ranked by the weaker t
    a, b = (dsa >= SEARCH[0]) & (dsa <= SEARCH[1]), (dsa >= TEST[0]) & (dsa <= TEST[1])
    rows = []
    for j, nm in enumerate(names):
        traded = M[:, j] != 0
        xs_s, xs_t = M[a & traded, j], M[b & traded, j]
        if len(xs_s) < 15 or len(xs_t) < 15:
            continue
        ss, tt = stats(list(xs_s)), stats(list(xs_t))
        rows.append((min(ss[1], tt[1]), nm, ss, tt, len(xs_s), len(xs_t)))
    rows.sort(key=lambda r: -r[0])
    both = [r for r in rows if r[2][0] > 0 and r[3][0] > 0]
    print(f"\n{len(rows)} columns with >= 15 trade days in each period; {len(both)} positive in BOTH periods")
    print("top 25 by the weaker period's t (per trade day):")
    for r in rows[:25]:
        print(f"  {str(r[1]):<58} SEARCH n {r[4]:3d} ₹{r[2][0]:+6,.0f} t {r[2][1]:+4.1f} won {r[2][2]:3.0%} | "
              f"TEST n {r[5]:3d} ₹{r[3][0]:+6,.0f} t {r[3][1]:+4.1f} won {r[3][2]:3.0%} worst ₹{min(r[2][4], r[3][4]):+7,.0f}")
    print("\nbottom 5:")
    for r in rows[-5:]:
        print(f"  {str(r[1]):<58} SEARCH ₹{r[2][0]:+6,.0f} t {r[2][1]:+4.1f} | TEST ₹{r[3][0]:+6,.0f} t {r[3][1]:+4.1f}")
    # by family summaries
    for label, pos in (("structure", 1), ("stop", 2), ("entry", 0), ("target", 3), ("days", 4)):
        agg = {}
        for r in rows:
            agg.setdefault(r[1][pos], []).append(r)
        print(f"\nby {label}: share positive in both periods / median TEST ₹ per trade day")
        for k, rs in agg.items():
            print(f"  {k:<12} {sum(1 for r in rs if r[2][0] > 0 and r[3][0] > 0):4d}/{len(rs):<4d}  "
                  f"median TEST ₹{float(np.median([r[3][0] for r in rs])):+6,.0f}")

    tests(M, "ALL selling rules, whole period", names)
    tests(M[a], "SEARCH Aug 2023 - Dec 2024", names)
    tests(M[b], "TEST Jan 2025 - Jul 2026", names)


if __name__ == "__main__":
    main()
