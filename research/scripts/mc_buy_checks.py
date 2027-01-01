#!/usr/bin/env python3
"""Robustness of mc_buy_test.py's rule (MC >= 1.2 x ask): per-expiry clustering, stale prices, drift removed."""
import json, math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
T = json.load(open(Path(__file__).resolve().parent / "mc_buy_test_trades.json"))
PER = (("2023-24", "2023", "2024"), ("2025-26", "2025", "2026"))

def clustered(xs, lab):
    by = defaultdict(float)
    for x in xs:
        by[x["e"]] += x["pnl"]
    v = list(by.values())
    if len(v) < 5:
        print(f"    {lab:44} expiries {len(v)}"); return
    t = mean(v) / (pstdev(v) / math.sqrt(len(v))) if pstdev(v) else 0
    print(f"    {lab:44} trades {len(xs):4d} expiries {len(v):3d} ₹/expiry {mean(v):+8,.0f} t {t:+5.2f} "
          f"₹/trade {mean(x['pnl'] for x in xs):+6,.0f} expiries won {sum(a > 0 for a in v) / len(v):4.0%}")

for name, a, b in PER:
    P = [x for x in T if a <= x["d"][:4] <= b]
    print(name)
    clustered([x for x in P if x["mc"] >= 1.2 * x["ask"]], "rule (vol-scaled >= 1.2), clustered by expiry")
    clustered([x for x in P if x["mc"] >= 1.2 * x["ask"] and x["age"] <= 1], "  + option traded within 1 min of entry")
    clustered([x for x in P if x["mcd"] >= 1.2 * x["ask"]], "drift removed (zero-mean returns) >= 1.2")
    clustered([x for x in P if x["mcd"] >= 1.2 * x["ask"] and x["age"] <= 1], "  drift removed + fresh price")
    clustered([x for x in P if x["mcd"] >= 1.5 * x["ask"] and x["age"] <= 1], "  drift removed + fresh, >= 1.5")
    clustered(P, "every buy (baseline), clustered")
    st = [x for x in P if x["mc"] >= 1.2 * x["ask"]]
    print(f"    rule trades with a stale price (> 1 min old): {sum(x['age'] > 1 for x in st)} of {len(st)}")
