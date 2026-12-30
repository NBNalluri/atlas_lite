#!/usr/bin/env python3
"""Arb paper books (live 23-29 Dec 2026): can the winning trades be picked in advance? (operator, 30 Dec)

Inputs (copied from the server's data/): paper_arb_eq.jsonl, paper_arb_box.jsonl, nubra/boxpaper/eq-<day>.jsonl and
box-<day>.jsonl (every signal with re-reads at +0.1 / 0.5 / 1 / 2 s).
STOCKS: each ledger trade joined to its signal. Features known BEFORE the 1 s fill: est net, gap, NSE-BSE quote time
difference, shares offered vs the trade size, price, group, time, side, how many times the stock already fired today,
and the gap re-read 0.1 s and 0.5 s after the signal (a "wait and confirm" rule).
BOXES: every signal; outcome = its net re-read at +1 s (what the 1 s paper fill gets, after charges). Features: net
seen, spread of the legs' exchange times, feed age, lots offered, box width, kind, chain, time, re-reads at 0.1 / 0.5 s.
Each feature: winners' share and average P&L by bucket, on the first days (23-24 Dec) and the later days (28-29 Dec).
Then the rules found on 23-24 Dec are applied to 28-29 Dec once.
Usage: python3 research/scripts/arb_books_filter.py <folder holding the copied data/ files>
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

D = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
EARLY, LATE = ("2026-12-23", "2026-12-24"), ("2026-12-28", "2026-12-29")


def jl(p):
    return [json.loads(x) for x in open(p)] if Path(p).exists() else []


def show(name, rows, key, cuts, val="pnl"):
    """Buckets of `key` (cut points): n, winners %, average P&L, early | late days."""
    out = []
    for lab, days in (("23-24", EARLY), ("28-29", LATE)):
        part = [r for r in rows if r["day"] in days and r.get(key) is not None]
        b = defaultdict(list)
        for r in part:
            v = r[key]
            if isinstance(v, str) or cuts is None:
                b[v].append(r[val])
            else:
                i = sum(v > c for c in cuts)
                b[i].append(r[val])
        out.append(b)
    keys = sorted(set(out[0]) | set(out[1]), key=str)

    def cell(b, k):
        x = b.get(k, [])
        return f"{len(x):4d} {sum(v > 0 for v in x) / len(x):4.0%} {mean(x):+7.0f}" if x else "   -            "
    lab = (lambda k: f"<= {cuts[0]}" if k == 0 else (f"> {cuts[-1]}" if k == len(cuts) else f"{cuts[k - 1]}-{cuts[k]}")) \
        if cuts else (lambda k: str(k))
    print(f"  {name}")
    for k in keys:
        print(f"    {lab(k):>16s} | {cell(out[0], k)} | {cell(out[1], k)}")


def stocks():
    led = jl(D / "paper_arb_eq.jsonl")
    sig = {}
    for day in EARLY + LATE:
        for s in jl(D / f"nubra/boxpaper/eq-{day}.jsonl"):
            sig[(day, s["symbol"], s["side"], s["t"])] = s
    trades, opened = [], {}
    fired = defaultdict(int)
    for r in led:
        sym, _, side = r["symbol"].partition(" ")
        if r["event"] == "open":
            m = re.search(r"signal (\d\d:\d\d:\d\d\.\d+)", r["reason"])
            s = sig.get((r["day"], sym, side, m.group(1))) if m else None
            fired[(r["day"], sym)] += 1
            opened[(r["day"], r["symbol"])] = (r, s, fired[(r["day"], sym)])
        elif r["event"] == "close":
            o = opened.pop((r["day"], r["symbol"]), None)
            if not o or not o[1]:
                continue
            op, s, nth = o
            qty = s["qty"]
            off = [x for x in (s.get("offered") or []) if x is not None]
            ga = s.get("gap_after", {})
            trades.append({
                "day": r["day"], "pnl": r["pnl"], "est": s["est_net"], "gap": s["gap"], "price": s["buy"],
                "ms": s.get("nse_bse_ms"), "offered_x": (min(off) / qty) if off and qty else None,
                "group": s["group"], "hour": s["t"][:2], "side": "buy NSE" if side.startswith("buy NSE") else "buy BSE",
                "nth": min(nth, 4), "g01": ga.get("0.1"), "g05": ga.get("0.5"),
                "g05_keep": (ga.get("0.5") / s["gap"]) if ga.get("0.5") is not None and s["gap"] else None,
                "thr500": s["est_net"] >= 500, "entry": op["entry"]})
    print(f"\n===== STOCKS: {len(trades)} trades joined to their signals "
          f"(23-24: {sum(t['day'] in EARLY for t in trades)}, 28-29: {sum(t['day'] in LATE for t in trades)})")
    print("  columns: n, winners, avg Rs a trade  |  23-24 Dec  |  28-29 Dec")
    show("est net at the signal (Rs)", trades, "est", [300, 500, 800, 1500])
    show("NSE-BSE quote time difference (ms)", trades, "ms", [100, 300, 1000, 3000])
    show("shares offered / trade size (smaller side)", trades, "offered_x", [0.25, 1, 3, 10])
    show("gap re-read 0.5 s later / gap at signal", trades, "g05_keep", [0, 0.5, 0.9, 1.0])
    show("gap re-read 0.1 s later (Rs a share)", trades, "g01", [0, 0.2, 0.5, 1])
    show("share price (Rs)", trades, "price", [100, 300, 1000, 3000])
    show("group", trades, "group", None)
    show("hour", trades, "hour", None)
    show("side", trades, "side", None)
    show("n-th signal of the stock that day (4 = 4+)", trades, "nth", None)
    return trades


def boxes():
    rows = []
    for day in EARLY + LATE:
        for s in jl(D / f"nubra/boxpaper/box-{day}.jsonl"):
            a = s.get("after", {})
            if a.get("1.0") is None:
                continue
            rows.append({"day": day, "pnl": a["1.0"], "net0": s["net0"], "spread": s.get("spread_ms"), "age": s.get("age_ms"),
                         "lots": min(s.get("lots") or 0, 5), "width": (s["k2"] - s["k1"]) if s.get("k2") else 0,
                         "kind": s["kind"], "chain": s["chain"].split()[0], "min": s["t"][:4] + "0",
                         "a01": a.get("0.1"), "a05": a.get("0.5"), "thr500": s["net0"] >= 500})
    rows = [r for r in rows if r["thr500"]]  # the live rule since 23 Dec 09:55
    print(f"\n===== BOXES: {len(rows)} signals >= Rs 500 with a 1 s re-read (outcome = net 1 s later, Rs a lot)")
    print("  columns: n, still positive at 1 s, avg Rs  |  23-24 Dec  |  28-29 Dec")
    show("net seen (Rs a lot)", rows, "net0", [600, 800, 1200, 2000])
    show("spread of the legs' exchange times (ms)", rows, "spread", [100, 300, 700, 1000])
    show("feed age at the signal (ms)", rows, "age", [50, 100, 300, 1000])
    show("net re-read 0.5 s later (Rs)", rows, "a05", [0, 100, 300, 500])
    show("lots offered at the worst leg (5 = 5+)", rows, "lots", None)
    show("box width (pts)", rows, "width", [100, 300, 600, 1000])
    show("chain", rows, "chain", None)
    show("time (10-min block)", rows, "min", None)
    return rows


def rule_test(trades, boxes_):
    print("\n===== RULES chosen on 23-24 Dec, applied once to 28-29 Dec")

    def res(rs, f, lab):
        for nm, days in (("23-24", EARLY), ("28-29", LATE)):
            x = [r["pnl"] for r in rs if r["day"] in days and f(r)]
            allx = [r["pnl"] for r in rs if r["day"] in days]
            s = f"n {len(x):4d}/{len(allx):4d}  won {sum(v > 0 for v in x) / len(x):4.0%}  total {sum(x):+10,.0f}  avg {mean(x):+6.0f}" if x else "n 0"
            print(f"  {lab:58s} {nm}: {s}")
    res(trades, lambda r: True, "stocks: every trade")
    res(trades, lambda r: r["g05_keep"] is not None and r["g05_keep"] >= 0.9, "stocks: gap still >= 90% of itself 0.5 s later")
    res(trades, lambda r: r["ms"] is not None and r["ms"] <= 300, "stocks: NSE and BSE quotes within 300 ms")
    res(trades, lambda r: r["ms"] is not None and r["ms"] <= 300 and r["g05_keep"] is not None and r["g05_keep"] >= 0.9,
        "stocks: both")
    res(trades, lambda r: r["nth"] == 1, "stocks: first signal of the stock that day only")
    res(boxes_, lambda r: True, "boxes: every Rs 500+ signal")
    res(boxes_, lambda r: r["a05"] is not None and r["a05"] >= 500, "boxes: still >= Rs 500 0.5 s later")
    res(boxes_, lambda r: r["spread"] is not None and r["spread"] <= 300, "boxes: legs' exchange times within 300 ms")


if __name__ == "__main__":
    t = stocks()
    b = boxes()
    rule_test(t, b)
