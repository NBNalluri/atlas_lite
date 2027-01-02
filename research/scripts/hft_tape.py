#!/usr/bin/env python3
"""HFT-style signals on our own order-book tape (operator 18 Dec 2026: "try some other possibilities and try to find
edge on this only how HFT does").

Data: data/recordings/depth-*.jsonl.gz — Kite 5-level depth snapshots (~1-2 a second per contract) for NIFTY ATM-1..ATM+1
CE / PE and the NIFTY future, 5 Oct - 17 Dec 2026 (61 days). Only NIFTY ATM CE / PE and the future are used, 09:20-15:10.
All fills at the real bid / ask of the snapshot AFTER a 1-second delay (our real latency: quotes ~0.3-0.8 s late -
the exchange stamp is whole seconds, see quote_age_tape.py - plus order time), Kite charges, 1 lot (65). Signals sampled every 5 s.

What HFT firms earn from, and what we can test with this tape:
  A  Order-book imbalance (OBI): (bid qty - ask qty) / (bid qty + ask qty) over 5 levels, on the option and on the future.
  B  Lead-lag: the future moved in the last 2 s but the option's mid has not caught up (residual = option mid change -
     0.5 x future change for CE, + for PE). HFTs earn this in microseconds; we see it ~1 s late.
  C  Passive bracket (market making, the operator's +T / -S idea in ticks): post a buy at the bid; filled only if the
     ask later comes down to our price (someone sells into us — conservative); then a sell at entry + T, filled only if
     the bid later rises above it; stop when the bid falls to entry - S (sold at the bid); 120 s time-out at the bid.
For A and B: each signal's deciles -> average mid move over 5 / 10 / 30 / 60 s (does it predict at all, before costs?)
and the taker result for the top / bottom 5% (buy CE on a strong up signal, PE on a strong down signal; enter at the ask
1 s later, exit at the bid H s later). First 30 days = search, last 31 = test.
"""
from __future__ import annotations

import bisect
import glob
import gzip
import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT))
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

CACHE = Path("/private/tmp/claude-501/-Users-babunalluri-MyWork-atlas-lite/58a269aa-2c0e-497e-96a7-ef5877dc6a61/"
             "scratchpad/hft_tape.pkl")
LOT, DELAY, HS = 65, 1000, (5, 10, 30, 60)


def extract():
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    days = {}
    for f in sorted(glob.glob(str(ROOT / "data/recordings/depth-*.jsonl.gz"))):
        d = Path(f).name[6:16]
        rows = defaultdict(list)  # symbol -> [(t_ms, bid, ask, bq5, aq5, spot)]
        with gzip.open(f, "rt") as fh:
            for line in fh:
                if '"NFO:NIFTY' not in line:
                    continue
                e = json.loads(line)
                leg = e.get("leg")
                if leg not in ("+0CE", "+0PE", "fut"):
                    continue
                hm = e["ts"][11:19]
                if not ("09:20:00" <= hm <= "15:10:00"):
                    continue
                b, a = e.get("bid"), e.get("ask")
                if not b or not a or a <= b or a > b * 1.2:
                    continue
                bq = sum(q for p, q in (e.get("buy") or []) if p)
                aq = sum(q for p, q in (e.get("sell") or []) if p)
                key = "FUT" if leg == "fut" else e["symbol"]
                rows[key].append((e["ts_ms"], b, a, bq, aq, e.get("spot")))
        atm = defaultdict(list)  # time-ordered (t_ms, CE symbol, PE symbol) from the +0 legs
        if rows:
            days[d] = dict(rows)
            print(f"  {d}: {sum(len(v) for v in rows.values()):,} snapshots, {len(rows)} contracts", flush=True)
    CACHE.write_bytes(pickle.dumps(days))
    return days


class Series:
    def __init__(self, rows):
        rows.sort()
        self.t = [r[0] for r in rows]
        self.r = rows

    def at(self, t):
        i = bisect.bisect_right(self.t, t) - 1
        return self.r[i] if i >= 0 and t - self.t[i] < 3000 else None


def charges(buy, sell):
    return kite_nfo_charges([(buy, LOT, "buy"), (sell, LOT, "sell")])["total"]


def tstat(xs):
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 2 and pstdev(xs) else 0.0


def samples(days):
    """Per 5-s sample: signals and outcomes for the ATM CE and PE of that moment."""
    out = []
    for d in sorted(days):
        S = {k: Series(v) for k, v in days[d].items()}
        fut = S.get("FUT")  # recorded from ~1 Dec only
        opts = [k for k in S if k != "FUT"]
        spot_rows = sorted((r[0], 0, 0, 0, 0, r[5]) for k in opts for r in days[d][k] if r[5])
        idx = Series(spot_rows)  # NIFTY index price carried on every option snapshot = the 'lead' price
        t0 = min(S[k].t[0] for k in opts)
        t1 = max(S[k].t[-1] for k in opts) - 61_000 - DELAY
        for t in range(t0 + 3000, t1, 5000):
            i_now, i_2 = idx.at(t), idx.at(t - 2000)
            if not i_now or not i_2:
                continue
            spot = i_now[5]
            f_now = fut.at(t) if fut else None
            k = round(spot / 50) * 50
            ce = next((s for s in opts if s.endswith(f"{k}CE")), None)
            pe = next((s for s in opts if s.endswith(f"{k}PE")), None)
            if not ce or not pe:
                continue
            row = {"d": d, "t": t}
            fmid, fmid2 = i_now[5], i_2[5]
            row["obi_fut"] = ((f_now[3] - f_now[4]) / (f_now[3] + f_now[4])
                              if f_now and f_now[3] + f_now[4] else None)
            ok = True
            for side, sym, sgn in (("CE", ce, 1), ("PE", pe, -1)):
                s = S[sym]
                q, q2 = s.at(t), s.at(t - 2000)
                if not q or not q2:
                    ok = False
                    break
                mid, mid2 = (q[1] + q[2]) / 2, (q2[1] + q2[2]) / 2
                row[f"obi_{side}"] = (q[3] - q[4]) / (q[3] + q[4]) if q[3] + q[4] else 0.0
                row[f"lag_{side}"] = sgn * 0.5 * (fmid - fmid2) - (mid - mid2)  # > 0: option behind the future
                e = s.at(t + DELAY)
                if not e:
                    ok = False
                    break
                row[f"spr_{side}"] = q[2] - q[1]
                for H in HS:
                    x = s.at(t + DELAY + H * 1000)
                    if not x:
                        ok = False
                        break
                    row[f"mid_{side}_{H}"] = (x[1] + x[2]) / 2 - mid
                    row[f"take_{side}_{H}"] = (x[1] - e[2]) * LOT - charges(e[2], x[1])
            if ok:
                row["fmove"] = fmid - fmid2
                out.append(row)
    return out


def deciles(rows, key, side):
    xs = sorted((r for r in rows if r[key] is not None), key=lambda r: r[key])
    n = len(xs)
    cells = []
    for q in range(10):
        part = xs[q * n // 10:(q + 1) * n // 10]
        cells.append(" ".join(f"{mean(r[f'mid_{side}_{H}'] for r in part):+.2f}" for H in (5, 30)))
    return cells


def main():
    days = extract()
    names = sorted(days)
    print(f"{len(names)} days {names[0]} .. {names[-1]}")
    rows = samples(days)
    split = names[len(names) // 2 - 1]
    srch = [r for r in rows if r["d"] <= split]
    test = [r for r in rows if r["d"] > split]
    print(f"{len(rows):,} samples (every 5 s); search ≤ {split}: {len(srch):,}, test: {len(test):,}")
    print(f"median ATM spread CE {sorted(r['spr_CE'] for r in rows)[len(rows) // 2]:.2f} pts; "
          f"cost of a round trip at the median ≈ spread + ~1 pt charges\n")

    print("== Does a signal predict the option's MID (before any cost)? mid change in pts at +5 s / +30 s, by decile "
          "(low -> high), all days")
    for key, side in (("obi_CE", "CE"), ("obi_PE", "PE"), ("obi_fut", "CE"), ("obi_fut", "PE"),
                      ("lag_CE", "CE"), ("lag_PE", "PE")):
        print(f"  {key:8} -> {side}: " + " | ".join(deciles(rows, key, side)))

    print("\n== Taker trades on the strongest 5% (enter at the ask 1 s later, exit at the bid H s later), ₹ a trade")
    for key in ("obi_opt", "obi_fut", "lag"):
        for per, data in (("search", srch), ("test", test)):
            def sig(r, side):
                return r["obi_fut"] if key == "obi_fut" else r[f"{'obi' if key == 'obi_opt' else 'lag'}_{side}"]
            for side in ("CE", "PE"):
                if key == "obi_fut":  # futures depth exists in December only: split those days in half
                    fd = sorted({r["d"] for r in rows if r["obi_fut"] is not None})
                    mid_d = fd[len(fd) // 2 - 1]
                    base = [r for r in rows if r["obi_fut"] is not None and r["d"] <= mid_d]
                    data = [r for r in rows if r["obi_fut"] is not None and
                            ((r["d"] <= mid_d) == (per == "search"))]
                else:
                    base = srch
                vals = sorted(sig(r, side) for r in base)
                cut = vals[int(len(vals) * 0.95)] if key != "obi_fut" or side == "CE" else vals[int(len(vals) * 0.05)]
                if key == "obi_fut" and side == "PE":
                    pick = [r for r in data if sig(r, side) <= cut]
                else:
                    pick = [r for r in data if sig(r, side) >= cut]
                res = " | ".join(f"{H:2d}s ₹{mean(r[f'take_{side}_{H}'] for r in pick):+5.0f} "
                                 f"(mid {mean(r[f'mid_{side}_{H}'] for r in pick):+.2f})" for H in HS)
                print(f"  {key:7} {side} {per:6} n {len(pick):5}: {res}")

    print("\n== Passive bracket (market making with +T / -S in option points), ATM CE and PE, every 30 s")
    for T, Sx in ((0.1, 0.3), (0.2, 0.3), (0.3, 0.5), (0.5, 0.5), (0.5, 1.0), (1.0, 1.0), (2.0, 1.0), (5.0, 2.0)):
        res = {"search": [], "test": []}
        fills = tries = 0
        for d in names:
            S = {k: Series(v) for k, v in days[d].items() if k != "FUT"}
            per = "search" if d <= split else "test"
            for sym, s in S.items():
                tt = s.t
                for t in range(tt[0] + 1000, tt[-1] - 200_000, 30_000):
                    q = s.at(t)
                    if not q:
                        continue
                    tries += 1
                    px = q[1]  # our buy at the current bid, live after DELAY
                    i = bisect.bisect_left(tt, t + DELAY)
                    filled = None
                    while i < len(tt) and tt[i] <= t + 10_000:
                        if s.r[i][2] <= px:  # the ask came down to our price: a seller crossed into us
                            filled = tt[i]
                            break
                        i += 1
                    if filled is None:
                        continue
                    fills += 1
                    out = None
                    j = bisect.bisect_left(tt, filled + DELAY)
                    while j < len(tt) and tt[j] <= filled + 120_000:
                        b = s.r[j][1]
                        if b > px + T:  # a buyer paid above our offer: we were filled at px + T
                            out = px + T
                            break
                        if b <= px - Sx:
                            out = b
                            break
                        j += 1
                    if out is None:
                        x = s.at(filled + 120_000)
                        out = x[1] if x else px
                    res[per].append((out - px) * LOT - charges(px, out))
        print(f"  +{T:<4} / -{Sx:<4}: filled {fills / max(1, tries):4.0%} | " + " | ".join(
            f"{p} n {len(v):5} ₹{mean(v):+5.0f} t {tstat(v):+5.1f} won {sum(1 for x in v if x > 0) / len(v):.0%}"
            for p, v in res.items() if v))


if __name__ == "__main__":
    main()
