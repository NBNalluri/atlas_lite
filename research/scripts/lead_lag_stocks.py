#!/usr/bin/env python3
"""Do heavyweight stocks (or the breadth of F&O stocks) lead NIFTY? (operator 2 Jan 2027: "run lead-lag tests"; the
cheap check before any graph neural network.)

Data: Kite 5-minute bars of 213 F&O stocks (data/kite_history/stock_5m, Oct 2023 - Nov 2026) and NIFTY 1-minute bars
(nifty_1m_long + recent) resampled to the same 5-minute buckets. Returns within the day only (the first bar of the day,
which carries the overnight gap, is neither a signal nor a target).
Questions:
  1. corr(NIFTY next-5-min return, stock's last-5-min return) for the 14 biggest NIFTY stocks, against NIFTY's own lag;
  2. breadth lead: mean return of all F&O stocks in the last bar minus NIFTY's -> NIFTY next bar;
  3. out of sample: OLS on TRAIN (Oct 2023 - Apr 2025) of NIFTY's next-bar return on [14 heavyweights' last return,
     breadth gap, NIFTY own last return]; on TEST (May 2025 - Nov 2026) trade NIFTY futures one bar in the predicted
     direction when the prediction is in the top 10% / 20% by size on TRAIN; gross and net of 0.035% a round trip
     (futures brokerage, STT, fees, a tick). Also the same at 2 and 3 bars ahead (10 / 15 minutes).
PASS: TEST net > 0 with t >= 2.
"""
from __future__ import annotations

import glob
import gzip
import json
import math
from collections import defaultdict
from statistics import mean, pstdev

import numpy as np

KH = "/Users/babunalluri/MyWork/atlas_lite/data/kite_history"
HEAVY = ["HDFCBANK", "RELIANCE", "ICICIBANK", "INFY", "BHARTIARTL", "TCS", "LT", "ITC", "AXISBANK", "SBIN",
         "KOTAKBANK", "BAJFINANCE", "HINDUNILVR", "M&M"]
COST = 0.00035
SPLIT = "2025-05-01"


def nifty_5m():
    bars = json.load(open(f"{KH}/nifty_1m_long.json"))["bars"]
    try:
        bars += [b for b in json.load(open(f"{KH}/nifty_1m_recent.json"))["bars"] if b["t"] > bars[-1]["t"]]
    except Exception:  # noqa: BLE001
        pass
    out = {}
    for b in bars:
        d, hm = b["t"][:10], b["t"][11:16]
        if d < "2023-10-01":
            continue
        m = int(hm[:2]) * 60 + int(hm[3:5])
        k = m - (m - 555) % 5
        key = f"{d} {k // 60:02d}:{k % 60:02d}"
        out[key] = b["c"]  # the bucket's last close
    return out


def stock_5m(sym):
    rows = json.load(gzip.open(f"{KH}/stock_5m/{sym}.json.gz"))
    return {r[0]: r[4] for r in rows}


def rets(closes: dict) -> dict:
    """5-min close-to-close returns within the day, keyed by the bar's start; first bar of a day excluded."""
    ks = sorted(closes)
    out = {}
    for a, b in zip(ks, ks[1:]):
        if a[:10] == b[:10] and closes[a]:
            out[b] = closes[b] / closes[a] - 1
    return out


def tstat(xs):
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0.0


def main():
    nr = rets(nifty_5m())
    files = sorted(glob.glob(f"{KH}/stock_5m/*.json.gz"))
    sr = {}
    for f in files:
        s = f.rsplit("/", 1)[1][:-8]
        try:
            sr[s] = rets(stock_5m(s))
        except Exception:  # noqa: BLE001
            continue
    keys = sorted(k for k in nr if k[11:16] <= "15:20")
    # breadth: mean stock return per bar
    breadth = {}
    for k in keys:
        xs = [r[k] for r in sr.values() if k in r]
        if len(xs) >= 100:
            breadth[k] = mean(xs)
    print(f"NIFTY 5-min returns {keys[0]} .. {keys[-1]}: {len(keys):,} bars; {len(sr)} stocks; TRAIN < {SPLIT} <= TEST\n")

    def nxt(k, h=1):
        """NIFTY return over the next h bars after bar k, same day."""
        i = pos.get(k)
        if i is None or i + h >= len(keys) or keys[i + h][:10] != k[:10]:
            return None
        return math.prod(1 + nr[keys[i + j]] for j in range(1, h + 1)) - 1

    pos = {k: i for i, k in enumerate(keys)}
    print("1. Correlation of NIFTY's next 5-min return with each series' last 5-min return (TRAIN | TEST)")
    for name, series in [("NIFTY itself", nr)] + [(h, sr[h]) for h in HEAVY if h in sr] + [("breadth (213 avg)", breadth)]:
        line = []
        for lo, hi in (("2000", SPLIT), (SPLIT, "2100")):
            xs, ys = [], []
            for k in keys:
                if lo <= k < hi and k in series:
                    y = nxt(k)
                    if y is not None:
                        xs.append(series[k])
                        ys.append(y)
            line.append(f"{np.corrcoef(xs, ys)[0, 1]:+.3f} (n {len(xs):,})")
        print(f"  {name:18s} {line[0]} | {line[1]}")
    xs, ys = [], []
    for k in keys:
        if k in breadth and k < SPLIT:
            y = nxt(k)
            if y is not None:
                xs.append(breadth[k] - nr[k])
                ys.append(y)
    print(f"\n2. Breadth gap (stocks' avg minus NIFTY, last bar) -> NIFTY next bar, TRAIN corr {np.corrcoef(xs, ys)[0, 1]:+.3f}")

    print("\n3. Out of sample: OLS on TRAIN, traded on TEST as NIFTY futures (gross and net of 0.035%)")
    for h in (1, 2, 3):
        X, Y, K = [], [], []
        for k in keys:
            if k not in breadth:
                continue
            feats = [sr[s].get(k) for s in HEAVY if s in sr]
            if any(f is None for f in feats):
                continue
            y = nxt(k, h)
            if y is None:
                continue
            X.append(feats + [breadth[k] - nr[k], nr[k], 1.0])
            Y.append(y)
            K.append(k)
        X, Y = np.array(X), np.array(Y)
        tr = np.array([k < SPLIT for k in K])
        beta, *_ = np.linalg.lstsq(X[tr], Y[tr], rcond=None)
        pred = X @ beta
        for top in (0.10, 0.20):
            cut = np.quantile(np.abs(pred[tr]), 1 - top)
            for lab, mask in (("TRAIN", tr), ("TEST", ~tr)):
                sel = mask & (np.abs(pred) >= cut)
                g = (np.sign(pred[sel]) * Y[sel]).tolist()
                net = [x - COST for x in g]
                if g:
                    print(f"  {h * 5:2d} min ahead, top {top:.0%}: {lab:5s} n {len(g):6,d} hit "
                          f"{np.mean(np.array(g) > 0):.1%} gross {mean(g) * 1e4:+5.2f} bp (t {tstat(g):+5.1f})"
                          f" net {mean(net) * 1e4:+6.2f} bp (t {tstat(net):+5.1f})")
        corr_te = np.corrcoef(pred[~tr], Y[~tr])[0, 1]
        print(f"  {h * 5:2d} min ahead: TEST corr(prediction, outcome) {corr_te:+.3f}\n")


if __name__ == "__main__":
    main()
