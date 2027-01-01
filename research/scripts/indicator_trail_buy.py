#!/usr/bin/env python3
"""Direction from standard indicators, ATM option buy, fixed or TRAILING stop (operator 1 Jan 2027: "use more trusted
indicators or strategies to find the right direction .. use trailing SL if required").

Real 1-min NIFTY option prices (HF), Jul 2023 - Jul 2026, nearest weekly expiry, ATM (nearest 50). Indicators on
NIFTY 5-minute bars built from 1-minute index bars (the index has no volume, so no VWAP / OBV). A signal at a 5-min
close (09:30-14:30) buys the ATM CE (up) or PE (down) at the next minute's open + 0.5; one trade at a time.
Signals (each fires on the change, not while it holds):
  ST     Supertrend(10, 3) flips
  MACD   MACD(12, 26, 9) histogram crosses zero
  RSI    RSI(14) crosses above 60 / below 40
  ADX    ADX(14) crosses above 25, side from +DI vs -DI
  EMA    EMA9 crosses EMA21
  ORB    first 5-min close beyond the 09:15-09:30 range (once a side a day)
  PDHL   first 5-min close beyond the previous day's high / low (once a side a day)
  VOTE   4+ of 5 agree (ST direction, MACD hist sign, RSI > 55 / < 45, EMA9 vs EMA21, close vs day open), newly so
Exits on the option's 1-min bars (stop checked on the bar's low BEFORE the peak is raised by its high: pessimistic):
  fixed S / T;  trailing: initial stop S, after +A points the stop trails G below the highest high, no target;
  trailing target: initial stop S, target +A; when the target is reached the trade stays in, the stop moves to
  target - G and the next target is +A higher (and so on); out on the stop or at 15:14;
  reversal: out when the signal's own indicator flips back (stop S as a floor). Square-off 15:14. Sold at price - 0.5.
1 lot 65, Kite charges. PASS bar: positive with t >= 3 in both 2023-24 and 2025-26.
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
from buy_research_kit import HM, LOT, kite_nfo_charges, load, mins  # noqa: E402

SLIP = 0.5
SQ = mins("15:14")
EXITS = ([("fix", s, t, 0) for s, t in ((10, 20), (10, 40), (15, 30), (20, 40), (20, 60))]
         + [("trail", s, a, g) for s in (10, 20) for a in (10, 20) for g in (5, 10, 15)]
         + [("rev", s, 0, 0) for s in (15, 30)]
         + [("ttgt", s, t, g) for s, t, g in ((10, 10, 5), (10, 20, 10), (15, 15, 5), (15, 20, 10), (20, 20, 10),
                                              (20, 30, 15))])
SIGNALS = ("ST", "MACD", "RSI", "ADX", "EMA", "ORB", "PDHL", "VOTE", "V8_4", "V8_5", "V8_6")


def bars5(idx):
    ms = sorted(idx)
    out = []
    for m0 in range(mins("09:15"), mins("15:30"), 5):
        xs = [idx[HM[m]] for m in range(m0, m0 + 5) if HM[m] in idx]
        if xs:
            out.append((m0 + 4, xs[0][0], max(x[1] for x in xs), min(x[2] for x in xs), xs[-1][3]))
    return out


def ema_series(vals, n):
    k, e, out = 2 / (n + 1), None, []
    for v in vals:
        e = v if e is None else e + (v - e) * k
        out.append(e)
    return out


def indicators(b):
    """Per 5-min bar: dict of indicator states. b = list of (end_min, o, h, l, c) for the day (history prepended)."""
    c = [x[4] for x in b]
    h = [x[2] for x in b]
    lo = [x[3] for x in b]
    n = len(b)
    tr = [h[0] - lo[0]] + [max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1])) for i in range(1, n)]
    # Wilder ATR(10) for Supertrend, (14) for ADX
    def wilder(x, p):
        out, a = [], None
        for i, v in enumerate(x):
            a = v if a is None else a + (v - a) / p
            out.append(a)
        return out
    atr10 = wilder(tr, 10)
    st_dir, fu, fl = [1] * n, [0.0] * n, [0.0] * n
    for i in range(n):
        mid = (h[i] + lo[i]) / 2
        bu, bl = mid + 3 * atr10[i], mid - 3 * atr10[i]
        if i == 0:
            fu[i], fl[i] = bu, bl
            continue
        fu[i] = bu if (bu < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = bl if (bl > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        st_dir[i] = 1 if c[i] > fu[i - 1] else -1 if c[i] < fl[i - 1] else st_dir[i - 1]
    e12, e26 = ema_series(c, 12), ema_series(c, 26)
    macd = [a - b_ for a, b_ in zip(e12, e26)]
    sig = ema_series(macd, 9)
    hist = [a - b_ for a, b_ in zip(macd, sig)]
    up = [0] + [max(0, c[i] - c[i - 1]) for i in range(1, n)]
    dn = [0] + [max(0, c[i - 1] - c[i]) for i in range(1, n)]
    au, ad = wilder(up, 14), wilder(dn, 14)
    rsi = [100 - 100 / (1 + (u / d)) if d else 100 for u, d in zip(au, ad)]
    pdm = [0] + [max(0, h[i] - h[i - 1]) if (h[i] - h[i - 1]) > (lo[i - 1] - lo[i]) else 0 for i in range(1, n)]
    mdm = [0] + [max(0, lo[i - 1] - lo[i]) if (lo[i - 1] - lo[i]) > (h[i] - h[i - 1]) else 0 for i in range(1, n)]
    a14, p14, m14 = wilder(tr, 14), wilder(pdm, 14), wilder(mdm, 14)
    pdi = [100 * p / a if a else 0 for p, a in zip(p14, a14)]
    mdi = [100 * m / a if a else 0 for m, a in zip(m14, a14)]
    dx = [100 * abs(p - m) / (p + m) if (p + m) else 0 for p, m in zip(pdi, mdi)]
    adx = wilder(dx, 14)
    e9, e21 = ema_series(c, 9), ema_series(c, 21)
    return [dict(st=st_dir[i], hist=hist[i], rsi=rsi[i], adx=adx[i], di=1 if pdi[i] > mdi[i] else -1,
                 ema=1 if e9[i] > e21[i] else -1, c=c[i]) for i in range(n)]


def day_signals(D, days, i):
    """List of (minute, side, signal name) for day i, indicators warmed up on the previous day's 5-min bars."""
    d = days[i]
    prev = D[days[i - 1]]
    b_prev, b_day = bars5(prev["idx"]), bars5(D[d]["idx"])
    if len(b_day) < 20 or len(b_prev) < 20:
        return []
    allb = b_prev + b_day
    ind = indicators(allb)
    k0 = len(b_prev)
    pdh, pdl = max(x[2] for x in b_prev), min(x[3] for x in b_prev)
    day_open = b_day[0][1]
    orh = max(x[2] for x in b_day[:3])
    orl = min(x[3] for x in b_day[:3])
    out, fired = [], set()
    prev_vote = 0
    prev8 = {4: 0, 5: 0, 6: 0}
    for j in range(k0 + 3, len(allb)):
        m = allb[j][0]
        x, y = ind[j], ind[j - 1]
        cl = x["c"]
        v = sum([x["st"], 1 if x["hist"] > 0 else -1, 1 if x["rsi"] > 55 else -1 if x["rsi"] < 45 else 0, x["ema"],
                 1 if cl > day_open else -1])
        vote = 1 if v >= 3 else -1 if v <= -3 else 0  # 4 of 5 agree -> sum >= 3
        if mins("09:30") <= m <= mins("14:30"):
            if x["st"] != y["st"]:
                out.append((m, x["st"], "ST"))
            if (x["hist"] > 0) != (y["hist"] > 0):
                out.append((m, 1 if x["hist"] > 0 else -1, "MACD"))
            if x["rsi"] > 60 >= y["rsi"]:
                out.append((m, 1, "RSI"))
            if x["rsi"] < 40 <= y["rsi"]:
                out.append((m, -1, "RSI"))
            if x["adx"] > 25 >= y["adx"]:
                out.append((m, x["di"], "ADX"))
            if x["ema"] != y["ema"]:
                out.append((m, x["ema"], "EMA"))
            if cl > orh and "ORBu" not in fired:
                fired.add("ORBu")
                out.append((m, 1, "ORB"))
            if cl < orl and "ORBd" not in fired:
                fired.add("ORBd")
                out.append((m, -1, "ORB"))
            if cl > pdh and "PDu" not in fired:
                fired.add("PDu")
                out.append((m, 1, "PDHL"))
            if cl < pdl and "PDd" not in fired:
                fired.add("PDd")
                out.append((m, -1, "PDHL"))
            if vote and vote != prev_vote:
                out.append((m, vote, "VOTE"))
        prev_vote = vote
        # VOTE of all 8 (the paper book's rule): ST, MACD, RSI, EMA, side of the open, ADX (DI side when ADX > 20),
        # opening range (after 09:30), previous day's high / low; each +1 / -1 / 0
        orb = (1 if cl > orh else -1 if cl < orl else 0) if m >= mins("09:29") else 0
        v8 = v + (x["di"] if x["adx"] > 20 else 0) + orb + (1 if cl > pdh else -1 if cl < pdl else 0)
        for thr in (4, 5, 6):
            s8 = 1 if v8 >= thr else -1 if v8 <= -thr else 0
            if mins("09:30") <= m <= mins("14:30") and s8 and s8 != prev8[thr]:
                out.append((m, s8, f"V8_{thr}"))
            prev8[thr] = s8
    return out, {allb[j][0]: ind[j] for j in range(k0, len(allb))}


def sell_px(p):
    return max(0.05, p - SLIP)


def run_exit(leg, m0, ex, side, name, ind_by_min):
    b = leg.get(HM[m0])
    if not b or b[0] < 5:
        return None
    e = b[0]
    kind, S, A, G = ex
    stop = e - S
    peak = e
    tgt_t = e + A
    out = None
    for m in range(m0, SQ + 1):
        x = leg.get(HM[m])
        if not x:
            continue
        o, h, lo, c = (float(v) for v in x[:4])
        if lo <= stop:
            out = min(o, stop) if m > m0 else stop
            break
        if kind == "fix" and h >= e + A:
            out = max(o, e + A) if m > m0 else e + A
            break
        if kind == "ttgt":  # trailing target: each time the target is reached, lock the stop G below it, move it up
            while h >= tgt_t:
                stop = max(stop, tgt_t - G)
                tgt_t += A
        if kind == "trail":
            peak = max(peak, h)
            if peak >= e + A:
                stop = max(stop, peak - G)
        if kind == "rev" and (m - mins("09:15")) % 5 == 4 and m in ind_by_min:
            st = ind_by_min[m]
            flip = {"ST": st["st"], "EMA": st["ema"], "MACD": 1 if st["hist"] > 0 else -1,
                    "ADX": st["di"], "RSI": 1 if st["rsi"] > 50 else -1}.get(name, st["st"])
            if flip != side:
                out = c
                break
        out = c
    if out is None:
        return None
    buy, sell = e + SLIP, sell_px(out)
    return (sell - buy) * LOT - kite_nfo_charges([(buy, LOT, "buy"), (sell, LOT, "sell")])["total"], m


def tstat(xs):
    if len(xs) < 2 or not pstdev(xs):
        return 0.0
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs)))


def main():
    D = load()
    days = sorted(D)
    res = defaultdict(lambda: defaultdict(list))
    for i in range(1, len(days)):
        d = days[i]
        r = day_signals(D, days, i)
        if not r:
            continue
        sigs, ind_by_min = r
        per = "2023-24" if d < "2025-01-01" else "2025-26"
        for name in SIGNALS:
            mine = [s for s in sigs if s[2] == name]
            for ex in EXITS:
                free = 0
                for m, side, _ in mine:
                    if m < free:
                        continue
                    day = D[d]
                    s = day["idx"].get(HM[m])
                    if not s:
                        continue
                    K = round(s[3] / 50) * 50
                    leg = day["opt"].get((K, "CE" if side > 0 else "PE"))
                    if not leg:
                        continue
                    rr = run_exit(leg, m + 1, ex, side, name, ind_by_min)
                    if rr:
                        res[(name, ex)][per].append(rr[0])
                        free = rr[1] + 1
    nd = len(days)
    rows = []
    for k, v in res.items():
        a, b = v["2023-24"], v["2025-26"]
        if a and b:
            rows.append((k, len(a), mean(a), tstat(a), len(b), mean(b), tstat(b)))
    print(f"{nd} days {days[0]} .. {days[-1]}; {len(rows)} cells ({len(SIGNALS)} signals x {len(EXITS)} exits); 1 lot {LOT}\n")
    print(f"positive in 2023-24: {sum(r[2] > 0 for r in rows)}, in 2025-26: {sum(r[5] > 0 for r in rows)}, "
          f"both: {sum(r[2] > 0 and r[5] > 0 for r in rows)}, PASS (t >= 3 both): "
          f"{sum(r[3] >= 3 and r[6] >= 3 for r in rows)}\n")

    def show(r):
        (name, ex), n1, m1, t1, n2, m2, t2 = r
        kind, S, A, G = ex
        lab = (f"fixed -{S}/+{A}" if kind == "fix" else f"trail -{S}, after +{A} trail {G}" if kind == "trail"
               else f"trail target -{S}, +{A} steps lock {G}" if kind == "ttgt" else f"reversal, floor -{S}")
        return (f"  {name:5s} {lab:26s} | 2023-24 n {n1:5d} ₹{m1:+6.0f} t {t1:+5.1f} | 2025-26 n {n2:5d} ₹{m2:+6.0f}"
                f" t {t2:+5.1f}")
    print("Ranked by 2023-24 t (top 15), with 2025-26:")
    for r in sorted(rows, key=lambda r: -r[3])[:15]:
        print(show(r))
    print("\nPositive in both, by the weaker t:")
    for r in sorted([r for r in rows if r[2] > 0 and r[5] > 0], key=lambda r: -min(r[3], r[6]))[:15]:
        print(show(r))
    print("\nThe 8-indicator vote (the paper book's entry), trailing exits, by the weaker-period t:")
    for r in sorted([r for r in rows if r[0][0].startswith("V8_") and r[0][1][0] in ("trail", "ttgt")],
                    key=lambda r: -min(r[3], r[6]))[:12]:
        print(show(r))
    print("\nBest exit per signal (by weaker-period t):")
    for name in SIGNALS:
        cand = [r for r in rows if r[0][0] == name]
        if cand:
            print(show(max(cand, key=lambda r: min(r[3], r[6]))))


if __name__ == "__main__":
    main()
