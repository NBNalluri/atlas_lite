#!/usr/bin/env python3
"""Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) for the two selling books that passed t >= 3, before any live
money (operator 17 Dec 2026: "yes, run the deflated sharpe check").

NIFTY expiry-eve strangle +-1% (the paper book expiry_eve_strangle_1pct): weekly P&L from sell_stress.py's model —
NSE daily O/H/L/C per option Apr 2019 - Nov 2026, sell at the eve open - 1 pt, per-leg stop at 2x the sale price
(stops on the day high = pessimistic order; overnight gaps through the stop filled at the expiry-day open), else the
expiry-day close + 1 pt, Kite charges, 1 lot. Shown at 'as backtested' fills and 'stressed' fills (stops 20% worse,
sales 3% cheaper). Trial spread: 6 distances x 5 stops on the same weeks.

SENSEX eve-close strangle +-0.5%, stop +50% (paper book sensex_eve_close_strangle): weekly P&L on real 1-minute option
prices (eve_intraday.py), Aug 2023 - Jul 2026. Trial spread: 6 distances x 3 stops on the same weeks.

Trial count N is uncertain, so DSR is shown at N = grid size, ~150 (the whole selling search: families A-G, head-to-head,
stress) and ~1,000 (all selling + buying research). DSR >= 0.95 = the literature's bar.
"""
from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path
from statistics import NormalDist, mean, pstdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sell_stress as SS  # noqa: E402

N01 = NormalDist()
GAMMA = 0.5772156649


def moments(x):
    m, s = mean(x), pstdev(x)
    return m / s, mean(((v - m) / s) ** 3 for v in x), mean(((v - m) / s) ** 4 for v in x)


def exp_max_sr(var_sr, n):
    return math.sqrt(var_sr) * ((1 - GAMMA) * N01.inv_cdf(1 - 1 / n) + GAMMA * N01.inv_cdf(1 - 1 / (n * math.e)))


def dsr(sr, sk, ku, T, sr0):
    return N01.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2))


def report(name, x, cell_srs, grid_n):
    T = len(x)
    sr, sk, ku = moments(x)
    var_sr = pstdev(cell_srs) ** 2
    print(f"\n{name}: {T} weeks, avg ₹{mean(x):+,.0f}, weekly Sharpe {sr:.3f}, t {sr * math.sqrt(T):.2f}, "
          f"skew {sk:+.2f}, kurtosis {ku:.1f}, worst week ₹{min(x):,.0f}")
    print(f"  {len(cell_srs)} grid cells: Sharpe mean {mean(cell_srs):.3f}, sd {math.sqrt(var_sr):.3f}, "
          f"cells with Sharpe > 0: {sum(1 for s in cell_srs if s > 0)}")
    print(f"  Probabilistic Sharpe (single trial): {dsr(sr, sk, ku, T, 0.0):.3f}")
    for n in (grid_n, 150, 1000):
        sr0 = exp_max_sr(var_sr, n)
        print(f"  N {n:5}: best-of-N Sharpe by luck {sr0:.3f} | DSR {dsr(sr, sk, ku, T, sr0):.3f}")
    # half-split check: does the edge hold in both halves
    h = T // 2
    for lab, part in (("first half", x[:h]), ("second half", x[h:])):
        s, _, _ = moments(part)
        print(f"  {lab}: {len(part)} weeks avg ₹{mean(part):+,.0f} t {s * math.sqrt(len(part)):.2f}")


def eve_series(opt, day, dist, stop, worse, rich):
    sessions = sorted(d for d in opt if opt[d])
    out = []
    for e in sorted({opt[d][0][0] for d in sessions}):
        if e not in opt or not opt[e] or opt[e][0][0] != e or e not in day:
            continue
        i = sessions.index(e)
        if i == 0:
            continue
        p = sessions[i - 1]
        if not opt[p] or opt[p][0][0] != e or p not in day:
            continue
        L_e, L_p = SS.legs_of(opt[e]), SS.legs_of(opt[p])
        F = day[p]["o"]
        ks = sorted({k for (k, t) in L_p})
        if not ks:
            continue
        kc = min(ks, key=lambda k: abs(k - F * (1 + dist)))
        kp = min(ks, key=lambda k: abs(k - F * (1 - dist)))
        for k_, t_ in ((kc, "CE"), (kp, "PE")):
            if (k_, t_) in L_p and (k_, t_) not in L_e:
                iv = (lambda x, k_=k_: max(0.05, x - k_)) if t_ == "CE" else (lambda x, k_=k_: max(0.05, k_ - x))
                hi = iv(day[e]["h"]) if t_ == "CE" else iv(day[e]["l"])
                L_e[(k_, t_)] = {"o": iv(day[e]["o"]), "h": hi, "l": 0.05, "c": iv(day[e]["c"])}
        if all(key in L_p and key in L_e for key in ((kc, "CE"), (kp, "PE"))):
            spec = [(L_p[(kc, "CE")]["o"], [L_p[(kc, "CE")], L_e[(kc, "CE")]]),
                    (L_p[(kp, "PE")]["o"], [L_p[(kp, "PE")], L_e[(kp, "PE")]])]
            out.append((e, SS.trade(spec, stop, worse, rich)[0]))
    return out


def main():
    opt, day, _ = SS.load()
    dists, stops = (0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02), (0.5, 0.75, 1.0, 1.5, 99.0)
    for worse, rich, lab in ((0.0, 0.0, "as backtested"), (0.2, 0.03, "stressed fills")):
        cells = {}
        for d, s in itertools.product(dists, stops):
            cells[(d, s)] = [v for _, v in eve_series(opt, day, d, s, worse, rich)]
        srs = [moments(v)[0] for v in cells.values() if len(v) > 20]
        report(f"NIFTY eve ±1% strangle, stop +100%, {lab} (Apr 2019 - Nov 2026)", cells[(0.01, 1.0)], srs, len(srs))

    import eve_intraday as EI
    cells = {}
    for d, s in itertools.product((0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015), (0.5, 1.0, None)):
        res, _ = EI.run("SENSEX", 20, d, s)
        cells[(d, s)] = [res[e] for e in sorted(res)]
    srs = [moments(v)[0] for v in cells.values() if len(v) > 20]
    report("SENSEX eve-close ±0.5% strangle, stop +50%, real 1-min (Aug 2023 - Jul 2026)", cells[(0.005, 0.5)],
           srs, len(srs))
    print("\nBar: DSR >= 0.95 (Bailey & Lopez de Prado); t >= 3 (Harvey, Liu & Zhu).")


if __name__ == "__main__":
    main()
