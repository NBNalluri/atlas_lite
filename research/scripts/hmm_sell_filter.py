#!/usr/bin/env python3
"""HMM calm / wild filter for the eve-close selling books (operator 2 Jan 2027: "run HMM filter").

3-state Gaussian HMM (diagonal, EM, numpy; greeks_stack_v2.hmm_fit_filter) on daily NIFTY [log return %, log day
range %, VIX change], standardised and FITTED ON 20 May 2019 - 31 Jul 2023 only. Each later day gets the state
probabilities known BEFORE it: the previous day's filtered state moved one step (forward algorithm, no smoothing,
no look-ahead). States sorted by mean range: calm / normal / wild.
Books: the eve-close strangles on real 1-min option prices (eve_intraday.run: SENSEX and NIFTY, +-0.5%, +50% leg
stops, 1 lot, Aug 2023 - Jul 2026; every trade is out of sample for the HMM). The filter reads the state for the eve
day (the 15:25 entry day). Also: overnight gap (eve 15:25 -> expiry 09:15) size by state.
Rules judged (fixed before the run): skip when P(wild) > 0.5; skip when the most likely state is wild; trade only
when calm is the most likely. PASS: the skipped trades lose on average (t <= -2) or the kept trades' average is
higher with a smaller worst week and drawdown in both halves (Aug 2023 - Jan 2025 / Feb 2025 - Jul 2026).
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
import eve_intraday as EI  # noqa: E402

KH = "/Users/babunalluri/MyWork/atlas_lite/data/kite_history"
TRAIN = ("2019-05-20", "2023-07-31")


def hmm_fit(X, n=3, iters=150, seed=0):
    rng = np.random.default_rng(seed)
    T, D = X.shape
    mu = X[rng.choice(T, n, replace=False)]
    var = np.tile(X.var(0), (n, 1)) + 1e-6
    A = np.full((n, n), 1 / n)
    pi = np.full(n, 1 / n)

    def emis(Xs, mu, var):
        return np.exp(-0.5 * (((Xs[:, None, :] - mu[None]) ** 2) / var[None]).sum(-1)) / np.sqrt(
            (2 * np.pi * var).prod(-1))[None]

    for _ in range(iters):
        B = emis(X, mu, var) + 1e-300
        al = np.zeros((T, n))
        c = np.zeros(T)
        al[0] = pi * B[0]
        c[0] = al[0].sum()
        al[0] /= c[0]
        for t in range(1, T):
            al[t] = (al[t - 1] @ A) * B[t]
            c[t] = al[t].sum()
            al[t] /= c[t]
        be = np.ones((T, n))
        for t in range(T - 2, -1, -1):
            be[t] = (A @ (B[t + 1] * be[t + 1])) / c[t + 1]
        ga = al * be
        ga /= ga.sum(1, keepdims=True)
        xi = np.zeros((n, n))
        for t in range(T - 1):
            x = al[t][:, None] * A * (B[t + 1] * be[t + 1])[None]
            xi += x / x.sum()
        pi = ga[0]
        A = xi / xi.sum(1, keepdims=True)
        mu = (ga.T @ X) / ga.sum(0)[:, None]
        var = np.stack([(ga[:, k:k + 1] * (X - mu[k]) ** 2).sum(0) / ga[:, k].sum() for k in range(n)]) + 1e-6
    return mu, var, A, pi, lambda Xs: emis(Xs, mu, var)


def daily_features():
    bars = json.load(open(f"{KH}/nifty_1m_long.json"))["bars"]
    try:
        bars += [b for b in json.load(open(f"{KH}/nifty_1m_recent.json"))["bars"] if b["t"] > bars[-1]["t"]]
    except Exception:  # noqa: BLE001
        pass
    day = {}
    for b in bars:
        d = b["t"][:10]
        x = day.setdefault(d, {"o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"]})
        x["h"], x["l"], x["c"] = max(x["h"], b["h"]), min(x["l"], b["l"]), b["c"]
    vix = json.load(open(f"{KH}/vix_daily_long.json"))
    ds = sorted(day)
    feats = {}
    for a, b in zip(ds, ds[1:]):
        if a in vix and b in vix:
            rng = (day[b]["h"] - day[b]["l"]) / day[b]["o"] * 100
            feats[b] = [math.log(day[b]["c"] / day[a]["c"]) * 100, math.log(max(rng, 1e-3)), vix[b] - vix[a]]
    return feats


def prior_states(feats):
    keys = sorted(feats)
    X = np.array([feats[d] for d in keys])
    tr = np.array([TRAIN[0] <= d <= TRAIN[1] for d in keys])
    m, s = X[tr].mean(0), X[tr].std(0)
    Z = (X - m) / s
    mu, var, A, pi, emis = hmm_fit(Z[tr])
    order = np.argsort(mu[:, 1])  # by mean range: calm, normal, wild
    B = emis(Z) + 1e-300
    prior, f = {}, None
    for t, d in enumerate(keys):
        p = pi if f is None else f @ A
        prior[d] = p[order]
        f = p * B[t]
        f /= f.sum()
    desc = {"range_z": np.round(mu[order, 1], 2).tolist(), "ret_z": np.round(mu[order, 0], 2).tolist(),
            "vix_z": np.round(mu[order, 2], 2).tolist(), "stay": np.round(np.diag(A)[order], 3).tolist()}
    train_share = np.mean([int(np.argmax(prior[d])) for d in keys if TRAIN[0] <= d <= TRAIN[1]], axis=0)
    return prior, desc, train_share


def tstat(xs):
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0.0


def dd(seq):
    peak = cur = low = 0.0
    for v in seq:
        cur += v
        peak = max(peak, cur)
        low = min(low, cur - peak)
    return low


def main():
    feats = daily_features()
    prior, desc, _ = prior_states(feats)
    print(f"HMM fitted on {TRAIN[0]} .. {TRAIN[1]}; states calm / normal / wild: mean range z {desc['range_z']},"
          f" return z {desc['ret_z']}, VIX change z {desc['vix_z']}, chance of staying {desc['stay']}")
    for sym, lot in (("SENSEX", 20), ("NIFTY", 65)):
        res, _ = EI.run(sym, lot, 0.005, 0.5)
        idx = EI.load_index(sym)
        rows = []
        for exp in sorted(res):
            t, days = EI.load_two_days(f"{EI.H}/options_{sym}_{exp}.parquet")
            eve = days[days.index(exp) - 1]
            p = prior.get(eve)
            if p is None:
                continue
            ix, ie = idx.get(eve, {}), idx.get(exp, {})
            sp = [ix[h] for h in sorted(ix) if "15:00" <= h <= "15:25"]
            gap = (ie["09:15"] / sp[-1] - 1) if sp and "09:15" in ie else None
            rows.append((exp, res[exp], p, gap))
        print(f"\n=== {sym} eve-close strangle, 1 lot ({len(rows)} weeks with a state) ===")
        by = defaultdict(list)
        for exp, v, p, gap in rows:
            by[int(np.argmax(p))].append((v, gap))
        for k, lab in enumerate(("calm", "normal", "wild")):
            xs = [v for v, _ in by[k]]
            gs = [abs(g) for _, g in by[k] if g is not None]
            if xs:
                print(f"  most likely {lab:6s}: n {len(xs):3d} avg ₹{mean(xs):+7,.0f} t {tstat(xs):+4.1f} won "
                      f"{sum(x > 0 for x in xs) / len(xs):4.0%} worst ₹{min(xs):+8,.0f} | median overnight |gap| "
                      f"{np.median(gs) if gs else float('nan'):.2%}, > 1%: {np.mean([g > 0.01 for g in gs]) if gs else 0:.0%}")
        rules = {"all weeks": lambda p: True, "skip P(wild) > 0.5": lambda p: p[2] <= 0.5,
                 "skip when wild most likely": lambda p: int(np.argmax(p)) != 2,
                 "only when calm most likely": lambda p: int(np.argmax(p)) == 0}
        for name, keep in rules.items():
            for half, lo, hi in (("Aug23-Jan25", "2023-08", "2025-01-31"), ("Feb25-Jul26", "2025-02", "2026-12"),
                                 ("all", "2000", "2100")):
                k = [v for exp, v, p, _ in rows if lo <= exp <= hi and keep(p)]
                s = [v for exp, v, p, _ in rows if lo <= exp <= hi and not keep(p)]
                if not k:
                    continue
                print(f"  {name:28s} {half:11s}: kept n {len(k):3d} total ₹{sum(k):+9,.0f} avg ₹{mean(k):+6,.0f} "
                      f"worst ₹{min(k):+8,.0f} dd ₹{dd(k):+9,.0f}"
                      + (f" | skipped n {len(s):3d} avg ₹{mean(s):+6,.0f} t {tstat(s):+4.1f}" if s else ""))
            print()


if __name__ == "__main__":
    main()
