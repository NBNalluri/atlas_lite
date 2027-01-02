#!/usr/bin/env python3
"""XGBoost stock ranking, monthly (operator 2 Jan 2027: "run XGBoost stock ranking test"). Run with ../AI-trader/.venv.

Data: NSE cash bhavcopy EQ / BE, Jan 2015 - 6 Nov 2026 (data/nse_cm_bhav, survivorship-free: delisted stocks are
in it). Stocks keyed by ISIN. Daily return = close / prev_close - 1 (NSE's previous close is adjusted for splits and
bonuses on the ex-date); no dividends. A stock that stops trading earns 0 after its last day.
Each month-end: universe = top 200 by average daily turnover over the last 60 sessions (and >= 200 sessions of
history). Features from prices and turnover only (no fundamentals), each ranked 0-1 across the month's universe:
returns 5d / 1m / 3m / 6m / 12m / 12-1m, volatility 20d / 60d, worst and best day in 1m, distance to the 52-week high,
beta to the universe (120d), log turnover, turnover 20d vs 120d, up-day share in 60d.
Target: the next month's return (21 sessions), ranked across the universe.
Model: XGBoost regressor, walk-forward: refit each January on all months before it whose target month has ended
(36+ months of training), predict the 12 months of that year. Out of sample Jan 2019 - Oct 2026. Baselines on the
same universe: ridge on the same ranks, 12-1 momentum alone, equal-weight 200.
Portfolios: top 30 by score, equal weight, monthly, 0.2% a side on the traded weight. Reported: CAGR, Sharpe,
max drawdown, monthly rank IC (Spearman) with t, top-minus-bottom decile spread; 2019-22 / 2023-26.
PASS: XGBoost beats equal-weight and 12-1 momentum net of cost in both halves, with IC t >= 2 in each.
"""
from __future__ import annotations

import glob
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

D = Path("/Users/babunalluri/MyWork/atlas_lite/data/nse_cm_bhav")
CACHE = D.parent / "nse_cm_panel.pkl"
TOP, N_HOLD, COST = 200, 30, 0.002
FEATS = ["r5", "r21", "r63", "r126", "r252", "r12_1", "vol20", "vol60", "min21", "max21", "dist52", "beta120",
         "lturn", "turn_ratio", "upshare60"]


def panel():
    if CACHE.exists():
        return pd.read_pickle(CACHE)
    ret, turn, close = {}, {}, {}
    for f in sorted(glob.glob(str(D / "*.pkl"))):
        day = pd.Timestamp(Path(f).stem)
        rows = pickle.load(open(f, "rb"))
        r, t, c = {}, {}, {}
        for sym, isin, series, cl, pc, to in rows:
            if series not in ("EQ", "BE") or not cl or not pc:
                continue
            r[isin], t[isin], c[isin] = cl / pc - 1, to, cl
        ret[day], turn[day], close[day] = r, t, c
    R = pd.DataFrame(ret).T.sort_index()
    T = pd.DataFrame(turn).T.sort_index()
    C = pd.DataFrame(close).T.sort_index()
    R = R.clip(-0.5, 1.0)  # bad prints
    out = {"R": R, "T": T, "C": C}
    pd.to_pickle(out, CACHE)
    return out


def features(R, T, i, isins):
    """Features for stocks `isins` at day index i (using data up to and including day i)."""
    w = R.iloc[max(0, i - 251): i + 1][isins]
    lg = np.log1p(w.fillna(0))
    cum = lambda n: np.expm1(lg.iloc[-n:].sum())  # noqa: E731
    f = pd.DataFrame(index=isins)
    f["r5"], f["r21"], f["r63"], f["r126"], f["r252"] = cum(5), cum(21), cum(63), cum(126), cum(252)
    f["r12_1"] = np.expm1(lg.iloc[:-21].sum())
    f["vol20"], f["vol60"] = w.iloc[-20:].std(), w.iloc[-60:].std()
    f["min21"], f["max21"] = w.iloc[-21:].min(), w.iloc[-21:].max()
    px = np.exp(lg.cumsum())
    f["dist52"] = px.iloc[-1] / px.max() - 1
    mkt = w.iloc[-120:].mean(axis=1)
    f["beta120"] = w.iloc[-120:].apply(lambda s: s.cov(mkt)) / mkt.var()
    tt = T.iloc[max(0, i - 119): i + 1][isins]
    f["lturn"] = np.log(tt.iloc[-60:].mean() + 1)
    f["turn_ratio"] = tt.iloc[-20:].mean() / (tt.mean() + 1)
    f["upshare60"] = (w.iloc[-60:] > 0).mean()
    return f.rank(pct=True)


def main():
    P = panel()
    R, T = P["R"], P["T"]
    days = R.index
    # month-end indices
    me = [i for i in range(len(days) - 1) if days[i].month != days[i + 1].month]
    rows = []
    for k, i in enumerate(me):
        if i < 260 or i + 21 >= len(days):
            continue
        hist = R.iloc[i - 199: i + 1].notna().sum()
        turn60 = T.iloc[i - 59: i + 1].mean()
        ok = turn60[(hist >= 200) & R.iloc[i].notna()].nlargest(TOP).index
        fw = np.expm1(np.log1p(R.iloc[i + 1: i + 22][ok].fillna(0)).sum())  # next 21 sessions, 0 after delisting
        f = features(R, T, i, ok)
        f["fwd"] = fw
        f["target"] = fw.rank(pct=True)
        f["date"] = days[i]
        rows.append(f)
    df = pd.concat(rows)
    df.index.name = "isin"
    df = df.reset_index()
    months = sorted(df["date"].unique())
    print(f"{len(months)} month-ends {pd.Timestamp(months[0]).date()} .. {pd.Timestamp(months[-1]).date()},"
          f" {len(df):,} stock-months, top {TOP} by turnover")
    preds = []
    for year in range(2019, 2027):
        test = df[df["date"].dt.year == year]
        if test.empty:
            continue
        cutoff = test["date"].min() - pd.Timedelta(days=35)  # target months fully ended before the test year
        train = df[df["date"] <= cutoff]
        m = xgb.XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=50, random_state=0, n_jobs=4)
        m.fit(train[FEATS], train["target"])
        Xtr = np.c_[train[FEATS].values, np.ones(len(train))]
        beta = np.linalg.solve(Xtr.T @ Xtr + 10 * np.eye(Xtr.shape[1]), Xtr.T @ train["target"].values)
        t = test.copy()
        t["xgb"] = m.predict(t[FEATS])
        t["ridge"] = np.c_[t[FEATS].values, np.ones(len(t))] @ beta
        t["mom"] = t["r12_1"]
        preds.append(t)
    te = pd.concat(preds)

    def port(score):
        rets, ics, spreads, prev = [], [], [], set()
        for d, g in te.groupby("date"):
            if score == "ew":
                hold = set(g["isin"])
                ic = np.nan
            else:
                hold = set(g.nlargest(N_HOLD, score)["isin"])
                ic = g[score].rank().corr(g["fwd"].rank())
                q = g[score].quantile([0.1, 0.9])
                spreads.append(g[g[score] >= q[0.9]]["fwd"].mean() - g[g[score] <= q[0.1]]["fwd"].mean())
            gross = g[g["isin"].isin(hold)]["fwd"].mean()
            traded = 1.0 if not prev else len(hold - prev) / len(hold)
            rets.append((d, gross - 2 * COST * traded if score != "ew" else gross - 2 * COST * 0.1))
            ics.append(ic)
            prev = hold
        s = pd.Series(dict(rets)).sort_index()
        return s, pd.Series(ics, index=s.index), spreads

    def stats(s):
        if s.empty:
            return "—"
        cagr = (1 + s).prod() ** (12 / len(s)) - 1
        sh = s.mean() / s.std() * math.sqrt(12) if s.std() else 0
        eq = (1 + s).cumprod()
        dd = (eq / eq.cummax() - 1).min()
        return f"CAGR {cagr:+6.1%} Sharpe {sh:4.2f} maxDD {dd:6.1%}"

    print("\nOut of sample Jan 2019 - Oct 2026, top 30 equal weight, monthly, 0.2% a side (equal-weight 200: ~10% turnover)")
    res = {}
    for name in ("xgb", "ridge", "mom", "ew"):
        s, ic, spr = port(name)
        res[name] = s
        line = [f"{name:6s}"]
        for lo, hi in (("2019", "2022-12-31"), ("2023", "2026-12-31"), ("2019", "2026-12-31")):
            ss = s[(s.index >= lo) & (s.index <= hi)]
            ii = ic[(ic.index >= lo) & (ic.index <= hi)].dropna()
            ict = f" IC {ii.mean():+.3f} (t {ii.mean() / ii.std() * math.sqrt(len(ii)):+.1f})" if len(ii) > 2 else ""
            line.append(f"{lo[:4]}-{hi[:4]}: {stats(ss)}{ict}")
        print("  " + "\n         ".join(line))
        if spr:
            print(f"         top-minus-bottom decile, a month: {np.mean(spr):+.2%} (t {np.mean(spr) / np.std(spr) * math.sqrt(len(spr)):+.1f})")
    for lo, hi in (("2019", "2022-12-31"), ("2023", "2026-12-31")):
        a = (res["xgb"] - res["ew"])[lambda x: (x.index >= lo) & (x.index <= hi)]
        b = (res["xgb"] - res["mom"])[lambda x: (x.index >= lo) & (x.index <= hi)]
        print(f"  xgb minus ew {lo[:4]}-{hi[:4]}: {a.mean():+.2%} a month (t {a.mean() / a.std() * math.sqrt(len(a)):+.1f});"
              f" minus 12-1 momentum {b.mean():+.2%} (t {b.mean() / b.std() * math.sqrt(len(b)):+.1f})")
    m = xgb.XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=50, random_state=0, n_jobs=4).fit(df[FEATS], df["target"])
    imp = sorted(zip(FEATS, m.feature_importances_), key=lambda x: -x[1])
    print("\nFeature importance (model on all months): " + ", ".join(f"{k} {v:.2f}" for k, v in imp[:8]))


if __name__ == "__main__":
    main()
