#!/usr/bin/env python3
"""Can a genuine NIFTY breakout be told from a false one at the moment it happens? (operator, 27 Dec 2026)

Fixed before running. 7.5 years of NIFTY 1-min (data/kite_history/nifty_1m_long.json, May 2019 - Nov 2026) + India
VIX 1-min. TRAIN May 2019 - Dec 2023, TEST Jan 2024 - Nov 2026 (looked at once).

Breakout events (first of each type and direction per day; break = a 1-min CLOSE beyond the level):
  ORB   opening range 09:15-09:44, breaks 09:45-14:30
  PDHL  previous day's high / low, breaks 09:20-14:30, only on days that opened inside the previous day's range
  BOX   60-minute box no wider than 0.35% of price, breaks 10:15-14:30
Entry at the break bar's close. GENUINE = price reaches +0.40% from entry before -0.20% (by 15:15).
Trade (index points, as futures): target +0.40%, stop -0.20%, else out at 15:15; cost 0.067% round trip (2026 STT).

Features at the break minute (all signed in the break's direction where a direction makes sense):
  tod (minutes since 09:15), level width (OR / box / prev-day range) / ATR14, gap, move from open, returns 5/15/30 min,
  break bar range / mean 1-min range of the last 30, close beyond the level, touches of the level in the last 60 min,
  day range so far / ATR14, 30-min realised range / ATR14, VIX, VIX change since open, VIX / its 20-day mean,
  previous day's return, close vs 20-day average, distance to the next round 100 beyond, weekday, event type.
Tests: (1) each feature's quintiles: genuine rate and trade points in TRAIN and TEST; (2) logistic regression fitted
on TRAIN, AUC on TEST, and trading only the TEST breakouts the model ranks in its top 20% / 30% / 50%.
Usage: data/nubra/venv/bin/python research/scripts/breakout_genuine.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRAIN_END, TEST_START = "2023-12-31", "2024-01-01"
TGT, STP, COST = 0.0040, 0.0020, 0.00067
import sys as _sys  # optional: target% stop% on the command line (robustness runs), e.g. 0.3 0.15
if len(_sys.argv) == 3:
    TGT, STP = float(_sys.argv[1]) / 100, float(_sys.argv[2]) / 100
FEATS = ["tod", "width_atr", "gap", "from_open", "r5", "r15", "r30", "bar_rel", "beyond", "touches", "dayrange_atr",
         "rv30_atr", "vix", "vix_chg", "vix_rel", "prev_ret", "vs_ma20", "round_dist", "weekday", "type_orb", "type_pdhl"]


def load(name):
    bars = json.loads((ROOT / "data/kite_history" / name).read_text())["bars"]
    days = defaultdict(list)
    for b in bars:
        d, t = b["t"][:10], b["t"][11:16]
        if "09:15" <= t <= "15:29":
            days[d].append((t, b["o"], b["h"], b["l"], b["c"]))
    return days


def outcome(seq, k, entry, sign):
    """From bar k+1 on: +1 target first, -1 stop first, else 0; and trade points (as a fraction of entry)."""
    tgt, stp = entry * (1 + sign * TGT), entry * (1 - sign * STP)
    for t, o, h, lo, c in seq[k + 1:]:
        if t > "15:15":
            break
        hit_stop = (lo <= stp) if sign > 0 else (h >= stp)
        hit_tgt = (h >= tgt) if sign > 0 else (lo <= tgt)
        if hit_stop:  # stop first if both in one bar (conservative)
            return 0, -STP - COST
        if hit_tgt:
            return 1, TGT - COST
        last = c
    else:
        last = seq[-1][4]
    last = [b for b in seq if b[0] <= "15:15"][-1][4]
    return 0, sign * (last - entry) / entry - COST


def build():
    nifty, vix = load("nifty_1m_long.json"), load("vix_1m_long.json")
    dl = sorted(nifty)
    daily = {d: (nifty[d][0][1], max(b[2] for b in nifty[d]), min(b[3] for b in nifty[d]), nifty[d][-1][4]) for d in dl}
    vclose = {d: vix[d][-1][4] for d in vix}
    rows = []
    for i, d in enumerate(dl):
        if i < 21:
            continue
        seq = nifty[d]
        if len(seq) < 300:
            continue
        prev = [daily[x] for x in dl[i - 20:i]]
        pc, ph, pl = daily[dl[i - 1]][3], daily[dl[i - 1]][1], daily[dl[i - 1]][2]
        trs = [max(prev[j][1], prev[j - 1][3]) - min(prev[j][2], prev[j - 1][3]) for j in range(6, 20)]
        atr = float(np.mean(trs))
        ma20 = float(np.mean([p[3] for p in prev]))
        prev_ret = (pc - daily[dl[i - 2]][3]) / daily[dl[i - 2]][3]
        op = seq[0][1]
        vseq = {b[0]: b[4] for b in vix.get(d, [])}
        v0 = vix[d][0][1] if d in vix else np.nan
        v20 = np.mean([vclose[x] for x in dl[i - 20:i] if x in vclose]) if d in vix else np.nan
        hi_l, lo_l = [b[2] for b in seq], [b[3] for b in seq]
        cl = [b[4] for b in seq]
        T = [b[0] for b in seq]
        rng1 = [h - lo for h, lo in zip(hi_l, lo_l)]
        orh, orl = max(hi_l[:30]), min(lo_l[:30])
        done = set()

        def add(kind, k, level, sign, width):
            if (kind, sign) in done:
                return
            done.add((kind, sign))
            e = cl[k]
            sgn = lambda x: sign * x  # noqa: E731
            r = lambda n: sgn((cl[k] - cl[k - n]) / cl[k - n]) if k >= n else 0.0  # noqa: E731
            lvl_touch = sum(1 for j in range(max(0, k - 60), k)
                            if (abs(hi_l[j] - level) if sign > 0 else abs(lo_l[j] - level)) <= level * 0.0005)
            nxt = (np.floor(e / 100) + 1) * 100 if sign > 0 else np.ceil(e / 100) * 100 - 100
            vt = vseq.get(T[k], np.nan)
            g, pts = outcome(seq, k, e, sign)
            rows.append({
                "day": d, "kind": kind, "sign": sign, "t": T[k], "genuine": g, "pts": pts,
                "tod": k, "width_atr": width / atr, "gap": sgn((op - pc) / pc), "from_open": sgn((e - op) / op),
                "r5": r(5), "r15": r(15), "r30": r(30),
                "bar_rel": rng1[k] / (np.mean(rng1[max(0, k - 30):k]) + 1e-9), "beyond": sgn(e - level) / e,
                "touches": lvl_touch, "dayrange_atr": (max(hi_l[:k + 1]) - min(lo_l[:k + 1])) / atr,
                "rv30_atr": (max(hi_l[max(0, k - 30):k + 1]) - min(lo_l[max(0, k - 30):k + 1])) / atr,
                "vix": vt, "vix_chg": vt - v0, "vix_rel": vt / v20 if v20 else np.nan,
                "prev_ret": sgn(prev_ret), "vs_ma20": sgn((pc - ma20) / ma20), "round_dist": abs(nxt - e) / e,
                "weekday": int(np.datetime64(d).astype("datetime64[D]").view("int64") + 3) % 7,
                "type_orb": int(kind == "ORB"), "type_pdhl": int(kind == "PDHL")})

        opened_inside = pl <= op <= ph
        for k in range(1, len(seq)):
            t = T[k]
            if t > "14:30":
                break
            if t >= "09:45":
                if cl[k] > orh:
                    add("ORB", k, orh, +1, orh - orl)
                if cl[k] < orl:
                    add("ORB", k, orl, -1, orh - orl)
            if t >= "09:20" and opened_inside:
                if cl[k] > ph and cl[k - 1] <= ph:
                    add("PDHL", k, ph, +1, ph - pl)
                if cl[k] < pl and cl[k - 1] >= pl:
                    add("PDHL", k, pl, -1, ph - pl)
            if t >= "10:15" and k >= 60:
                bh, bl = max(hi_l[k - 60:k]), min(lo_l[k - 60:k])
                if (bh - bl) / cl[k] <= 0.0035:
                    if cl[k] > bh:
                        add("BOX", k, bh, +1, bh - bl)
                    if cl[k] < bl:
                        add("BOX", k, bl, -1, bh - bl)
    return rows


def auc(y, s):
    o = np.argsort(s)
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def logit_fit(X, y, l2=1.0, it=50):
    w = np.zeros(X.shape[1])
    for _ in range(it):  # Newton
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * np.r_[0, w[1:]]
        Hm = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        w -= np.linalg.solve(Hm, g)
    return w


def tstat(x):
    x = np.asarray(x)
    return x.mean() / (x.std() / np.sqrt(len(x))) if len(x) > 1 and x.std() > 0 else 0.0


def main():
    rows = build()
    tr = [r for r in rows if r["day"] <= TRAIN_END]
    te = [r for r in rows if r["day"] >= TEST_START]
    nifty_pts = 25000  # rupee scale: 1 lot of 65 at NIFTY 25,000

    def line(rs):
        if not rs:
            return "n 0"
        p = np.array([r["pts"] for r in rs])
        return (f"n {len(rs):5d}  genuine {np.mean([r['genuine'] for r in rs]):5.1%}  avg {p.mean() * 1e4:+6.1f} bp "
                f"(Rs {p.mean() * nifty_pts * 65:+6,.0f}/lot)  t {tstat(p):+5.1f}")

    print(f"events: {len(rows)} (train {len(tr)}, test {len(te)}); genuine = +{TGT:.2%} before -{STP:.2%}, cost {COST:.3%}")
    for kind in ("ORB", "PDHL", "BOX", None):
        a = [r for r in tr if kind in (None, r["kind"])]
        b = [r for r in te if kind in (None, r["kind"])]
        print(f"  {kind or 'ALL':5s} TRAIN {line(a)}\n        TEST  {line(b)}")
    print("\n(1) each feature by TRAIN quintile: genuine rate / avg trade bp, TRAIN | TEST; 'same' = top vs bottom "
          "quintile genuine rate ordered the same way in both (buckets with >= 30 events)")
    for f in FEATS:
        xs = np.array([r[f] for r in tr], float)
        ok = np.isfinite(xs)
        if f.startswith("type_") or f == "weekday":
            cuts = None
        else:
            cuts = np.nanquantile(xs[ok], [0.2, 0.4, 0.6, 0.8])

        def bucket(v):
            if cuts is None:
                return int(v)
            return int(np.searchsorted(cuts, v)) if np.isfinite(v) else -1
        out = []
        for part in (tr, te):
            g = defaultdict(list)
            for r in part:
                g[bucket(r[f])].append(r)
            out.append({k: (np.mean([r["genuine"] for r in v]), np.mean([r["pts"] for r in v]) * 1e4, len(v)) for k, v in g.items() if k >= 0})
        keys = sorted(k for k in set(out[0]) & set(out[1]) if out[0][k][2] >= 30 and out[1][k][2] >= 30)
        same = ""
        if len(keys) >= 2:
            lo_k, hi_k = keys[0], keys[-1]
            d0 = out[0][hi_k][0] - out[0][lo_k][0]
            d1 = out[1][hi_k][0] - out[1][lo_k][0]
            same = "same" if d0 * d1 > 0 else "FLIPS"
        print(f"  {f:12s} {same:5s} " + "  ".join(
            f"q{k}:{out[0].get(k, (0, 0, 0))[0]:.0%}/{out[0].get(k, (0, 0, 0))[1]:+.0f}|{out[1].get(k, (0, 0, 0))[0]:.0%}/{out[1].get(k, (0, 0, 0))[1]:+.0f}"
            for k in keys))

    X_tr = np.array([[r[f] for f in FEATS] for r in tr], float)
    X_te = np.array([[r[f] for f in FEATS] for r in te], float)
    med = np.nanmedian(X_tr, axis=0)
    X_tr = np.where(np.isfinite(X_tr), X_tr, med)
    X_te = np.where(np.isfinite(X_te), X_te, med)
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-12
    Z_tr, Z_te = np.c_[np.ones(len(X_tr)), (X_tr - mu) / sd], np.c_[np.ones(len(X_te)), (X_te - mu) / sd]
    y_tr, y_te = np.array([r["genuine"] for r in tr]), np.array([r["genuine"] for r in te])
    w = logit_fit(Z_tr, y_tr, l2=5.0)
    s_tr, s_te = Z_tr @ w, Z_te @ w
    print(f"\n(2) logistic regression ({len(FEATS)} features, L2): AUC TRAIN {auc(y_tr, s_tr):.3f}  TEST {auc(y_te, s_te):.3f}")
    print("    weights (standardised): " + ", ".join(f"{f} {x:+.2f}" for f, x in sorted(zip(FEATS, w[1:]), key=lambda z: -abs(z[1]))[:10]))
    for q in (0.2, 0.3, 0.5):
        thr = np.quantile(s_tr, 1 - q)
        pick_tr = [r for r, s in zip(tr, s_tr) if s >= thr]
        pick_te = [r for r, s in zip(te, s_te) if s >= thr]
        print(f"    top {q:.0%} by TRAIN threshold: TRAIN {line(pick_tr)}\n                                 TEST  {line(pick_te)}")
    # per year, TEST top 30%
    thr = np.quantile(s_tr, 0.7)
    yrs = defaultdict(list)
    for r, s in zip(te, s_te):
        if s >= thr:
            yrs[r["day"][:4]].append(r)
    print("    TEST top 30% by year: " + "; ".join(f"{y} {line(v)}" for y, v in sorted(yrs.items())))


if __name__ == "__main__":
    main()
