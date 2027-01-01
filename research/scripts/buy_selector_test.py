#!/usr/bin/env python3
"""Selector over the BUYING books (operator 1 Jan 2027: "each book is winning at some situation .. can we have a book
which can identify that situation and trade that setup at that time?" -> "I am asking about buying books").

Buying books replayed on REAL 1-min NIFTY option prices (HF data, Jul 2023 - Jul 2026, nearest weekly expiry;
optchart_kit fills: entry at the next minute's open + 0.5, stops on 1-min lows with 5% slippage, exits - 0.5,
square-off 15:14, broker charges, 1 lot 65):
  LSTR   long ATM straddle 09:16 -> 13:00 (the long straddle book)
  ORB    first 1-min close beyond the 09:15-09:44 range (09:45-14:30) -> ATM CE / PE, -25% / +50%, else 15:14
  ST1M   Supertrend(7, 3) 1-min stop-and-reverse: each flip 09:20-15:00 buys ATM in its direction, out at the next flip
  DARVAS 11:45-14:00, day move >= 0.3%: break of the previous 15-min bar's high (low) with the trend -> ATM, out on a
         Supertrend(10, 3) 1-min flip or 15:14
  GAP    opening gap >= 0.3% -> ATM in the gap's direction at 09:20, -25% / +50%, else 15:14
  AFT    13:00, day move >= 0.5% -> ATM in that direction, -30% / +60%, else 15:14
(The model vote, LLM and size + colour books cannot be replayed: their models / prompts only run live.)
Selector exactly as selector_test.py (conditions known before the open; S1 best single condition, S2 with TRAIN t >= 2,
S3 best pair), learned on TRAIN Jul 2023 - Dec 2024, judged once on TEST Jan 2025 - Jul 2026.
Bar: the selector book must make money on TEST, with t >= 2, and beat 'no trading' (buying every day loses).
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv = sys.argv[:1]
import optchart_kit as K  # noqa: E402
import selector_test as ST  # noqa: E402

ST.TRAIN_END = TRAIN_END = "2024-12-31"
M = K.mins


def supertrend(day, n, mult):
    """Direction (+1 / -1) per minute index (from OPEN) on the index's 1-min bars; None before it is defined."""
    out, atr, prev_c, up, dn, d = [], None, None, None, None, None
    for x in day.idx:
        if not x:
            out.append(None)
            continue
        _, o, h, lo, c, _ = x
        tr = h - lo if prev_c is None else max(h - lo, abs(h - prev_c), abs(lo - prev_c))
        atr = tr if atr is None else (atr * (n - 1) + tr) / n
        mid = (h + lo) / 2
        bu, bd = mid + mult * atr, mid - mult * atr
        up = bu if up is None or bu < up or (prev_c is not None and prev_c > up) else up
        dn = bd if dn is None or bd > dn or (prev_c is not None and prev_c < dn) else dn
        d = (1 if c > up else -1 if c < dn else (d or 1))
        out.append(d)
        prev_c = c
    return out


def cand(day, m, up):
    a = day.atm(m)
    return {"m": m, "side": "CE" if up else "PE", "K": a} if a else None


def sig_lstr(day):
    a = day.atm(M("09:16"))
    return [{"m": M("09:16"), "side": "CE", "K": a}] if a else []


def sig_orb(day):
    hi = max(x[2] for x in day.idx[:30] if x)
    lo = min(x[3] for x in day.idx[:30] if x)
    for m in range(M("09:45"), M("14:30")):
        x = day.ib(m)
        if x and (x[4] > hi or x[4] < lo):
            c = cand(day, m, x[4] > hi)
            return [c] if c else []
    return []


def flips(day, n, mult):
    s = supertrend(day, n, mult)
    return [(K.OPEN + i, s[i]) for i in range(1, len(s)) if s[i] is not None and s[i - 1] is not None and s[i] != s[i - 1]]


def x_until():
    def f(st, m, ob, ib):
        return ob[4] if m >= st["xm"] else None
    return f


def sig_st(day):
    fl = [(m, s) for m, s in flips(day, 7, 3) if M("09:20") <= m <= M("15:00")]
    out = []
    for j, (m, s) in enumerate(fl):
        c = cand(day, m, s > 0)
        if c:
            c["xm"] = fl[j + 1][0] if j + 1 < len(fl) else K.SQ
            out.append(c)
    return out


def sig_darvas(day):
    fl = flips(day, 10, 3)
    o = day.ib(K.OPEN)[1] if day.ib(K.OPEN) else None
    if not o:
        return []
    for m in range(M("11:45"), M("14:00")):
        x = day.ib(m)
        if not x:
            continue
        move = (x[4] - o) / o
        b0 = (m - K.OPEN) // 15 * 15 + K.OPEN - 15  # previous completed 15-min bar
        bars = [day.ib(j) for j in range(b0, b0 + 15) if day.ib(j)]
        if not bars:
            continue
        bh, bl = max(b[2] for b in bars), min(b[3] for b in bars)
        up = move >= 0.003 and x[4] > bh
        dn = move <= -0.003 and x[4] < bl
        if up or dn:
            c = cand(day, m, up)
            if c:
                c["xm"] = next((fm for fm, s in fl if fm > m and (s < 0) == up), K.SQ)
                return [c]
    return []


def sig_gap(day):
    pc, x = getattr(day, "pclose", None), day.ib(K.OPEN)
    if not pc or not x:
        return []
    g = (x[1] - pc) / pc
    if abs(g) < 0.003:
        return []
    c = cand(day, M("09:20"), g > 0)
    return [c] if c else []


def sig_aft(day):
    o, x = day.ib(K.OPEN), day.ib(M("13:00"))
    if not o or not x:
        return []
    mv = (x[4] - o[1]) / o[1]
    if abs(mv) < 0.005:
        return []
    c = cand(day, M("13:00"), mv > 0)
    return [c] if c else []


BOOKS = {
    "LSTR": K.Spec("LSTR", sig_lstr, K.x_hold(10 ** 6), win=("09:15", "09:20"), maxn=1, sq=M("13:00"), straddle=True),
    "ORB": K.Spec("ORB", sig_orb, K.x_pct(sl=0.25, tgt=0.5), win=("09:45", "14:31"), maxn=1),
    "ST1M": K.Spec("ST1M", sig_st, x_until(), win=("09:20", "15:01"), maxn=30),
    "DARVAS": K.Spec("DARVAS", sig_darvas, x_until(), win=("11:45", "14:01"), maxn=1),
    "GAP": K.Spec("GAP", sig_gap, K.x_pct(sl=0.25, tgt=0.5), win=("09:20", "09:22"), maxn=1),
    "AFT": K.Spec("AFT", sig_aft, K.x_pct(sl=0.3, tgt=0.6), win=("13:00", "13:02"), maxn=1),
}


def main():
    import gamma_flip_test as GF
    import sell_stress as SS
    days = K.build_days()
    for a, b in zip(days, days[1:]):
        last = [x for x in a.idx if x]
        b.pclose = last[-1][4] if last else None
    pnl = defaultdict(dict)
    for name, spec in BOOKS.items():
        for day in days:
            try:
                res = K.schedule(day, spec.signals(day), spec)
            except (TypeError, ValueError, IndexError):
                continue
            if res:
                pnl[name][day.d] = sum(r[1] for r in res)
    R, _ = GF.readings()
    opt, dayd, vix = SS.load()
    sess = sorted(d for d in dayd if d in opt and opt[d])
    F = ST.features(dayd, vix, sess, opt, {d: r["share"] for d, r in R.items()})
    feats = ["vix", "vix_chg5", "gap", "prev_rng", "vs_ma20", "ret5", "rv_vix", "gamma", "to_exp", "weekday"]
    print("Buying books, real 1-min option prices (₹ a day traded, 1 lot):")
    for b in BOOKS:
        for lab, lo, hi in (("TRAIN", "0", TRAIN_END), ("TEST", "2025", "9")):
            x = [v for d, v in pnl[b].items() if lo <= d <= hi and d in F]
            if x:
                print(f"  {b:6} {lab:5} days {len(x):4d} avg ₹{mean(x):+7,.0f} t {ST.tstat(x):+5.2f} "
                      f"won {sum(v > 0 for v in x) / len(x):4.0%}")
    test = lambda b: {d: v for d, v in pnl[b].items() if d > TRAIN_END and d in F}  # noqa: E731
    print("\nTEST (Jan 2025 - Jul 2026), summed by week")
    allb = defaultdict(float)
    for b in BOOKS:
        for d, v in test(b).items():
            allb[d] += v
    ST.report("ALL buying books always", allb)
    for name, pair, strict in (("S1 best single condition", False, False), ("S2 single, TRAIN t >= 2", False, True),
                               ("S3 best pair of conditions", True, False)):
        print(f"\n{name}")
        sel = defaultdict(float)
        for b in BOOKS:
            prof, key, ok, *fs = ST.learn(b, pnl[b], F, feats, pair, strict)
            if key is None:
                print(f"    {b}: no profitable situation on TRAIN -> never traded")
                continue
            picked = {d: v for d, v in test(b).items() if key(d) in ok}
            tr_all = sum(v for d, v in pnl[b].items() if d <= TRAIN_END and d in F)
            print(f"    {b}: condition {fs[0]}, cells {sorted(ok)}; TRAIN ₹{prof:+,.0f} (always ₹{tr_all:+,.0f}); "
                  f"TEST traded {len(picked)} of {len(test(b))} days: ₹{sum(picked.values()):+,.0f} "
                  f"(always ₹{sum(test(b).values()):+,.0f})")
            for d, v in picked.items():
                sel[d] += v
        ST.report(f"{name}: selector book", sel)


if __name__ == "__main__":
    main()
