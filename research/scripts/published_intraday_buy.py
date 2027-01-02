#!/usr/bin/env python3
"""Published intraday trend rules as NIFTY option BUYING (operator 2 Jan 2027: "go through all world best content on
scalping / option buying to find an edge"). Rules were fixed before the run, from a literature search:

  R1 noise-area breakout (Zarattini, Aziz, Barbon 2024-25, SPY): sigma(t) = mean over the last 14 days of
     |index(t) / open - 1| at the same minute. Upper = max(open, prev close) x (1 + sigma), Lower = min(...) x (1 - sigma).
     Checked at every :00 / :30 from 10:00 to 15:00: above Upper -> hold a CE, below Lower -> hold a PE (reverse if the
     other band breaks); leave when the index is back inside the band at a check; out at 15:20. (The paper also uses
     VWAP in the stop; the index has no volume, so the band alone is the stop here.)
  R2 late-day momentum (Baltussen et al. JFE 2021): sign of prev close -> 15:00; buy that side 15:00, sell 15:29.
  R3 first half-hour predicts the last (Gao, Han, Li, Zhou): sign of prev close -> 09:45; buy that side 15:00,
     sell 15:29. R3b: also needs the 14:30 -> 15:00 move to agree.
  R4 big morning move, late entry (NIFTY blog): 09:15 open -> 09:29 close move > 0.75 x its mean absolute size over the
     last 20 days -> buy that side 14:45, sell 15:29.
  R6 gap beyond yesterday's range, faded (vendor NIFTY test): open > prev high -> buy PE at 09:30; open < prev low ->
     buy CE; exit when the index moves 0.5% against (stop) or 1% for (target), else 15:15.

Fills (buy_research_kit): ATM nearest weekly, buy at the entry minute's open + 0.5, sell at the exit minute's close
- 0.5, exchange + broker charges, 1 lot (65). Also printed: the same trades in INDEX points (a futures-like view with
0.03% cost a round trip) to show whether the direction signal exists before option costs.
SEARCH Aug 2023 - Dec 2024, TEST Jan 2025 - Jul 2026; pass = positive in both, t >= 1.5 over both in rupees.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from statistics import mean

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HALF, HM, LOT, SEARCH, TEST, load, mins, stats, fmt, leg_px, strike_for  # noqa: E402
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402


def idx_close(day, hm, back=5):
    m = mins(hm)
    for k in range(back + 1):
        x = day["idx"].get(HM[m - k])
        if x:
            return x[3]
    return None


def opt_trade(day, side, entry_hm, exit_fn, last_hm):
    """Buy ATM `side` at entry_hm open; each minute after, exit_fn(hm, index close) -> True ends it at that close."""
    s = idx_close(day, HM[mins(entry_hm) - 1]) or day["idx"]["09:15"][0]
    K = strike_for(day, s, side, 0)
    leg = day["opt"].get((K, side))
    if not leg:
        return None
    o = leg_px(leg, entry_hm, 0)
    if o is None:
        o = leg_px(leg, entry_hm, 3, back=2)
    if o is None or o <= 1:
        return None
    buy = o + HALF
    i_in = s
    i_out, exit_hm = None, last_hm
    for m in range(mins(entry_hm) + 1, mins(last_hm) + 1):
        c = idx_close(day, HM[m], 0)
        if c is None:
            continue
        i_out = c
        if exit_fn(HM[m], c):
            exit_hm = HM[m]
            break
    cl = leg_px(leg, exit_hm, 3, back=10)
    if cl is None or i_out is None:
        return None
    out = max(0.05, cl - HALF)
    rs = (out - buy) * LOT - kite_nfo_charges([(buy, LOT, "buy"), (out, LOT, "sell")])["total"]
    pts = (i_out - i_in) * (1 if side == "CE" else -1) - 0.0003 * i_in
    return rs, pts


def main():
    D = load()
    days = sorted(D)
    res = defaultdict(list)  # rule -> [(day, rs, pts)]
    hist_dev = defaultdict(list)  # hm -> list of |c/open-1| by day order
    morn = []
    for i, d in enumerate(days):
        day = D[d]
        if i == 0:
            continue
        p = D[days[i - 1]]["idx"]
        pc = p[max(p)][3]
        ph, pl = max(x[1] for x in p.values()), min(x[2] for x in p.values())
        op = day["idx"]["09:15"][0]

        def add(rule, r):
            if r:
                res[rule].append((d, r[0], r[1]))

        # R1
        if len(hist_dev["10:00"]) >= 14:
            pos = None
            checks = [f"{h:02d}:{m:02d}" for h in range(10, 16) for m in (0, 30) if f"{h:02d}:{m:02d}" <= "15:00"]
            for hm in checks:
                c = idx_close(day, hm)
                if c is None:
                    continue
                sg = mean(hist_dev[hm][-14:])
                up, lo = max(op, pc) * (1 + sg), min(op, pc) * (1 - sg)
                want = "CE" if c > up else "PE" if c < lo else None
                if pos and want != pos[0]:
                    pos = None
                if want and not pos:
                    nxt = HM[mins(hm) + 1]

                    def ex(h, cc, side=want):
                        if h[3:] not in ("00", "30") or h > "15:00":
                            return False
                        s2 = mean(hist_dev[h][-14:]) if len(hist_dev[h]) >= 14 else 0
                        u2, l2 = max(op, pc) * (1 + s2), min(op, pc) * (1 - s2)
                        return cc <= u2 if side == "CE" else cc >= l2

                    r = opt_trade(day, want, nxt, ex, "15:20")
                    add("R1 noise-area breakout", r)
                    pos = (want,)
                    if r is None:
                        break
        # R2 / R3 / R3b
        c1500, c1430, c945 = idx_close(day, "15:00"), idx_close(day, "14:30"), idx_close(day, "09:45")
        never = lambda h, c: False  # noqa: E731
        if c1500:
            add("R2 late-day momentum", opt_trade(day, "CE" if c1500 > pc else "PE", "15:01", never, "15:29"))
        if c945 and c1500:
            side = "CE" if c945 > pc else "PE"
            r = opt_trade(day, side, "15:01", never, "15:29")
            add("R3 first half-hour -> last", r)
            if c1430 and (c1500 > c1430) == (side == "CE"):
                add("R3b + 14:30-15:00 agrees", r)
        # R4
        c929 = idx_close(day, "09:29")
        if c929:
            mv = c929 - op
            if len(morn) >= 20 and abs(mv) > 0.75 * mean(morn[-20:]):
                add("R4 big morning move, 14:45", opt_trade(day, "CE" if mv > 0 else "PE", "14:45", never, "15:29"))
            morn.append(abs(mv))
        # R6
        if op > ph or op < pl:
            side = "PE" if op > ph else "CE"
            ent = idx_close(day, "09:29")
            if ent:
                sgn = 1 if side == "CE" else -1
                add("R6 gap beyond range, faded", opt_trade(
                    day, side, "09:30", lambda h, c, e=ent, s=sgn: (c - e) * s <= -0.005 * e or (c - e) * s >= 0.01 * e,
                    "15:15"))
        for hm in HM[mins("09:16"):mins("15:30")]:
            c = day["idx"].get(hm)
            if c:
                hist_dev[hm].append(abs(c[3] / op - 1))

    print("Published intraday rules as ATM option buys, real 1-min NIFTY options; ₹ per trade, 1 lot, all costs\n")
    for rule in sorted(res):
        xs = res[rule]
        a = [x for x in xs if SEARCH[0] <= x[0] <= SEARCH[1]]
        b = [x for x in xs if TEST[0] <= x[0] <= TEST[1]]
        sa, sb, sall = stats([x[1] for x in a]), stats([x[1] for x in b]), stats([x[1] for x in xs])
        pa, pb = mean([x[2] for x in a]) if a else 0, mean([x[2] for x in b]) if b else 0
        ok = "PASS" if sa[0] > 0 and sb[0] > 0 and sall[1] >= 1.5 else "FAIL"
        print(f"{rule}  -> {ok}")
        print(f"   search 2023-24  {fmt(sa, len(a))}   index pts net {pa:+5.1f}")
        print(f"   test   2025-26  {fmt(sb, len(b))}   index pts net {pb:+5.1f}")


if __name__ == "__main__":
    main()
