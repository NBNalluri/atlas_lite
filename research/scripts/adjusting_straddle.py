#!/usr/bin/env python3
"""Self-adjusting (re-centring) short ATM straddle, intraday, on REAL 1-minute NIFTY option prices.

Rule (read from the slide 'Re-centre, and the tent follows NIFTY'):
  sell the ATM straddle at ENTRY; when NIFTY crosses a breakeven (strike +- premium collected), buy it back and
  sell a new ATM straddle at the next minute; repeat until LAST_NEW; buy everything back at EXIT (15:14 close).
Variants: trigger = breakeven x 1.0 (slide) / x 0.5 / fixed 50 / 100 pts; trigger on the minute close or the
minute's high / low; max re-centres; entry 09:20 / 10:00; day filter all / expiry day / other days.
Baselines: plain straddle held to EXIT (no adjustment); straddle bought back at the first breakeven, no re-entry.

Data / fills (buy_research_kit, Aug 2023 - Jul 2026, nearest weekly expiry, 1 lot = 65):
  sell at the entry minute's option OPEN - 0.5, buy back at the trigger minute's CLOSE + 0.5 (both legs);
  the new straddle is sold at the NEXT minute's open - 0.5. broker charges on every fill.
  SEARCH Aug 2023 - Dec 2024, TEST Jan 2025 - Jul 2026.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from statistics import mean

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HALF, HM, LOT, SEARCH, TEST, kite_nfo_charges, leg_px, load, mins, stats  # noqa: E402

EXIT = "15:14"
LAST_NEW = "15:00"


def px(day, K, side, hm, field, back=3):
    leg = day["opt"].get((K, side))
    return leg_px(leg, hm, field, back) if leg else None


def run_day(day, entry="09:20", trig=("be", 1.0), on="close", max_adj=99, reenter=True, adjust=True):
    """Returns (net rupees, list of straddles) or None when prices are missing."""
    idx = day["idx"]
    prev = HM[mins(entry) - 1]
    if prev not in idx:
        return None
    t = entry
    spot = idx[prev][3]
    legs, net, n_adj = [], 0.0, 0
    while True:
        K = round(spot / 50) * 50
        ce, pe = px(day, K, "CE", t, 0), px(day, K, "PE", t, 0)
        if ce is None or pe is None or ce <= 1 or pe <= 1:
            return None if not legs else (net, legs)  # cannot open: stay flat for the rest of the day
        sc, sp = ce - HALF, pe - HALF
        credit = sc + sp
        width = credit * trig[1] if trig[0] == "be" else (K * trig[1] / 100 if trig[0] == "pct" else trig[1])
        lo_be, hi_be = K - width, K + width
        out_t = None
        if adjust:
            for m in range(mins(t) + 1, mins(EXIT) + 1):
                bar = idx.get(HM[m])
                if not bar:
                    continue
                hi, lo = (bar[1], bar[2]) if on == "hl" else (bar[3], bar[3])
                if hi >= hi_be or lo <= lo_be:
                    out_t = HM[m]
                    break
        x = out_t or EXIT
        bc, bp = px(day, K, "CE", x, 3, 10), px(day, K, "PE", x, 3, 10)
        if bc is None or bp is None:
            return None
        bc, bp = bc + HALF, bp + HALF
        ch = kite_nfo_charges([(sc, LOT, "sell"), (sp, LOT, "sell"), (bc, LOT, "buy"), (bp, LOT, "buy")])["total"]
        pnl = (credit - bc - bp) * LOT - ch
        net += pnl
        legs.append((t, K, round(credit, 2), round(lo_be), round(hi_be), x, round(pnl)))
        if out_t is None or not reenter or n_adj >= max_adj:
            return net, legs
        nxt = HM[mins(out_t) + 1]
        if nxt > LAST_NEW or out_t not in idx:
            return net, legs
        n_adj += 1
        spot = idx[out_t][3]
        t = nxt


def max_dd(xs):
    peak = cum = dd = 0.0
    for x in xs:
        cum += x
        peak = max(peak, cum)
        dd = min(dd, cum - peak)
    return dd


def report(days, label, **kw):
    rows = {}
    for d in sorted(days):
        r = run_day(days[d], **kw)
        if r:
            rows[d] = r
    line = [f"{label:<44}"]
    for name, (a, b), filt in (("SEARCH", SEARCH, None), ("TEST", TEST, None)):
        xs = [rows[d][0] for d in sorted(rows) if a <= d <= b]
        s = stats(xs)
        nst = mean(len(rows[d][1]) for d in rows if a <= d <= b) if xs else 0
        line.append(f"{name} n {len(xs):3d} ₹{s[0]:+5,.0f}/day t {s[1]:+4.1f} won {s[2]:3.0%} worst ₹{s[4]:+7,.0f} "
                    f"dd ₹{max_dd(xs):+8,.0f} str/day {nst:.1f}")
    print("  " + " | ".join(line), flush=True)
    return rows


def main():
    days = load()
    groups = {"all days": days,
              "expiry day": {d: v for d, v in days.items() if v["expiry_day"]},
              "other days": {d: v for d, v in days.items() if not v["expiry_day"]}}
    print(f"{len(days)} days; {len(groups['expiry day'])} expiry days. Fills: sell open-0.5, buy close+0.5, charges, 1 lot.\n")
    for gname, g in groups.items():
        print(f"== {gname} ==")
        report(g, "plain straddle 09:20 -> 15:14 (baseline)", adjust=False)
        report(g, "stop at breakeven, no re-entry", reenter=False)
        for entry in ("09:20", "10:00"):
            for trig in (("be", 1.0), ("be", 0.5), ("pts", 50), ("pts", 100)):
                for on in ("close", "hl"):
                    tl = f"BE x{trig[1]}" if trig[0] == "be" else f"{trig[1]} pts"
                    report(g, f"re-centre {entry} {tl} on {on}", entry=entry, trig=trig, on=on)
        report(g, "re-centre 09:20 BE x1 close, max 2 adj", max_adj=2)
        print()

    # find days that look like the slide (strikes 25500 -> 25400 -> 25300 -> 25400, 4 straddles)
    print("days matching the slide's strike path:")
    for d in sorted(days):
        r = run_day(days[d])
        if r and [x[1] for x in r[1]] == [25500, 25400, 25300, 25400]:
            print(" ", d, "expiry" if days[d]["expiry_day"] else "", r[1], f"net ₹{r[0]:+,.0f}")


if __name__ == "__main__":
    main()
