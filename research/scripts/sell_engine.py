#!/usr/bin/env python3
"""Intraday option-SELLING engine on REAL 1-minute NIFTY option prices (buy_research_kit data, Aug 2023 - Jul 2026,
nearest weekly expiry, 1 lot = 65). Built for the outside selling sweep (22 Dec 2026): published retail selling
rules run exactly as stated.

A strategy is a dict:
  entry "09:20", exit "15:15"
  legs   [{"side": "CE"/"PE", "pick": ("atm",) | ("pts", 100) | ("pct", 0.5) | ("prem", 50) | ("delta-ish" not used),
           "short": True/False}]      # long legs = hedge wings, priced the same way, never stopped
  leg_sl  0.25        per-leg stop on short legs, fraction above the sale price (checked on the minute HIGH)
  leg_sl_pts 30       per-leg stop in option points instead
  trail_cost True     after one short leg stops, move the other short legs' stops to their sale price
  reentry 1           after a leg stops, sell the same strike again when it trades back at/below the first sale price
  comb_sl 0.30        stop the whole position when the short premium total rises this fraction above the credit (minute close)
  mtm_sl 3000 / mtm_tg 2000   stop / target on position P&L in rupees (minute close)
  tgt 0.5             buy back when the short premium total falls to (1 - tgt) x credit (minute close)
  last_entry "14:30"  no re-entries after this time
Fills (same as the buying studies): sell at the entry minute's OPEN - 0.5, buy at the exit minute's CLOSE + 0.5; a stop
fills at stop level + 0.5 + 5% of the stop distance (or the minute's open + 0.5 if the open gapped past it). Long wings:
buy open + 0.5, sell close - 0.5. Broker charges on every fill. A leg with no print in a minute keeps its last price.
SEARCH Aug 2023 - Dec 2024, TEST Jan 2025 - Jul 2026.
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HALF, HM, LOT, SEARCH, TEST, kite_nfo_charges, load, mins, stats  # noqa: E402,F401


def _bar(leg, m):
    return leg.get(HM[m])


def _last_close(leg, m, back=15):
    for k in range(back + 1):
        x = leg.get(HM[m - k])
        if x:
            return float(x[3])
    return None


def pick_strike(day, spot, side, pick, t):
    step = 50
    atm = round(spot / step) * step
    kind = pick[0]
    if kind == "atm":
        return atm
    if kind == "pts":
        return atm + pick[1] if side == "CE" else atm - pick[1]
    if kind == "pct":
        off = round(spot * pick[1] / 100 / step) * step
        return atm + off if side == "CE" else atm - off
    if kind == "cheapest":  # straddle strike with the lowest CE + PE near ATM (same K for both legs)
        best, bd = atm, 1e18
        for k in (atm - 100, atm - 50, atm, atm + 50, atm + 100):
            c, p = day["opt"].get((k, "CE")), day["opt"].get((k, "PE"))
            if c and p:
                a, b = _last_close(c, mins(t) - 1, 5), _last_close(p, mins(t) - 1, 5)
                if a is not None and b is not None and a + b < bd:
                    best, bd = k, a + b
        return best
    if kind == "prem":  # OTM strike whose price is nearest the target premium
        best, bd = None, 1e18
        for (k, s), leg in day["opt"].items():
            if s != side or (side == "CE" and k < atm) or (side == "PE" and k > atm):
                continue
            p = _last_close(leg, mins(t) - 1, 5)
            if p is not None and abs(p - pick[1]) < bd:
                best, bd = k, abs(p - pick[1])
        return best
    raise ValueError(pick)


LAST_EXIT = None  # minute of a position-level exit (stop / target / MTM) in the last run_day call, else None


def run_day_repeat(day, st, last_new="14:30"):
    """Re-enter a fresh position the minute after every position-level exit, until last_new (AlgoBulls-style)."""
    total, t, n = 0.0, st.get("entry", "09:20"), 0
    while True:
        r = run_day(day, {**st, "entry": t})
        if r is None:
            return total if n else None
        total += r
        n += 1
        if LAST_EXIT is None or LAST_EXIT + 1 > mins(last_new):
            return total
        t = HM[LAST_EXIT + 1]


def run_day(day, st):
    idx = day["idx"]
    t0, t1 = st.get("entry", "09:20"), st.get("exit", "15:15")
    prev = HM[mins(t0) - 1]
    if prev not in idx:
        return None
    spot = idx[prev][3]
    legs = []
    for L in st["legs"]:
        K = pick_strike(day, spot, L["side"], L["pick"], t0)
        leg = day["opt"].get((K, L["side"])) if K is not None else None
        if not leg:
            return None
        b = _bar(leg, mins(t0)) or None
        o = float(b[0]) if b else _last_close(leg, mins(t0), 2)
        if o is None or o <= 0.5:
            return None
        short = L.get("short", True)
        px0 = o - HALF if short else o + HALF
        legs.append({"leg": leg, "short": short, "entry": px0, "open": True, "first": px0, "re": 0,
                     "sl": None, "fills": [(px0, "sell" if short else "buy")], "pnl": 0.0})
    shorts = [g for g in legs if g["short"]]
    for g in shorts:
        if st.get("leg_sl") is not None:
            g["sl"] = g["entry"] * (1 + st["leg_sl"])
        elif st.get("leg_sl_pts") is not None:
            g["sl"] = g["entry"] + st["leg_sl_pts"]
    credit = sum(g["entry"] for g in shorts)
    if st.get("leg_sl_comb"):  # each leg's stop = the combined credit
        for g in shorts:
            g["sl"] = credit
    last_entry = mins(st.get("last_entry", "14:30"))

    def close_leg(g, px):
        g["fills"].append((px, "buy" if g["short"] else "sell"))
        g["pnl"] += (g["entry"] - px) if g["short"] else (px - g["entry"])
        g["open"] = False

    def mtm(m):
        tot, prem = 0.0, 0.0
        for g in legs:
            tot += g["pnl"]
            if g["open"]:
                c = _last_close(g["leg"], m) or g["entry"]
                tot += (g["entry"] - c) if g["short"] else (c - g["entry"])
                if g["short"]:
                    prem += c
        return tot * LOT, prem

    global LAST_EXIT
    LAST_EXIT = None
    done = False
    for m in range(mins(t0) + 1, mins(t1) + 1):
        # 1) leg stops on the minute high
        for g in shorts:
            if not g["open"] or g["sl"] is None:
                continue
            b = _bar(g["leg"], m)
            if not b:
                continue
            op, hi = float(b[0]), float(b[1])
            if hi >= g["sl"]:
                fill = (op if op > g["sl"] else g["sl"]) + HALF + 0.05 * max(0.0, g["sl"] - g["entry"])
                close_leg(g, fill)
                if st.get("trail_cost"):
                    for o in shorts:
                        if o["open"] and o is not g:
                            o["sl"] = min(o["sl"] if o["sl"] is not None else 1e9, o["entry"])
        # 1b) per-leg target in points (minute low)
        if st.get("leg_tg_pts") is not None:
            for g in shorts:
                if not g["open"]:
                    continue
                b = _bar(g["leg"], m)
                if b and float(b[2]) <= g["entry"] - st["leg_tg_pts"]:
                    close_leg(g, g["entry"] - st["leg_tg_pts"] + HALF)
                    g["sl"] = None  # a target exit is not re-entered at cost
        # 2) re-entry at the first sale price
        if st.get("reentry") and m <= last_entry:
            for g in shorts:
                if g["open"] or g["re"] >= st["reentry"] or g["sl"] is None:
                    continue
                b = _bar(g["leg"], m)
                if b and float(b[2]) <= g["first"] and float(b[3]) <= g["first"] * 1.02:
                    px = float(b[3]) - HALF
                    g.update(entry=px, open=True, re=g["re"] + 1)
                    g["fills"].append((px, "sell"))
                    g["sl"] = (px * (1 + st["leg_sl"]) if st.get("leg_sl") is not None
                               else px + st["leg_sl_pts"] if st.get("leg_sl_pts") is not None else credit)
        # 3) position-level checks on the minute close
        if any(g["open"] for g in shorts):
            pnl, prem = mtm(m)
            hit = False
            if st.get("comb_sl") is not None and prem >= credit * (1 + st["comb_sl"]):
                hit = True
            if st.get("tgt") is not None and prem <= credit * (1 - st["tgt"]):
                hit = True
            if st.get("mtm_sl") is not None and pnl <= -st["mtm_sl"]:
                hit = True
            if st.get("mtm_tg") is not None and pnl >= st["mtm_tg"]:
                hit = True
            if hit:
                for g in legs:
                    if g["open"]:
                        c = _last_close(g["leg"], m) or g["entry"]
                        close_leg(g, c + HALF if g["short"] else max(0.05, c - HALF))
                done = True
                LAST_EXIT = m
                break
        elif not any(g["open"] for g in legs if g["short"]) and not st.get("reentry"):
            # all shorts closed and no re-entry: sell the wings now
            for g in legs:
                if g["open"]:
                    c = _last_close(g["leg"], m) or g["entry"]
                    close_leg(g, max(0.05, c - HALF))
            done = True
            LAST_EXIT = m
            break
    if not done:
        for g in legs:
            if g["open"]:
                c = _last_close(g["leg"], mins(t1), 30)
                if c is None:
                    return None
                close_leg(g, c + HALF if g["short"] else max(0.05, c - HALF))
    ch = kite_nfo_charges([(p, LOT, s) for g in legs for p, s in g["fills"]])["total"]
    return sum(g["pnl"] for g in legs) * LOT - ch


def max_dd(xs):
    peak = cum = dd = 0.0
    for x in xs:
        cum += x
        peak = max(peak, cum)
        dd = min(dd, cum - peak)
    return dd


def evaluate(days, st, filt="all"):
    """-> {'SEARCH': (n, mean, t, won, worst, dd), 'TEST': ..., 'rows': {day: pnl}}"""
    rows = {}
    for d in sorted(days):
        if filt == "E0" and not days[d]["expiry_day"]:
            continue
        if filt == "nonE0" and days[d]["expiry_day"]:
            continue
        r = run_day(days[d], st)
        if r is not None:
            rows[d] = r
    out = {"rows": rows}
    for name, (a, b) in (("SEARCH", SEARCH), ("TEST", TEST)):
        xs = [rows[d] for d in sorted(rows) if a <= d <= b]
        s = stats(xs)
        out[name] = (len(xs), s[0], s[1], s[2], s[4], max_dd(xs))
    return out


def fmt(res):
    return " | ".join(f"{k} n {v[0]:3d} ₹{v[1]:+6,.0f} t {v[2]:+4.1f} won {v[3]:3.0%} worst ₹{v[4]:+7,.0f} dd ₹{v[5]:+9,.0f}"
                      for k, v in res.items() if k != "rows")


if __name__ == "__main__":
    days = load()
    demo = {"entry": "09:20", "exit": "15:15", "legs": [{"side": "CE", "pick": ("atm",)}, {"side": "PE", "pick": ("atm",)}],
            "leg_sl": 0.25}
    for f in ("all", "E0", "nonE0"):
        print(f"9:20 straddle, 25% leg SL, {f}: {fmt(evaluate(days, demo, f))}")
