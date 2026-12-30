#!/usr/bin/env python3
"""Index options mispricing on Nubra's 1-second best bid / ask (data/nubra/parquet/1s), Dec 2026.

Two no-model trades, both held to expiry (index options are European and cash-settled, so the payoff is fixed the
moment all legs fill):
  BOX on one expiry, strikes K1 < K2 (width W = K2 - K1, up to MAXSTEPS strike steps):
    long box  = buy K1 CE at ask, sell K2 CE at bid, buy K2 PE at ask, sell K1 PE at bid; pays W at expiry.
                edge (pts, today's money) = W / (1 + r tau) - (C1a - C2b + P2a - P1b)
    short box = the other way round; edge = (C1b - C2a + P2b - P1a) - W / (1 + r tau)
  CONVERSION / REVERSAL against the same-expiry future (month-end options; weekly ones whose expiry is the month-end):
    conversion = buy future at ask, buy PE at ask, sell CE at bid: edge = (Cb - Pa) + (K - Fa) / (1 + r tau)
    reversal   = sell future at bid, sell PE at bid, buy CE at ask: edge = (Pb - Ca) + (Fb - K) / (1 + r tau)
One lot on every leg. Net = edge x lot - charges of every order (nubra_kit rates, vectorised here) - STT on the long
legs that finish in the money (index at the signal as the settlement proxy), r = 6.5 % a year.

A signal is a second where net >= THR rupees with all quotes present (bid > 0, ask >= bid). Each pair / strike's run of
signal seconds is one episode. A trader fills all legs L seconds after the episode's first second at the quotes then
showing (L = 0, 1, 2, 5); realised = net at that second (negative if the gap closed). Per start second only the
best-looking candidate is taken (one trader, one lot). No depth data: the L1 size behind each quote is unknown, so even
the L = 0 rows assume our lot was available.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nubra_kit as nk  # noqa: E402
from nubra_to_parquet import PQ  # noqa: E402

R = 0.065
THRS = (0.0, 100.0, 300.0)
LATS = (0, 1, 2, 5)
MAXSTEPS = 20
BSE_UNDER = {"SENSEX", "BANKEX", "SENSEX50"}
T0, T_LAST = 15, 22200  # signals 09:15:15 .. 15:25 (seconds after 09:15:00)


def leg_cost(px, qty, side, exch, fut=False):
    """Vectorised nubra_kit.opt_order / fut_order for one lot (brokerage Rs 5; same rates, no rupee rounding)."""
    v = np.asarray(px, float) * qty
    txn = v * (0.0000173 if fut else nk.OPT_TXN[exch])
    sebi = v * 1e-6
    stamp = v * (0.00002 if fut else 0.00003) if side == "buy" else 0.0
    stt = v * (0.0005 if fut else 0.0015) if side == "sell" else 0.0
    return 5.0 + txn + sebi + stamp + stt + 0.18 * (5.0 + txn + sebi)


def grid_index(day):
    return pd.date_range(pd.Timestamp(f"{day} 09:15:00", tz="Asia/Kolkata"),
                         pd.Timestamp(f"{day} 15:29:59", tz="Asia/Kolkata"), freq="1s")


def wide(df, day, col):
    w = df.pivot_table(index="ts", columns="strike", values=col, aggfunc="last")
    g = grid_index(day)
    return w.reindex(w.index.union(g)).ffill().reindex(g)


def series(group, day, col):
    p = PQ / "1s" / group / f"{day}.parquet"
    if not p.exists() or col not in pq.read_schema(p).names:  # some thin futures carry no quotes at all
        return None
    d = pd.read_parquet(p, columns=["ts", col]).drop_duplicates("ts", keep="last").set_index("ts")[col]
    g = grid_index(day)
    return d.reindex(d.index.union(g)).ffill().reindex(g).to_numpy(float)


def load_chain(group, day):
    p = PQ / "1s" / group / f"{day}.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p, columns=["ts", "kind", "expiry", "strike", "bid", "ask", "underlying"])
    if d.empty:
        return None
    exp = pd.Timestamp(d["expiry"].iloc[0])
    ce, pe = d[d["kind"] == "CE"], d[d["kind"] == "PE"]
    strikes = sorted(set(ce["strike"]) & set(pe["strike"]))
    out = {"under": str(d["underlying"].iloc[0]), "expiry": exp, "K": np.array(strikes, float)}
    for name, part, col in (("Cb", ce, "bid"), ("Ca", ce, "ask"), ("Pb", pe, "bid"), ("Pa", pe, "ask")):
        out[name] = wide(part, day, col).reindex(columns=strikes).to_numpy(float)
    return out


def tau_years(day, expiry):
    g = grid_index(day)
    end = pd.Timestamp(expiry.date()).tz_localize("Asia/Kolkata") + pd.Timedelta(hours=15, minutes=30)
    return np.maximum((end - g).total_seconds().to_numpy() / (365 * 86400), 0.0)


def ok(*a):
    m = np.ones(a[0].shape, bool)
    for x in a:
        m &= np.isfinite(x) & (x > 0)
    return m


def episodes(net, valid, thr):
    """net, valid: (T, M). Returns dict start_second -> list of (col, run length)."""
    sig = valid & (net >= thr)
    sig[:T0] = False
    sig[T_LAST:] = False
    starts = defaultdict(list)
    prev = np.zeros(sig.shape[1], bool)
    run_start = np.full(sig.shape[1], -1)
    for t in range(sig.shape[0]):
        s = sig[t]
        new = s & ~prev
        ended = prev & ~s
        for c in np.flatnonzero(ended):
            starts[run_start[c]].append((c, t - run_start[c]))
        run_start[new] = t
        prev = s
    for c in np.flatnonzero(prev):
        starts[run_start[c]].append((c, sig.shape[0] - run_start[c]))
    return starts


def take(net, valid, thr, tag, res):
    """One trader: per start second, the best-looking candidate; realised at t + L."""
    starts = episodes(net, valid, thr)
    T = net.shape[0]
    for t0, cands in starts.items():
        c, run = max(cands, key=lambda x: net[t0, x[0]])
        row = [len(cands), run, net[t0, c]]
        for L in LATS:
            t = min(t0 + L, T - 1)
            row.append(net[t, c] if valid[t, c] else np.nan)
        res[(tag, thr)].append(row)


def boxes(ch, day, idx, res, tag):
    K, lot = ch["K"], nk.LOT[ch["under"]]
    exch = "BSE" if ch["under"] in BSE_UNDER else "NSE"
    disc = 1.0 / (1.0 + R * tau_years(day, ch["expiry"]))[:, None]
    Cb, Ca, Pb, Pa = ch["Cb"], ch["Ca"], ch["Pb"], ch["Pa"]
    S = idx[:, None]
    nets, valids = [], []
    for d in range(1, MAXSTEPS + 1):
        if d >= len(K):
            break
        i, j = np.arange(len(K) - d), np.arange(d, len(K))
        W = (K[j] - K[i])[None, :]
        v = ok(Ca[:, i], Cb[:, j], Pa[:, j], Pb[:, i], Cb[:, i], Ca[:, j], Pb[:, j], Pa[:, i])
        # long box
        cost = Ca[:, i] - Cb[:, j] + Pa[:, j] - Pb[:, i]
        ch_l = (leg_cost(Ca[:, i], lot, "buy", exch) + leg_cost(Cb[:, j], lot, "sell", exch)
                + leg_cost(Pa[:, j], lot, "buy", exch) + leg_cost(Pb[:, i], lot, "sell", exch)
                + 0.00125 * lot * (np.maximum(S - K[i], 0) + np.maximum(K[j] - S, 0)))
        nets.append((W * disc - cost) * lot - ch_l)
        valids.append(v)
        # short box
        credit = Cb[:, i] - Ca[:, j] + Pb[:, j] - Pa[:, i]
        ch_s = (leg_cost(Cb[:, i], lot, "sell", exch) + leg_cost(Ca[:, j], lot, "buy", exch)
                + leg_cost(Pb[:, j], lot, "sell", exch) + leg_cost(Pa[:, i], lot, "buy", exch)
                + 0.00125 * lot * (np.maximum(S - K[j], 0) + np.maximum(K[i] - S, 0)))
        nets.append((credit - W * disc) * lot - ch_s)
        valids.append(v)
    if not nets:  # too few quoted strikes for any box (e.g. a thin index's monthly chain)
        return
    net, valid = np.concatenate(nets, axis=1), np.concatenate(valids, axis=1)
    raw_best = np.nanmax(np.where(valid, net, np.nan), axis=1)
    res[("best", tag)].append(raw_best)
    for thr in THRS:
        take(net, valid, thr, tag, res)


def conversions(ch, day, idx, fb, fa, res, tag):
    K, lot = ch["K"][None, :], nk.LOT[ch["under"]]
    exch = "BSE" if ch["under"] in BSE_UNDER else "NSE"
    disc = 1.0 / (1.0 + R * tau_years(day, ch["expiry"]))[:, None]
    Cb, Ca, Pb, Pa = ch["Cb"], ch["Ca"], ch["Pb"], ch["Pa"]
    S, Fb, Fa = idx[:, None], fb[:, None], fa[:, None]
    v = ok(Cb, Ca, Pb, Pa, np.broadcast_to(Fb, Cb.shape), np.broadcast_to(Fa, Cb.shape))
    conv = ((Cb - Pa) + (K - Fa) * disc) * lot - (
        leg_cost(Fa, lot, "buy", exch, fut=True) + leg_cost(Pa, lot, "buy", exch) + leg_cost(Cb, lot, "sell", exch)
        + 0.00125 * lot * np.maximum(K - S, 0))
    rev = ((Pb - Ca) + (Fb - K) * disc) * lot - (
        leg_cost(Fb, lot, "sell", exch, fut=True) + leg_cost(Pb, lot, "sell", exch) + leg_cost(Ca, lot, "buy", exch)
        + 0.00125 * lot * np.maximum(S - K, 0))
    net, valid = np.concatenate([conv, rev], axis=1), np.concatenate([v, v], axis=1)
    res[("best", tag)].append(np.nanmax(np.where(valid, net, np.nan), axis=1))
    for thr in THRS:
        take(net, valid, thr, tag, res)


def report(res, ndays):
    print(f"\nOne lot a leg, held to expiry; realised Rs at fill delay L s; one trade per start second (best candidate).")
    print(f"{'trade':<28} {'thr':>4} {'episodes':>8} {'cand/ep':>7} {'run s med':>9} {'signal Rs med':>13} "
          + " ".join(f"{'L=' + str(L) + ' sum':>11} {'won':>4}" for L in LATS))
    for (tag, thr), rows in sorted((k, v) for k, v in res.items() if k[0] != "best"):
        a = np.array(rows, float)
        cells = []
        for k in range(len(LATS)):
            x = a[:, 3 + k]
            x = np.where(np.isfinite(x), x, 0.0)  # leg quote gone: no trade
            cells.append(f"{x.sum():11,.0f} {np.mean(x > 0):4.0%}")
        print(f"{tag:<28} {thr:4.0f} {len(a):8d} {np.median(a[:, 0]):7.0f} {np.median(a[:, 1]):9.0f} "
              f"{np.median(a[:, 2]):13,.0f} " + " ".join(cells))
    print("\nBest executable net (Rs) across all candidates, per second, over the day (how often anything is > 0):")
    for (b, tag), arrs in sorted((k, v) for k, v in res.items() if k[0] == "best"):
        x = np.concatenate(arrs)
        x = x[np.isfinite(x)]
        if len(x):
            print(f"  {tag:<28} seconds {len(x):7d}  >0: {np.mean(x > 0):6.2%}  >100: {np.mean(x > 100):6.2%}  "
                  f"p50 {np.median(x):8,.0f}  p99 {np.percentile(x, 99):8,.0f}  max {x.max():8,.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--under", default="nifty,sensex,banknifty,finnifty,midcpnifty,niftynxt50,bankex,sensex50")
    a = ap.parse_args()
    res = defaultdict(list)
    days = set()
    for u in a.under.split(","):
        for kind in ("opt", "opt2", "mon"):
            gdir = PQ / "1s" / f"{u}_{kind}"
            if not gdir.exists():
                continue
            for f in sorted(gdir.glob("*.parquet")):
                day = f.stem
                ch = load_chain(f"{u}_{kind}", day)
                idx = series(f"{u}_idx", day, "last")
                if ch is None or idx is None:
                    continue
                days.add(day)
                tag = f"{u} {kind} box"
                boxes(ch, day, idx, res, tag)
                # conversions only when this chain expires with the month's future
                fexp = None
                mon = PQ / "1s" / f"{u}_mon" / f"{day}.parquet"
                if mon.exists():
                    fexp = pd.Timestamp(pd.read_parquet(mon, columns=["expiry"])["expiry"].iloc[0])
                elif kind == "opt2" and ch["expiry"].month != (ch["expiry"] + pd.Timedelta(days=7)).month:
                    fexp = ch["expiry"]  # following weekly is the month's last
                fb, fa = series(f"{u}_fut", day, "bid"), series(f"{u}_fut", day, "ask")
                if fexp is not None and fexp == ch["expiry"] and fb is not None and fa is not None:
                    conversions(ch, day, idx, fb, fa, res, f"{u} {kind} conv/rev")
                print(f"{u} {kind} {day}: {len(ch['K'])} strikes, expiry {ch['expiry'].date()}", flush=True)
    report(res, len(days))


if __name__ == "__main__":
    main()
