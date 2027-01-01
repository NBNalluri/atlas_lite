#!/usr/bin/env python3
"""Paper box / conversion logger on Nubra's live order book. Logs signals, places no orders.

Question: on the live feed, is a box (or a conversion against the future) that looks profitable still there a moment
later? The 1-second history (nubra_opt_arb.py, 16-22 Dec) said no: signals worth Rs 100+ made +Rs 61,859 filled in
the same second and -Rs 15,688 filled 1 s later, and looked like snapshot timing in fast markets. This logger checks
that live, with what the history lacks: each leg's exchange timestamp and the quantity at the best bid / ask.

Instruments: NIFTY nearest weekly ATM +- N strikes (CE + PE); --conv adds the month-end chain and the front future
(conversions / reversals); --sensex adds SENSEX nearest weekly.
Every TICK (100 ms) the latest quotes are evaluated (same formulas and charges as nubra_opt_arb.py: one lot a leg,
held to expiry, every order's charges, STT on in-the-money long legs, interest 6.5 %). A box / conversion whose net
reaches --thr starts an episode (logged once until it falls back below); its net is re-read from the quotes at
+0.1 / 0.5 / 1 / 2 / 5 s. Each record also carries:
  lots      : lots available at the worst of the legs' best quotes (could one lot have filled at all?)
  spread_ms : max - min of the legs' exchange timestamps (large = the legs were not quoted at the same moment)
  age_ms    : receive time - newest leg's exchange timestamp (how late the feed shows it)
Output: data/nubra/boxpaper/box-<day>.jsonl (signals) and box-<day>.health.jsonl (one line a minute: updates,
median age), report with --report.
Paper book (live runs only): the best new signal of a chain (at most one a chain every FILL_GAP s, and each
structure at most once a day) is paper-filled 1 s later at the quotes then showing and written to the
atlas_lite ledger data/paper_arb_box.jsonl (book arb_box: open + close at the fill, P&L = the net locked in for
expiry; 'skip' when a leg's quote was gone). The app shows it in Paper books and the Trades tab.

Usage (Nubra venv):
  data/nubra/venv/bin/python research/scripts/nubra_box_paper.py --until 15:30 --conv --sensex --try-fast-orderbook
  data/nubra/venv/bin/python research/scripts/nubra_box_paper.py --replay 2026-12-22      # dry run on 1 s history
  data/nubra/venv/bin/python research/scripts/nubra_box_paper.py --report data/nubra/boxpaper/box-2026-12-23.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import traceback
import time
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nubra_common as nc  # noqa: E402
import nubra_kit as nk  # noqa: E402
from nubra_opt_arb import R, leg_cost  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
OUT = nc.NUBRA_DIR / "boxpaper"
CHECKS = (0.1, 0.5, 1.0, 2.0, 5.0)
TICK = 0.1
MAXSTEPS = 20


class Chain:
    """Latest best bid / ask, sizes and exchange times per strike for one expiry (+ optional future)."""

    def __init__(self, name, under, exch, expiry: date, strikes):
        self.name, self.under, self.exch, self.expiry = name, under, exch, expiry
        self.lot = nk.LOT[under]
        self.K = np.array(sorted(strikes), float)
        self.kidx = {k: i for i, k in enumerate(self.K)}
        n = len(self.K)
        self.q = {f: np.full(n, np.nan) for f in
                  ("Cb", "Ca", "Pb", "Pa", "Cbq", "Caq", "Pbq", "Paq", "Cts", "Pts")}
        self.fut = None  # dict b, a, bq, aq, ts when the same-expiry future is tracked
        self.end_ns = int(datetime(expiry.year, expiry.month, expiry.day, 15, 30, tzinfo=IST).timestamp() * 1e9)

    def set_option(self, k, typ, bid, ask, bq, aq, ts):
        i = self.kidx.get(k)
        if i is None:
            return
        p = "C" if typ == "CE" else "P"
        q = self.q
        q[p + "b"][i], q[p + "a"][i] = bid, ask
        q[p + "bq"][i], q[p + "aq"][i], q[p + "ts"][i] = bq, aq, ts

    def evaluate(self, now_ns):
        """Returns {key: (net Rs, info)} for every candidate with all quotes present."""
        q, K, lot, ex = self.q, self.K, self.lot, self.exch
        disc = 1.0 / (1.0 + R * max(self.end_ns - now_ns, 0) / 1e9 / (365 * 86400))
        mid_c, mid_p = (q["Cb"] + q["Ca"]) / 2, (q["Pb"] + q["Pa"]) / 2
        fwd = np.nanmedian(K + mid_c - mid_p) if np.isfinite(mid_c - mid_p).any() else np.nan
        S = fwd if np.isfinite(fwd) else np.nanmedian(K)
        out = {}
        good = lambda *a: np.logical_and.reduce([np.isfinite(x) & (x > 0) for x in a])  # noqa: E731
        for d in range(1, min(MAXSTEPS, len(K) - 1) + 1):
            i, j = np.arange(len(K) - d), np.arange(d, len(K))
            W = K[j] - K[i]
            v = good(q["Ca"][i], q["Cb"][j], q["Pa"][j], q["Pb"][i], q["Cb"][i], q["Ca"][j], q["Pb"][j], q["Pa"][i])
            if not v.any():
                continue
            nl = (W * disc - (q["Ca"][i] - q["Cb"][j] + q["Pa"][j] - q["Pb"][i])) * lot - (
                leg_cost(q["Ca"][i], lot, "buy", ex) + leg_cost(q["Cb"][j], lot, "sell", ex)
                + leg_cost(q["Pa"][j], lot, "buy", ex) + leg_cost(q["Pb"][i], lot, "sell", ex)
                + 0.00125 * lot * (np.maximum(S - K[i], 0) + np.maximum(K[j] - S, 0)))
            ns = ((q["Cb"][i] - q["Ca"][j] + q["Pb"][j] - q["Pa"][i]) - W * disc) * lot - (
                leg_cost(q["Cb"][i], lot, "sell", ex) + leg_cost(q["Ca"][j], lot, "buy", ex)
                + leg_cost(q["Pb"][j], lot, "sell", ex) + leg_cost(q["Pa"][i], lot, "buy", ex)
                + 0.00125 * lot * (np.maximum(S - K[j], 0) + np.maximum(K[i] - S, 0)))
            for c in np.flatnonzero(v):
                a, b = i[c], j[c]
                ts = [q["Cts"][a], q["Cts"][b], q["Pts"][a], q["Pts"][b]]
                out[("long box", K[a], K[b])] = (nl[c], (
                    [q["Ca"][a], q["Cb"][b], q["Pa"][b], q["Pb"][a]],
                    [q["Caq"][a], q["Cbq"][b], q["Paq"][b], q["Pbq"][a]], ts))
                out[("short box", K[a], K[b])] = (ns[c], (
                    [q["Cb"][a], q["Ca"][b], q["Pb"][b], q["Pa"][a]],
                    [q["Cbq"][a], q["Caq"][b], q["Pbq"][b], q["Paq"][a]], ts))
        f = self.fut
        if f and all(np.isfinite(f[x]) and f[x] > 0 for x in ("b", "a")):
            v = good(q["Cb"], q["Ca"], q["Pb"], q["Pa"])
            conv = ((q["Cb"] - q["Pa"]) + (K - f["a"]) * disc) * lot - (
                leg_cost(f["a"], lot, "buy", ex, fut=True) + leg_cost(q["Pa"], lot, "buy", ex)
                + leg_cost(q["Cb"], lot, "sell", ex) + 0.00125 * lot * np.maximum(K - S, 0))
            rev = ((q["Pb"] - q["Ca"]) + (f["b"] - K) * disc) * lot - (
                leg_cost(f["b"], lot, "sell", ex, fut=True) + leg_cost(q["Pb"], lot, "sell", ex)
                + leg_cost(q["Ca"], lot, "buy", ex) + 0.00125 * lot * np.maximum(S - K, 0))
            for c in np.flatnonzero(v):
                ts = [q["Cts"][c], q["Pts"][c], f["ts"]]
                out[("conversion", K[c], None)] = (conv[c], (
                    [f["a"], q["Pa"][c], q["Cb"][c]], [f["aq"], q["Paq"][c], q["Cbq"][c]], ts))
                out[("reversal", K[c], None)] = (rev[c], (
                    [f["b"], q["Pb"][c], q["Ca"][c]], [f["bq"], q["Pbq"][c], q["Caq"][c]], ts))
        return out


LEDGER = nc.NUBRA_DIR.parent / "paper_arb_box.jsonl"  # atlas_lite paper ledger (Trades tab, book arb_box)
FILL_AFTER = 1.0  # the paper book fills all legs this many seconds after the signal
MONTH_STRIKES = 20  # ATM +- strikes for --month chains
FILL_GAP = 10.0  # paper-fill only the best new signal of a chain, at most one per chain every this many seconds
# (live 23 Dec: ~1,500 signals a minute, nearly all stale-leg artifacts; every signal stays in the signal log)


def entry_exit(kind, k1, k2, px):
    """(points paid (+) or received (-) for the legs now, points the position settles for at expiry)."""
    if kind in ("long box", "short box"):
        legs = px[0] - px[1] + px[2] - px[3]  # long: cost; short: credit
        return (legs, k2 - k1) if kind == "long box" else (-legs, -(k2 - k1))
    if kind == "conversion":  # bought future + put, sold call: pays F + P - C, gets K
        return px[0] + px[1] - px[2], k1
    return -(px[0] + px[1] - px[2]), -k1  # reversal: gets F + P - C, pays K


def symbol(rec) -> str:
    """Ledger symbol of a signal, e.g. 'NIFTY monthly 25550 conversion'; also the one-fill-a-day key."""
    k1, k2 = rec["k1"], rec["k2"]
    what = f"{k1:.0f}/{k2:.0f} {rec['kind']}" if k2 is not None else f"{k1:.0f} {rec['kind']}"
    return f"{rec['chain']} {what}"


class Logger:
    def __init__(self, chains, thr, path: Path, ledger: Path | None = None):
        self.chains, self.thr, self.path, self.ledger = chains, thr, path, ledger
        self.active: dict = {}  # (chain, key) -> True while the episode lasts
        self.pending: list = []  # [record, due checks]
        self.n_signals = 0
        self.last_fill: dict = {}  # chain name -> ns of its last paper-fill signal
        # one paper fill per structure (chain + kind + strikes) a day: a flickering leg quote ends and restarts the
        # episode, and refilling it booked the same arbitrage again (30 Dec: 52 fills, 20 distinct, 25550 conv x14)
        self.filled: set = set()
        if ledger is not None and ledger.exists():  # restarts keep today's fills
            today = datetime.now(IST).strftime("%Y-%m-%d")
            for line in open(ledger):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("day") == today and r.get("event") in ("open", "skip"):
                    self.filled.add(r.get("symbol"))

    def tick(self, now_ns):
        cur = {}
        for ch in self.chains:
            for key, val in ch.evaluate(now_ns).items():
                cur[(ch.name, key)] = (ch, val)
        # follow-ups of earlier signals
        still = []
        for rec, due in self.pending:
            while due and now_ns >= rec["_t0"] + int(due[0] * 1e9):
                c = due.pop(0)
                v = cur.get(rec["_id"])
                rec["after"][str(c)] = round(float(v[1][0]), 1) if v else None  # None: a leg's quote is gone
                if c == FILL_AFTER and self.ledger is not None and rec.get("_fill"):
                    self.paper_fill(rec, v, now_ns)
            if due:
                still.append((rec, due))
            else:
                self.write(rec)
        self.pending = still
        # new episodes
        new = []
        for cid, (ch, (net, (px, qty, ts))) in cur.items():
            if net >= self.thr:
                if cid in self.active:
                    continue
                self.active[cid] = True
                tsn = [nc.to_ns(int(x)) for x in ts if np.isfinite(x) and x > 0]
                lots = min((int(x) // ch.lot for x in qty if np.isfinite(x)), default=0)
                rec = {"_id": cid, "_t0": now_ns,
                       "t": datetime.fromtimestamp(now_ns / 1e9, IST).strftime("%H:%M:%S.%f")[:-3],
                       "chain": ch.name, "kind": cid[1][0], "k1": cid[1][1], "k2": cid[1][2],
                       "net0": round(float(net), 1), "px": [round(float(x), 2) for x in px],
                       "lots": lots, "spread_ms": (max(tsn) - min(tsn)) / 1e6 if tsn else None,
                       "age_ms": (now_ns - max(tsn)) / 1e6 if tsn else None, "after": {}}
                self.pending.append((rec, list(CHECKS)))
                new.append(rec)
                self.n_signals += 1
            else:
                self.active.pop(cid, None)
        for cid in [c for c in self.active if c not in cur]:
            self.active.pop(cid)
        best = {}
        for rec in new:
            if symbol(rec) in self.filled:
                continue
            if rec["net0"] > best.get(rec["chain"], {"net0": -np.inf})["net0"]:
                best[rec["chain"]] = rec
        for name, rec in best.items():
            if now_ns - self.last_fill.get(name, 0) >= FILL_GAP * 1e9:
                rec["_fill"] = rec["paper"] = True
                self.last_fill[name] = now_ns
                self.filled.add(symbol(rec))

    def paper_fill(self, rec, v, now_ns):
        """atlas_lite paper ledger: open + close at the fill (held to expiry, so the P&L is fixed at the fill)."""
        t = datetime.fromtimestamp(now_ns / 1e9, IST)
        k1, k2 = rec["k1"], rec["k2"]
        base = {"ts": t.isoformat(), "day": t.strftime("%Y-%m-%d"), "strategy": "arb_box", "book": "arb_box",
                "symbol": symbol(rec), "live_orders": False, "signal_at": rec["t"],
                "signal_net": rec["net0"], "lots_offered": rec["lots"], "leg_spread_ms": rec["spread_ms"]}
        if v is None:
            rows = [{**base, "event": "skip", "reason": f"signal +Rs {rec['net0']:.0f} at {rec['t']}; "
                     f"a leg had no quote {FILL_AFTER:g} s later: no fill"}]
        else:
            ch, (net, (px, qty, ts)) = v
            entry, settle = entry_exit(rec["kind"], k1, k2, px)
            gross = (settle - entry) * ch.lot
            lots = min((int(x) // ch.lot for x in qty if np.isfinite(x)), default=0)
            common = {**base, "qty": ch.lot, "entry": round(float(entry), 2), "legs": [round(float(x), 2) for x in px],
                      "lots_offered_at_fill": lots}
            rows = [{**common, "event": "open", "reason": f"signal +Rs {rec['net0']:.0f} at {rec['t']}; "
                     f"filled {FILL_AFTER:g} s later"},
                    {**common, "event": "close", "exit": round(float(settle), 2), "pnl": round(float(net), 2),
                     "pnl_known": True, "charges": round(float(gross - net), 2),
                     "reason": f"held to expiry: settles at {settle:g} pts (charges, STT and interest included)"}]
        with open(self.ledger, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    def write(self, rec):
        rec = {k: v for k, v in rec.items() if not k.startswith("_")}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def close(self):
        for rec, _ in self.pending:
            self.write(rec)
        self.pending = []


def chain_from_refdata(asset, exch, n, step, expiry=None, name=None):
    rows, atm, exp = nc.live_options(asset, exch, n, step, expiry)
    e = datetime.strptime(str(exp), "%Y%m%d").date()
    ch = Chain(name or f"{asset} {e}", asset, exch, e, sorted(set(rows["K"])))
    ids = {int(r["ref_id"]): (float(r["K"]), str(r["option_type"])) for _, r in rows.iterrows()}
    return ch, ids


def run_live(a):
    client = nc.login(a.env)
    from nubra_python_sdk.ticker.websocketdata import NubraDataSocket
    from nubra_python_sdk.validation import MarketDataVersion

    df = nc.refdata()
    chains, route = [], {}  # ref_id -> (chain, K, type) or (chain, 'FUT')
    nifty, ids = chain_from_refdata("NIFTY", "NSE", a.strikes, 50, name="NIFTY weekly")
    chains.append(nifty)
    route.update({rid: (nifty, k, t) for rid, (k, t) in ids.items()})
    if a.conv:
        fut = nc.front_future("NIFTY", "NSE")
        fexp = int(fut["expiry"])
        mon, mids = (nifty, ids) if fexp == int(nifty.expiry.strftime("%Y%m%d")) else \
            chain_from_refdata("NIFTY", "NSE", a.strikes, 50, fexp, name="NIFTY month-end")
        if mon is not nifty:
            chains.append(mon)
            route.update({rid: (mon, k, t) for rid, (k, t) in mids.items()})
        mon.fut = {"b": np.nan, "a": np.nan, "bq": np.nan, "aq": np.nan, "ts": np.nan}
        route[int(fut["ref_id"])] = (mon, "FUT", None)
    if a.sensex:
        sx, sids = chain_from_refdata("SENSEX", "BSE", a.strikes, 100, name="SENSEX weekly")
        chains.append(sx)
        route.update({rid: (sx, k, t) for rid, (k, t) in sids.items()})
    for spec in [x for x in (a.month or "").split(",") if x.strip()]:
        # month-end chain + its future (boxes and conversions); 30 Dec: SENSEX monthly box Rs 300+ held up at 1-5 s
        # in the 16-22 Dec history, each day on one odd strike up to ~1,250 pts from spot -> ATM +-20 strikes
        asset, exch, step = spec.split(":")
        step = int(step)
        try:
            fut = nc.front_future(asset, exch)
            fexp = int(fut["expiry"])
            same = [c for c in chains if c.under == asset and int(c.expiry.strftime("%Y%m%d")) == fexp]
            if same and len(same[0].K) >= 2 * MONTH_STRIKES + 1:
                mc = same[0]
            else:
                old = same[0] if same else None  # weekly chain that already is the month-end one, but narrower
                mc, mids = chain_from_refdata(asset, exch, MONTH_STRIKES, step, fexp,
                                              name=old.name if old else f"{asset} monthly")
                if old is not None:
                    chains[chains.index(old)] = mc
                    mc.fut = old.fut
                    for r, v in list(route.items()):
                        if v[0] is old:
                            if v[1] == "FUT":
                                route[r] = (mc, "FUT", None)
                            else:
                                route.pop(r)
                else:
                    chains.append(mc)
                route.update({rid: (mc, k, t) for rid, (k, t) in mids.items()})
            if not mc.fut:
                mc.fut = {"b": np.nan, "a": np.nan, "bq": np.nan, "aq": np.nan, "ts": np.nan}
                route[int(fut["ref_id"])] = (mc, "FUT", None)
        except (Exception, SystemExit) as e:  # one missing chain must not stop the day's run
            print(f"month chain {spec}: {e}", flush=True)
    print("; ".join(f"{c.name}: {len(c.K)} strikes {c.K.min():.0f}-{c.K.max():.0f}" +
                    (" + future" if c.fut else "") for c in chains), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    day = datetime.now(IST).strftime("%Y-%m-%d")
    log = Logger(chains, a.thr, OUT / f"box-{day}.jsonl", ledger=LEDGER)
    eq = None
    if a.eq:
        from nubra_eq_paper import EqArb, load_pairs

        pairs = load_pairs([g.strip() for g in a.eq.split(",") if g.strip()])
        eq = EqArb(pairs, a.eq_thr, OUT / f"eq-{day}.jsonl")
        print(f"NSE-BSE positions adopted from an earlier run today: {eq.resume(day)}", flush=True)
        print(f"NSE-BSE stock pairs: {len(pairs)} ({a.eq}), signal at est net >= Rs {a.eq_thr:.0f}", flush=True)
    lock = threading.Lock()
    health = {"n": 0, "age": [], "eq_n": 0, "eq_age": []}

    def on_book(m):
        r = route.get(m.ref_id)
        if r is None and eq is None:
            return
        bid = m.bids[0] if m.bids else None
        ask = m.asks[0] if m.asks else None
        b = bid.price / 100 if bid and bid.price else np.nan
        s = ask.price / 100 if ask and ask.price else np.nan
        bq = bid.quantity if bid and bid.quantity else np.nan
        aq = ask.quantity if ask and ask.quantity else np.nan
        ts = float(m.timestamp or np.nan)
        if r is None:
            with lock:
                if eq.update(m.ref_id, b, s, bq, aq, ts):
                    health["eq_n"] += 1
                    tn = nc.to_ns(m.timestamp)
                    if tn:
                        health["eq_age"].append((time.time_ns() - tn) / 1e6)
            return
        with lock:
            ch, k, t = r
            if k == "FUT":
                ch.fut.update(b=b, a=s, bq=bq, aq=aq, ts=ts)
            else:
                ch.set_option(k, t, b, s, bq, aq, ts)
            health["n"] += 1
            tn = nc.to_ns(m.timestamp)
            if tn:
                health["age"].append((time.time_ns() - tn) / 1e6)

    sock = NubraDataSocket(client, on_orderbook_data=on_book, on_error=lambda e: print("socket error:", e),
                           on_connect=lambda m: print("connected:", m))
    sock.connect(version=MarketDataVersion.V2)
    sock.change_interval("orderbook", "100ms" if a.try_fast_orderbook else "1s")
    sock.change_orderbook_depth(1)
    sock.subscribe("orderbook", ref_ids=sorted(route))
    if eq is not None:  # stocks after the option chains, in batches, so a refusal cannot touch the boxes
        ids = sorted(eq.route)
        for k in range(0, len(ids), 200):
            time.sleep(0.5)
            sock.subscribe("orderbook", ref_ids=ids[k:k + 200])

    hh, mm = map(int, a.until.split(":"))
    end = datetime.now(IST).replace(hour=hh, minute=mm, second=0, microsecond=0).timestamp()
    next_h = time.time() + 60
    try:
        while time.time() < end:
            time.sleep(TICK)
            with lock:
                now = time.time_ns()
                for part in (log, eq):
                    if part is None:
                        continue
                    try:
                        part.tick(now)
                    except Exception:  # one bad tick must not end the day's run
                        traceback.print_exc()
            if time.time() >= next_h:
                next_h += 60
                with lock:
                    ages, n, eq_ages, eq_n = health["age"], health["n"], health["eq_age"], health["eq_n"]
                    health.update(n=0, age=[], eq_n=0, eq_age=[])
                line = {"t": datetime.now(IST).strftime("%H:%M"), "updates": n,
                        "age_ms_med": round(statistics.median(ages)) if ages else None, "signals": log.n_signals}
                if eq is not None:
                    line.update(eq_updates=eq_n, eq_age_ms_med=round(statistics.median(eq_ages)) if eq_ages else None,
                                eq_signals=eq.n_signals, eq_open=sum(1 for p in eq.pos.values() if p["state"] != "entering"))
                with open(OUT / f"box-{day}.health.jsonl", "a") as f:
                    f.write(json.dumps(line) + "\n")
                print(line, flush=True)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        log.close()
        if eq is not None:
            eq.close(time.time_ns())
        try:
            sock.close()
        except Exception:
            pass
    print(report(OUT / f"box-{day}.jsonl"))


def run_replay(a):
    """Dry run on the 1-second history: each second's quotes as one 'update'; checks every second."""
    import pandas as pd
    from nubra_to_parquet import PQ

    d = pd.read_parquet(PQ / "1s" / "nifty_opt" / f"{a.replay}.parquet",
                        columns=["ts", "kind", "expiry", "strike", "bid", "ask"])
    exp = pd.Timestamp(d["expiry"].iloc[0]).date()
    ch = Chain("NIFTY weekly (replay)", "NIFTY", "NSE", exp, sorted(set(d["strike"])))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"replay-{a.replay}.jsonl"
    ledger = OUT / f"replay-{a.replay}.ledger.jsonl"  # same format as the paper ledger, kept apart from the app
    path.unlink(missing_ok=True)
    ledger.unlink(missing_ok=True)
    log = Logger([ch], a.thr, path, ledger=ledger)
    t0 = pd.Timestamp(f"{a.replay} 09:15:15", tz="Asia/Kolkata")
    d = d[(d["ts"] >= t0) & (d["ts"] <= pd.Timestamp(f"{a.replay} 15:25", tz="Asia/Kolkata"))]
    for ts, g in d.groupby("ts", sort=True):
        tn = ts.value
        for r in g.itertuples():
            ch.set_option(r.strike, r.kind, r.bid, r.ask, 10**6, 10**6, tn)
        log.tick(tn)
    log.close()
    print(report(path))


def report(path: Path) -> str:
    rows = [json.loads(x) for x in open(path)] if path.exists() else []
    out = [f"{path.name}: {len(rows)} signals"]
    if not rows:
        return out[0]
    by = defaultdict(list)
    for r in rows:
        by[(r["chain"], r["kind"])].append(r)
    hdr = f"{'chain':<22} {'kind':<11} {'n':>5} {'net0 sum':>10} " + " ".join(
        f"{'+' + str(c) + 's sum':>10} {'>=0':>4}" for c in CHECKS) + f" {'lots med':>8} {'spread ms':>9} {'age ms':>7}"
    out.append(hdr)

    def line(name, kind, rs):
        cells = []
        for c in CHECKS:
            x = [r["after"].get(str(c)) for r in rs]
            v = [y if y is not None else 0.0 for y in x]
            cells.append(f"{sum(v):10,.0f} {np.mean([y is not None and y >= 0 for y in x]):4.0%}")
        med = lambda k: statistics.median([r[k] for r in rs if r.get(k) is not None] or [float("nan")])  # noqa
        return (f"{name:<22} {kind:<11} {len(rs):5d} {sum(r['net0'] for r in rs):10,.0f} " + " ".join(cells)
                + f" {med('lots'):8.0f} {med('spread_ms'):9.0f} {med('age_ms'):7.0f}")

    for (c, k), rs in sorted(by.items()):
        out.append(line(c, k, rs))
        sync = [r for r in rs if r.get("spread_ms") is not None and r["spread_ms"] <= 200]
        if sync and len(sync) < len(rs):
            out.append(line("  legs within 200 ms", k, sync))
    out.append("Sums are Rs for one lot a leg; a follow-up with a leg's quote gone counts 0.")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="PROD", choices=["PROD", "UAT"])
    ap.add_argument("--strikes", type=int, default=12, help="ATM +- this many strikes")
    ap.add_argument("--thr", type=float, default=100.0, help="net Rs a lot that counts as a signal")
    ap.add_argument("--until", default="15:30", help="IST stop time")
    ap.add_argument("--conv", action="store_true", help="month-end chain + front future: conversions / reversals")
    ap.add_argument("--sensex", action="store_true")
    ap.add_argument("--month", default="", help="month-end chains + futures, ASSET:EXCH:STEP list, e.g. SENSEX:BSE:100,BANKEX:BSE:100")
    ap.add_argument("--eq", default="", help="NSE-BSE stock-pair paper book: universe groups, e.g. large,mid,small")
    ap.add_argument("--eq-thr", type=float, default=100.0, help="stock pair: est net Rs (Rs 1 lakh a trade) to signal")
    ap.add_argument("--try-fast-orderbook", action="store_true", help="ask for 100 ms order book pushes")
    ap.add_argument("--replay", help="YYYY-MM-DD: dry run on the 1 s history instead of the live feed")
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()
    if a.report:
        print(report(a.report))
    elif a.replay:
        run_replay(a)
    else:
        run_live(a)


if __name__ == "__main__":
    main()
