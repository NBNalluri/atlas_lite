"""NSE-BSE stock-pair paper book on Nubra's live order book (no orders). Hosted by nubra_box_paper.py (one login,
one socket): `--eq large,mid,small` picks the pairs from data/arb_universe.json (ISIN-matched in Nubra's refdata).

Every tick (100 ms), per pair, with the latest best bid / ask on both exchanges:
  gap A = BSE bid - NSE ask (buy NSE, sell BSE);  gap B = NSE bid - BSE ask (buy BSE, sell NSE)
  size  = Rs 1 lakh of the stock (shares = 100000 // first NSE ask seen), as in the Nov study and nubra_arb_nse_bse.py
  est   = gap x shares - charges of all four orders (nubra_kit.eq_order, unwound at the same prices)
A signal (est >= thr, no position open in that stock) is paper-filled FILL_AFTER s later at the quotes then showing
(buy at the ask, sell at the bid; the fill happens whatever the gap is by then). Exit: the first tick the unwind (sell
where bought at its bid, buy back where sold at its ask) is >= 0 is filled FILL_AFTER s later at the quotes then; at
15:15 everything still open is closed at the quotes. P&L = both legs both ways x shares - the four orders' charges.
Ledger (atlas_lite Trades tab, book arb_eq): data/paper_arb_eq.jsonl, open at the entry fill, close at the exit.
Signals: data/nubra/boxpaper/eq-<day>.jsonl (gap as seen and 0.1 / 0.5 / 1 / 2 s later, shares offered at the four
quotes, NSE-BSE quote time difference, whether the trade was taken).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

import nubra_common as nc
import nubra_kit as nk

IST = ZoneInfo("Asia/Kolkata")
LEDGER = nc.NUBRA_DIR.parent / "paper_arb_eq.jsonl"
NOTIONAL = 100_000.0
FILL_AFTER = 1.0
CHECKS = (0.1, 0.5, 1.0, 2.0)
LAST_ENTRY, FLAT_AT = (15, 10), (15, 15)
FIRST_ENTRY = (9, 15)  # pre-open quotes (the logger starts 09:13) cannot be filled: 85 such paper trades 23-29 Dec 'won' +Rs 91k


def charges4(buy, sell, out_sell, out_buy, qty, bx, sx):
    return (nk.eq_order(buy, qty, "buy", bx) + nk.eq_order(sell, qty, "sell", sx)
            + nk.eq_order(out_sell, qty, "sell", bx) + nk.eq_order(out_buy, qty, "buy", sx))


def load_pairs(groups: list[str]):
    """NSE symbol -> (NSE ref_id, BSE ref_id, group) for the chosen universe groups."""
    uni = json.loads((nc.ROOT / "data" / "arb_universe.json").read_text())
    want = {e["nse"]: g for g in groups for e in uni.get(g, [])}
    pairs = nc.nse_bse_pairs(sorted(want))
    return {s: (int(n["ref_id"]), int(b["ref_id"]), want[s]) for s, (n, b) in pairs.items()}


class EqArb:
    def __init__(self, pairs: dict, thr: float, signals_path: Path, ledger: Path | None = LEDGER):
        self.syms = sorted(pairs)
        self.group = [pairs[s][2] for s in self.syms]
        self.route = {}
        for i, s in enumerate(self.syms):
            self.route[pairs[s][0]] = (i, "N")
            self.route[pairs[s][1]] = (i, "B")
        n = len(self.syms)
        self.q = {f: np.full(n, np.nan) for f in
                  ("Nb", "Na", "Bb", "Ba", "Nbq", "Naq", "Bbq", "Baq", "Nts", "Bts")}
        self.qty = np.zeros(n, int)
        self.thr, self.signals_path, self.ledger = thr, signals_path, ledger
        self.pos: dict[int, dict] = {}  # i -> open position (or pending entry / exit)
        self.pending: list = []  # signal records waiting for their follow-up reads
        self.n_signals = self.n_updates = 0

    def resume(self, day: str) -> int:
        """Adopt today's positions a stopped run left open in the ledger; the normal exit rule then closes them."""
        if self.ledger is None or not self.ledger.exists():
            return 0
        idx, last = {s: i for i, s in enumerate(self.syms)}, {}
        for line in self.ledger.read_text().splitlines():
            r = json.loads(line)
            if r.get("day") == day and r.get("event") in ("open", "close"):
                last[r["symbol"]] = r
        for sym, r in last.items():
            name, _, side = sym.partition(" ")
            if r["event"] != "open" or name not in idx:
                continue
            lg = r["legs"]
            self.pos[idx[name]] = {"state": "open", "side": "A" if side.startswith("buy NSE") else "B", "qty": r["qty"],
                                   "signal": "earlier run", "est": float("nan"), "buy": lg["buy"], "sell": lg["sell"],
                                   "bx": lg["buy_exch"], "sx": lg["sell_exch"], "opened": r["ts"]}
        return len(self.pos)

    def update(self, ref_id, bid, ask, bq, aq, ts) -> bool:
        r = self.route.get(ref_id)
        if r is None:
            return False
        i, ex = r
        q = self.q
        q[ex + "b"][i], q[ex + "a"][i], q[ex + "bq"][i], q[ex + "aq"][i], q[ex + "ts"][i] = bid, ask, bq, aq, ts
        if ex == "N" and self.qty[i] == 0 and np.isfinite(ask) and ask > 0:
            self.qty[i] = int(NOTIONAL // ask)
        self.n_updates += 1
        return True

    # quotes for a side: (buy px, sell px, unwind sell px, unwind buy px, buy exch, sell exch)
    def legs(self, i, side):
        q = self.q
        if side == "A":
            return q["Na"][i], q["Bb"][i], q["Nb"][i], q["Ba"][i], "NSE", "BSE"
        return q["Ba"][i], q["Nb"][i], q["Bb"][i], q["Na"][i], "BSE", "NSE"

    def tick(self, now_ns):
        q = self.q
        t = datetime.fromtimestamp(now_ns / 1e9, IST)
        hm = (t.hour, t.minute)
        ok = np.isfinite(q["Na"]) & np.isfinite(q["Nb"]) & np.isfinite(q["Ba"]) & np.isfinite(q["Bb"]) \
            & (q["Na"] > 0) & (q["Nb"] > 0) & (q["Ba"] > 0) & (q["Bb"] > 0) & (self.qty > 0)
        gA, gB = q["Bb"] - q["Na"], q["Nb"] - q["Ba"]
        # follow-up reads of earlier signals
        still = []
        for rec, due in self.pending:
            while due and now_ns >= rec["_t0"] + int(due[0] * 1e9):
                c = due.pop(0)
                i, side = rec["_i"], rec["_side"]
                g = (gA if side == "A" else gB)[i]
                rec["gap_after"][str(c)] = round(float(g), 2) if ok[i] else None
            if due:
                still.append((rec, due))
            else:
                self.write_signal(rec)
        self.pending = still
        # positions: due fills, exits
        for i, p in list(self.pos.items()):
            if p["state"] == "entering" and now_ns >= p["fill_ns"]:
                self.fill_entry(i, p, t)
            elif p["state"] == "open":
                unwind = (gB if p["side"] == "A" else gA)[i]
                if hm >= FLAT_AT:
                    self.fill_exit(i, p, t, "15:15 flat")
                elif ok[i] and unwind >= 0:
                    p.update(state="exiting", fill_ns=now_ns + int(FILL_AFTER * 1e9), seen_unwind=float(unwind))
            elif p["state"] == "exiting" and now_ns >= p["fill_ns"]:
                self.fill_exit(i, p, t, f"gap reversed (unwind {p['seen_unwind']:+.2f} seen), filled {FILL_AFTER:g} s later")
        if hm >= LAST_ENTRY or hm < FIRST_ENTRY:
            return
        # new signals
        for side, g in (("A", gA), ("B", gB)):
            for i in np.flatnonzero(ok & (g > 0)):
                if i in self.pos:
                    continue
                qty = int(self.qty[i])
                buy, sell, osell, obuy, bx, sx = self.legs(i, side)
                est = g[i] * qty - charges4(buy, sell, sell, buy, qty, bx, sx)
                if est < self.thr:
                    continue
                tsn = [nc.to_ns(int(x)) for x in (q["Nts"][i], q["Bts"][i]) if np.isfinite(x) and x > 0]
                bq_, sq_ = (q["Naq"][i], q["Bbq"][i]) if side == "A" else (q["Baq"][i], q["Nbq"][i])
                rec = {"_t0": now_ns, "_i": i, "_side": side, "t": t.strftime("%H:%M:%S.%f")[:-3],
                       "symbol": self.syms[i], "group": self.group[i],
                       "side": "buy NSE / sell BSE" if side == "A" else "buy BSE / sell NSE",
                       "qty": qty, "buy": float(buy), "sell": float(sell), "gap": round(float(g[i]), 2),
                       "est_net": round(float(est), 1),
                       "offered": [None if not np.isfinite(x) else int(x) for x in (bq_, sq_)],
                       "nse_bse_ms": abs(tsn[0] - tsn[1]) / 1e6 if len(tsn) == 2 else None, "gap_after": {}}
                self.pending.append((rec, list(CHECKS)))
                self.n_signals += 1
                self.pos[i] = {"state": "entering", "side": side, "qty": qty, "signal": rec["t"], "est": rec["est_net"],
                               "fill_ns": now_ns + int(FILL_AFTER * 1e9)}

    def fill_entry(self, i, p, t):
        buy, sell, _, _, bx, sx = self.legs(i, p["side"])
        if not (np.isfinite(buy) and np.isfinite(sell) and buy > 0 and sell > 0):
            self.pos.pop(i)
            self.ledger_write({"event": "skip", **self.base(i, p, t), "reason": f"signal {p['signal']} est +Rs {p['est']:.0f}; "
                               f"a quote was gone {FILL_AFTER:g} s later: no fill"})
            return
        p.update(state="open", buy=float(buy), sell=float(sell), bx=bx, sx=sx, opened=t.isoformat())
        self.ledger_write({"event": "open", **self.base(i, p, t), "entry": round(float(sell - buy), 2),
                           "legs": {"buy": p["buy"], "sell": p["sell"], "buy_exch": bx, "sell_exch": sx},
                           "reason": f"signal {p['signal']} est +Rs {p['est']:.0f}; filled {FILL_AFTER:g} s later"})

    def fill_exit(self, i, p, t, why):
        _, _, osell, obuy, bx, sx = self.legs(i, p["side"])
        osell = float(osell) if np.isfinite(osell) and osell > 0 else p["buy"]  # quote gone: flat at entry prices
        obuy = float(obuy) if np.isfinite(obuy) and obuy > 0 else p["sell"]
        qty = p["qty"]
        gross = (p["sell"] - p["buy"] + osell - obuy) * qty
        ch = charges4(p["buy"], p["sell"], osell, obuy, qty, bx, sx)
        self.pos.pop(i)
        self.ledger_write({"event": "close", **self.base(i, p, t), "entry": round(p["sell"] - p["buy"], 2),
                           "exit": round(osell - obuy, 2), "pnl": round(gross - ch, 2), "pnl_known": True,
                           "charges": round(ch, 2), "opened_at_fill": p.get("opened"), "reason": why})

    def base(self, i, p, t):
        return {"ts": t.isoformat(), "day": t.strftime("%Y-%m-%d"), "strategy": "arb_eq", "book": "arb_eq",
                "symbol": f"{self.syms[i]} {'buy NSE / sell BSE' if p['side'] == 'A' else 'buy BSE / sell NSE'}",
                "group": self.group[i], "qty": p["qty"], "live_orders": False}

    def ledger_write(self, row):
        if self.ledger is None:
            return
        with open(self.ledger, "a") as f:
            f.write(json.dumps(row) + "\n")

    def write_signal(self, rec):
        with open(self.signals_path, "a") as f:
            f.write(json.dumps({k: v for k, v in rec.items() if not k.startswith("_")}) + "\n")

    def close(self, now_ns):
        t = datetime.fromtimestamp(now_ns / 1e9, IST)
        for i, p in list(self.pos.items()):
            if p["state"] in ("open", "exiting"):
                self.fill_exit(i, p, t, "logger stopped: closed at the last quotes")
            else:
                self.pos.pop(i)
        for rec, _ in self.pending:
            self.write_signal(rec)
        self.pending = []
