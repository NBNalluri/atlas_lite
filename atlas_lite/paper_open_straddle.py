"""Opening straddle fade: sell the NIFTY ATM straddle at 09:15:15, buy it back at 09:20. Paper only, never live.

Operator's call, 2 Jan 2027 ("a paper book for the opening straddle decay .. 50 lots on NIFTY"), after
research/scripts/open_print_scalp_ticks.py (app depth recordings, 32 days 11 Nov 2026 - 1 Jan 2027, real bid / ask):
the ATM straddle mid falls ~7 pts on average in the first 5 minutes; selling at the first bid at or after 09:15:15 and
buying back at the ask 5 minutes later made +Rs 237 a lot a trade (t 1.55, 30 days), selling at 09:15:00 sharp lost
(the first seconds are wild). 5 of 75 variants passed in that test, about what chance gives: a LEAD, built to collect
live days. Short options: an opening jump of 1-2% costs far more than the ~7 pts the trade aims for.

Rule, every NSE trading day (expiry days included, as in the test):
  09:15:15-09:15:45  sell LOTS lots of the CE and the PE at the strike nearest NIFTY spot, each at its bid (both legs
                     need a two-sided quote, spread <= MAX_SPREAD); none by 09:15:45 -> no trade today.
  09:20:00           buy both back at the ask (last traded price if an ask is missing; forced at 09:25 on the LTP).
No stop (the test held 300 s with none). Charges as the other books (exchange + broker, at the traded size).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from atlas_lite.agent_gates import NSE_HOLIDAYS
from atlas_lite.kite_charges import kite_nfo_charges
from atlas_lite.metrics import depth_fill, quote_ltp
from atlas_lite.instruments import round_atm_strike

STRATEGY = "open_straddle_fade"
LEDGER_NAME = "paper_open_straddle_fade.jsonl"
NAME = "Opening straddle fade · sell ATM 09:15:15 → buy back 09:20 · 50 lots"
LOTS = 50
ENTRY_FROM, ENTRY_TO = "09:15:15", "09:15:45"
EXIT_AT, FORCE_AT = "09:20:00", "09:25:00"
MAX_SPREAD = 3.0


def paper_open_straddle_enabled() -> bool:
    return os.environ.get("ATLAS_LITE_PAPER_OPEN_STRADDLE", "1").strip().lower() in ("1", "true", "yes")


def chain_symbol(ce_symbol: str, atm: int, strike: int, side: str) -> str:
    return f"{ce_symbol[: -(len(str(atm)) + 2)]}{int(strike)}{side}"


def _quote(book: Any, sym: str) -> tuple[float | None, float | None, float | None]:
    q = book.get(sym) or {}
    b, a = q.get("bid"), q.get("ask")
    return (float(b) if b else None), (float(a) if a else None), quote_ltp(q)


@dataclass
class PaperOpenStraddle:
    path: Path
    lot_size: int = 65
    lots: int = LOTS
    strategy: str = STRATEGY
    name: str = NAME
    day: str = ""
    position: dict[str, Any] | None = None
    traded_today: bool = False
    last_reject: str | None = None
    last_trade: dict[str, Any] | None = None
    trades_total: int = 0
    realized_total: float = 0.0
    won_total: int = 0

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        for ev in self._events():
            if ev.get("event") == "open":
                self.position = ev  # held until a close follows it, whatever the day (restart-safe)
            elif ev.get("event") == "close":
                self.position = None
                self.trades_total += 1
                self.realized_total += float(ev.get("pnl") or 0)
                self.won_total += float(ev.get("pnl") or 0) > 0
                self.last_trade = ev
        self.realized_total = round(self.realized_total, 2)

    def _events(self) -> list[dict[str, Any]]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.is_file() else []
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def _append(self, ev: dict[str, Any]) -> dict[str, Any] | None:
        ev = {"strategy": self.strategy, "mode": "paper", "live_orders": False, **ev}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev, separators=(",", ":"), default=str) + "\n")
        except OSError:
            return None
        return ev

    def _new_day(self, today: str) -> None:
        if self.day == today:
            return
        # An unclosed short is never dropped at a day change: it stays in `position` (from __post_init__ or the
        # day it opened) until a close is written; on_tick buys it back at the next chance ('late_exit').
        self.day, self.traded_today, self.last_reject = today, False, None
        for ev in self._events():  # a late buy-back of an earlier day's short does not use up today's trade
            if ev.get("day") != today:
                continue
            k = ev.get("event")
            if k in ("open", "skip") or (k == "close" and str(ev.get("open_day") or today) == today):
                self.traded_today = True

    def on_tick(self, *, now: datetime, spot: float | None, atm: int | None, ce_symbol: str | None,
                book: Any) -> dict[str, Any] | None:
        """Called every second 09:15-09:26 (and all market hours while a short is held) with NIFTY spot, the feed's ATM
        strike / CE symbol and the quote book."""
        today, hms = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")
        self._new_day(today)
        if self.position is not None:
            late = str(self.position.get("day") or "") != today
            if late or hms >= EXIT_AT:  # a short left from an earlier day (missed buy-back) goes at once
                return self._close(now, book, force=late or hms >= FORCE_AT, late=late)
            return None
        if self.traded_today or now.weekday() >= 5 or today in NSE_HOLIDAYS:
            return None
        if hms > ENTRY_TO:
            self.traded_today = True
            return self._append({"event": "skip", "ts": now.isoformat(), "day": today,
                                 "reason": f"no two-sided straddle quote by {ENTRY_TO}: {self.last_reject or 'no data'}"})
        if hms < ENTRY_FROM:
            return None
        if not spot or not atm or not ce_symbol:
            self.last_reject = "no NIFTY spot / option symbols yet"
            return None
        K = round_atm_strike(float(spot), 50)
        ce_sym, pe_sym = chain_symbol(ce_symbol, int(atm), K, "CE"), chain_symbol(ce_symbol, int(atm), K, "PE")
        (cb, ca, _), (pb, pa, _) = _quote(book, ce_sym), _quote(book, pe_sym)
        if not (cb and ca and pb and pa) or ca < cb or pa < pb:
            self.last_reject = f"{K} straddle not quoted on both sides"
            return None
        if ca - cb > MAX_SPREAD or pa - pb > MAX_SPREAD:
            self.last_reject = f"{K} spread too wide (CE {ca - cb:.2f}, PE {pa - pb:.2f})"
            return None
        qty = int(self.lot_size) * max(1, int(self.lots))
        cb = depth_fill(book.get(ce_sym), qty, "sell") or cb  # 50 lots: walk the visible bids
        pb = depth_fill(book.get(pe_sym), qty, "sell") or pb
        ev = self._append({"event": "open", "ts": now.isoformat(), "opened_at": now.isoformat(), "day": today,
                           "side": "short", "strike": K, "symbol": f"{K} straddle (short CE + PE)",
                           "ce_symbol": ce_sym, "pe_symbol": pe_sym, "ce_fill": cb, "pe_fill": pb,
                           "credit": round(cb + pb, 2), "qty": qty, "lots": self.lots, "nifty": round(float(spot), 2),
                           "reason": f"sell the {K} straddle at the bids {cb} + {pb}, buy back at {EXIT_AT[:5]}"})
        if ev is not None:
            self.position, self.traded_today = ev, True
        return ev

    def _close(self, now: datetime, book: Any, *, force: bool, late: bool = False) -> dict[str, Any] | None:
        pos = self.position
        assert pos is not None
        (_, ca, cl), (_, pa, pl) = _quote(book, pos["ce_symbol"]), _quote(book, pos["pe_symbol"])
        q0 = int(pos["qty"])
        if ca:
            ca = depth_fill(book.get(pos["ce_symbol"]), q0, "buy") or ca  # walk the visible asks
        if pa:
            pa = depth_fill(book.get(pos["pe_symbol"]), q0, "buy") or pa
        ce_out, pe_out = ca or (cl if force else None), pa or (pl if force else None)
        if ce_out is None or pe_out is None:
            self.last_reject = "waiting for an ask to buy back"
            return None
        q = int(pos["qty"])
        ce_in, pe_in = float(pos["ce_fill"]), float(pos["pe_fill"])
        gross = round((ce_in - ce_out + pe_in - pe_out) * q, 2)
        ch = kite_nfo_charges([(ce_in, q, "sell"), (pe_in, q, "sell"), (ce_out, q, "buy"), (pe_out, q, "buy")])["total"]
        pnl = round(gross - ch, 2)
        ev = self._append({"event": "close", "ts": now.isoformat(), "opened_at": pos.get("opened_at") or pos.get("ts"),
                           "day": self.day, "open_day": pos.get("day"), "side": "short",
                           "symbol": pos.get("symbol") or f"{pos.get('strike')} straddle (short CE + PE)",
                           "strike": pos.get("strike"), "entry": pos.get("credit"), "exit": round(ce_out + pe_out, 2),
                           "qty": q, "ce_fill": ce_in, "pe_fill": pe_in, "ce_exit": ce_out, "pe_exit": pe_out,
                           "credit": pos.get("credit"), "debit": round(ce_out + pe_out, 2),
                           "pts": round(ce_in + pe_in - ce_out - pe_out, 2), "pnl_gross": gross,
                           "charges": round(ch, 2), "pnl": pnl,
                           "reason": "late_exit" if late else ("exit_0920" if ca and pa else "forced_ltp")})
        if ev is not None:
            self.position = None
            self.trades_total += 1
            self.realized_total = round(self.realized_total + pnl, 2)
            self.won_total += pnl > 0
            self.last_trade = ev
        return ev

    def snapshot(self, book: Any | None = None) -> dict[str, Any]:
        pos = None
        if self.position is not None:
            p = self.position
            pos = {k: p.get(k) for k in ("strike", "ce_fill", "pe_fill", "credit", "qty", "ts")}
            if book is not None:
                (_, ca, _), (_, pa, _) = _quote(book, p["ce_symbol"]), _quote(book, p["pe_symbol"])
                if ca and pa:
                    pos["debit_now"] = round(ca + pa, 2)
                    pos["open_pnl"] = round((float(p["credit"]) - ca - pa) * int(p["qty"]))
        return {"ok": True, "mode": "paper", "enabled": True, "live_orders": False, "book": self.strategy,
                "name": self.name, "day": self.day, "position": pos, "traded_today": self.traded_today,
                "last_reject": self.last_reject, "last_trade": self.last_trade, "trades": self.trades_total,
                "won": self.won_total, "realized_total": self.realized_total,
                "window": (f"sell {self.lots} lots of the NIFTY ATM CE + PE at the bids {ENTRY_FROM}-{ENTRY_TO}, buy back at "
                           f"the asks at {EXIT_AT[:5]} · no stop · every trading day · tick test 30 days: +₹237 a lot a "
                           "trade (t 1.55), a lead; an opening jump can cost far more")}
