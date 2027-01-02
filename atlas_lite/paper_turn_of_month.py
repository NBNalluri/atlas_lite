"""Turn of the month: long NIFTY over the month's turn, paper only, never live.

Operator's call, 2 Jan 2027 ("add turn of month paper book"), after research/scripts/calendar_effects.py (NIFTY daily
closes 1995 - Dec 2026, long close of day -2 -> close of day +3, 0.05% a round trip): 1995-2012 +0.79% a month over
the average days (t 3.3); 2013-26 only +0.21% (t 1.4), net of cost +0.36% a month (t 2.3, about Rs 5.8k a lot) of
which about 0.25% is the index's normal drift. A weak lead, not a pass.

Rule: at 15:25-15:29 on the second-last NSE trading day of the month (day -2), buy LOTS lots of NIFTY; sell at
15:25-15:29 on the third trading day of the next month (day +3). Priced on the NIFTY index as a futures proxy (no
futures roll to manage; the basis changes little in 5 days), cost 0.05% of the notional a round trip, as in the test.
The day count uses the NSE holiday list (agent_gates.NSE_HOLIDAYS). A missed entry window skips the month; a missed
exit (app down) sells at the next price seen, reason 'late_exit'.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from atlas_lite.agent_gates import NSE_HOLIDAYS
from atlas_lite.log_util import get_logger
from atlas_lite.metrics import IST

STRATEGY = "turn_of_month"
LEDGER_NAME = "paper_turn_of_month.jsonl"
NAME = "Turn of the month · long NIFTY day −2 → +3 · 1 lot"
LOTS = 1
ENTRY_FROM, ENTRY_TO = "15:25", "15:29"
COST = 0.0005  # of the notional, a round trip (futures brokerage, STT, fees, a tick)


def paper_turn_of_month_enabled() -> bool:
    return os.environ.get("ATLAS_LITE_PAPER_TURN_OF_MONTH", "1").strip().lower() in ("1", "true", "yes")


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d.isoformat() not in NSE_HOLIDAYS


def month_trading_days(y: int, m: int) -> list[date]:
    d, out = date(y, m, 1), []
    while d.month == m:
        if is_trading_day(d):
            out.append(d)
        d += timedelta(days=1)
    return out


def entry_day(y: int, m: int) -> date:
    """Day -2: the second-last trading day of the month."""
    return month_trading_days(y, m)[-2]


def exit_day_after(entry: date) -> date:
    """Day +3: the third trading day of the month after the entry's month."""
    y, m = (entry.year + 1, 1) if entry.month == 12 else (entry.year, entry.month + 1)
    return month_trading_days(y, m)[2]


@dataclass
class PaperTurnOfMonth:
    path: Path
    lot_size: int = 65
    lots: int = LOTS
    strategy: str = STRATEGY
    name: str = NAME
    position: dict[str, Any] | None = None
    closed: list[dict[str, Any]] = field(default_factory=list)
    last_event: dict[str, Any] | None = None
    last_spot: float | None = None
    _log: Any = field(default_factory=lambda: get_logger("atlas_lite.paper_turn_of_month"), repr=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.is_file() else []
        except OSError:
            lines = []
        for line in lines:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("event") == "open":
                self.position = ev
            elif ev.get("event") == "close":
                self.position = None
                self.closed.append(ev)
            self.last_event = ev

    def _append(self, ev: dict[str, Any]) -> dict[str, Any] | None:
        ev.setdefault("strategy", self.strategy)
        ev.setdefault("live_orders", False)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev, separators=(",", ":")) + "\n")
        except OSError as exc:
            self._log.warning("turn_of_month ledger write failed: %s", exc)
            return None
        self.last_event = ev
        return ev

    def on_tick(self, *, now: datetime, spot: float | None) -> dict[str, Any] | None:
        if not spot:
            return None
        self.last_spot = float(spot)
        today, hm = now.date(), now.strftime("%H:%M")
        if self.position is not None:
            due = date.fromisoformat(str(self.position["exit_day"]))
            if (today == due and hm >= ENTRY_FROM) or today > due:
                return self._close(now, float(spot), "day_plus_3" if today == due else "late_exit")
            return None
        if not is_trading_day(today) or not (ENTRY_FROM <= hm <= ENTRY_TO):
            return None
        if today != entry_day(today.year, today.month):
            return None
        if any(str(c.get("entry_day")) == today.isoformat() for c in self.closed[-3:]):
            return None  # already traded this turn
        qty = int(self.lot_size) * max(1, int(self.lots))
        return self._open(now, float(spot), qty, today)

    def _open(self, now: datetime, spot: float, qty: int, today: date) -> dict[str, Any] | None:
        ex = exit_day_after(today)
        ev = self._append({"event": "open", "ts": now.isoformat(), "opened_at": now.isoformat(), "day": today.isoformat(),
                           "entry_day": today.isoformat(),
                           "exit_day": ex.isoformat(), "symbol": "NSE:NIFTY 50 (futures proxy)", "side": "long",
                           "qty": qty, "lots": self.lots, "entry": round(spot, 2),
                           "reason": f"day -2 of {today:%b %Y}: long to the close of day +3 ({ex.isoformat()})"})
        if ev is not None:
            self.position = ev
        return ev

    def _close(self, now: datetime, spot: float, why: str) -> dict[str, Any] | None:
        pos = self.position
        assert pos is not None
        qty, entry = int(pos["qty"]), float(pos["entry"])
        gross = round((spot - entry) * qty, 2)
        charges = round(COST * (entry + spot) / 2 * qty, 2)
        ev = self._append({"event": "close", "ts": now.isoformat(), "opened_at": pos.get("opened_at") or pos.get("ts"),
                           "day": now.date().isoformat(),
                           "entry_day": pos.get("entry_day"), "exit_day": pos.get("exit_day"),
                           "symbol": pos.get("symbol"), "side": "long", "qty": qty, "entry": entry,
                           "exit": round(spot, 2), "pts": round(spot - entry, 2), "pnl_gross": gross,
                           "charges": charges, "pnl": round(gross - charges, 2), "reason": why})
        if ev is not None:
            self.position = None
            self.closed.append(ev)
        return ev

    def snapshot(self) -> dict[str, Any]:
        now = datetime.now(IST).date()  # the container clock is UTC; session days are IST
        nxt = entry_day(now.year, now.month)
        if nxt < now or (self.closed and str(self.closed[-1].get("entry_day")) == nxt.isoformat()):
            y, m = (now.year + 1, 1) if now.month == 12 else (now.year, now.month + 1)
            nxt = entry_day(y, m)
        pos = None
        if self.position is not None:
            pos = {k: self.position.get(k) for k in ("entry_day", "exit_day", "qty", "entry")}
            if self.last_spot:
                pos["spot"] = self.last_spot
                pos["open_pnl"] = round((self.last_spot - float(self.position["entry"])) * int(self.position["qty"]))
        pnls = [float(c.get("pnl") or 0) for c in self.closed]
        return {"ok": True, "mode": "paper", "enabled": True, "live_orders": False, "book": self.strategy,
                "name": self.name, "position": pos, "trades": len(pnls), "realized_total": round(sum(pnls), 2),
                "won": sum(1 for p in pnls if p > 0), "last_trade": self.closed[-1] if self.closed else None,
                "next_entry": None if self.position is not None else nxt.isoformat(),
                "window": (f"long {self.lots} lot NIFTY (index as futures proxy) at {ENTRY_FROM}-{ENTRY_TO} on the month's "
                           f"second-last trading day, out at {ENTRY_FROM} on the third trading day of the next month · "
                           f"cost {COST:.2%} a round trip · backtest 2013-26 +0.36% a month net (≈ ₹5.8k a lot), mostly drift")}
