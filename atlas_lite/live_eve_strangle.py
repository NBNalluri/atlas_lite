"""Live order layer for the SENSEX eve-close strangle: SHORT call + SHORT put, NRML on BSE (BFO), held overnight.

Operator's call 22 Dec 2026: an exception to the 15 Nov same-day rule for this one book (its tested edge is the overnight
hold). Built on live_straddle.py's design, with what a short, two-session position changes:

- Every order gets a unique tag, written to the ledger ("order_intent") BEFORE it is sent; if that write fails nothing
  is sent. Orders are sent and never waited on; each frame reads Kite's order book once and matches our orders by tag.
  Market orders with Kite's market protection, product NRML.
- What the book is short per leg = its own filled sells minus its own filled buys. It buys back at most that, less any
  hand buys seen today in the option, so it can never end up long. Kite's positions are NOT used to decide orders;
  they are only a cross-check (below).
- Kite's order book lists today's orders only. The eve day's sells are known from the ledger ("order_final" lines). On
  the first market frame of a later day (expiry morning) the book reads Kite's NRML net position for both options and
  compares it with what the ledger says it is short; any difference, or an order of ours whose outcome was never
  recorded, FREEZES the book (no orders at all) and raises manual_needed. The operator then handles it by hand.
- Orders only while BSE trades (09:15-15:29); overnight the book does nothing.
- Phases: entering (both sells sent; equal shorts -> holding, unequal -> exiting, none -> done), holding (per-leg stop:
  the option's last price at or above its sale price x (1 + stop) for STOP_CONFIRM_S -> buy that leg back; on expiry day
  at exit_at buy back everything), exiting (buy back exactly what is short; retries with backoff, manual_needed after
  MAX_BUYS). Done when nothing is short and nothing of ours is working.
- On expiry day from LATE_ALARM a leg still short raises manual_needed (BSE settles at 15:30). A frame on a day after the
  expiry with anything still short closes the trade as estimated (settled by the exchange) and raises manual_needed.
- P&L from the actual fills and Kite charges (NSE schedule; BSE's option charges are within ~0.003%).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from atlas_lite.kite_charges import kite_nfo_charges

TAG_PREFIX = "sxe"
PRODUCT = "NRML"
UNCERTAIN_LOST_S = 120.0
BOOK_ALARM_S = 180.0
MARK_EVERY_S = 60.0
WORKING_ALARM_S = 90.0
STOP_CONFIRM_S = 10.0
CANCEL_AFTER_S = 30.0
BUY_BACKOFF_S = (0.0, 5.0, 15.0, 60.0, 60.0)
MAX_BUYS = 5
MANUAL_RETRY_S = 120.0
MARKET_FROM, MARKET_UNTIL = "09:15", "15:29"  # orders only inside BSE's session (closes 15:30)
LATE_ALARM = "15:20"  # expiry day: a leg still short now needs a human
SETTLE_READ_UNTIL = "15:45"  # after the close: keep READING the order book (never sending) while an order of ours works
MISMATCH_CONFIRM_S = 60.0  # a position difference must last this long (several reads) before the book freezes
NOT_SENT = ("credentials:", "transport:ConnectError", "transport:ConnectTimeout")  # the request never reached Kite
FINAL = frozenset({"COMPLETE", "REJECTED", "CANCELLED", "CANCELED", "NOT_PLACED"})
LEGS = ("ce", "pe")


@dataclass
class Intent:
    tag: str
    leg: str
    side: str  # SELL (open) / BUY (cover)
    qty: int
    symbol: str
    sent_at: float
    day: str  # the day it was sent (Kite's order book lists only that day's orders)
    oid: str = ""
    send: str = ""  # "" unknown | ok | refused | uncertain
    returned_at: float = 0.0
    status: str = "SENT"
    filled: int = 0
    avg: float = 0.0
    seen: bool = False
    cancel_at: float = 0.0
    logged: tuple = ()

    @property
    def final(self) -> bool:
        return self.status in FINAL


@dataclass
class LiveShortStrangle:
    day: str  # entry (eve) day
    expiry: str
    ce_symbol: str
    pe_symbol: str
    qty: int
    log: Callable[[dict[str, Any]], dict[str, Any] | None]  # durable ledger append; None = write failed
    stop: float = 0.5
    tag_prefix: str = TAG_PREFIX
    phase: str = "entering"
    exit_reason: str = ""
    intents: list[Intent] = field(default_factory=list)
    seq: int = 0
    cover: set = field(default_factory=set)  # legs being bought back
    buys: dict[str, int] = field(default_factory=lambda: {"ce": 0, "pe": 0})
    next_buy_at: dict[str, float] = field(default_factory=lambda: {"ce": 0.0, "pe": 0.0})
    manual_needed: bool = False
    frozen: bool = False  # state could not be confirmed: no orders at all, a human takes over
    alarms: set = field(default_factory=set)
    last_ltp: dict[str, float] = field(default_factory=dict)
    hand: dict[str, int] = field(default_factory=lambda: {"ce": 0, "pe": 0})
    book_error: str = ""
    book_error_since: float = 0.0
    stop_since: dict[str, float] = field(default_factory=lambda: {"ce": 0.0, "pe": 0.0})
    checked_day: str = ""  # day the Kite position cross-check passed
    pos_error_since: float = 0.0  # positions call failing since (own timer: the order book read resets book_error_since)
    mismatch_since: float = 0.0
    marked_at: float = 0.0

    # ---- holdings ----
    def symbol(self, leg: str) -> str:
        return self.ce_symbol if leg == "ce" else self.pe_symbol

    def short(self, leg: str) -> int:
        """Units this book is short in the leg: its own filled sells minus its own filled buys."""
        return sum(i.filled if i.side == "SELL" else -i.filled for i in self.intents if i.leg == leg)

    def to_cover(self, leg: str) -> int:
        """What the book may buy back: its own short, less anything bought back by hand today (never go long)."""
        s = self.short(leg)
        return max(0, s - min(s, max(0, self.hand.get(leg, 0))))

    def sale_avg(self, leg: str) -> float:
        q = sum(i.filled for i in self.intents if i.leg == leg and i.side == "SELL")
        v = sum(i.filled * i.avg for i in self.intents if i.leg == leg and i.side == "SELL")
        return v / q if q else 0.0

    def stop_level(self, leg: str) -> float | None:
        a = self.sale_avg(leg)
        return round(a * (1 + self.stop), 2) if a > 0 else None

    def working(self, leg: str | None = None) -> list[Intent]:
        return [i for i in self.intents if not i.final and (leg is None or i.leg == leg)]

    def _alarm(self, key: str, why: str) -> None:
        if key in self.alarms:
            return
        self.alarms.add(key)
        self.manual_needed = True
        self.log({"event": "manual_needed", "key": key, "why": why})

    def _set_phase(self, phase: str, reason: str = "") -> None:
        self.phase = phase
        if reason:
            self.exit_reason = reason
        self.log({"event": "live_phase", "phase": phase, "reason": reason})

    # ---- orders ----
    def place(self, client: Any, leg: str, side: str, qty: int, today: str) -> bool:
        """Durable intent first, then send. False if the intent could not be written (nothing sent)."""
        self.seq += 1
        tag = f"{self.tag_prefix}{self.day[5:7]}{self.day[8:10]}{self.seq:02d}{leg}{'b' if side == 'BUY' else 's'}"
        it = Intent(tag=tag, leg=leg, side=side, qty=int(qty), symbol=self.symbol(leg), sent_at=time.time(), day=today)
        if self.log({"event": "order_intent", "tag": tag, "leg": leg, "side": side, "qty": it.qty, "symbol": it.symbol,
                     "sent_at": it.sent_at, "seq": self.seq, "day": today}) is None:
            self.seq -= 1
            return False
        self.intents.append(it)
        try:
            it.oid = str(client.place_market(symbol=it.symbol, transaction_type=side, qty=it.qty, product=PRODUCT,
                                             tag=tag) or "")
            it.send = "ok" if it.oid else "uncertain"
        except Exception as exc:  # noqa: BLE001 - whatever happened, the order book (by tag) decides
            it.send = "refused" if str(exc).startswith(("http_4",) + NOT_SENT) else "uncertain"
            self.log({"event": "order_send_error", "tag": tag, "error": str(exc), "send": it.send})
        it.returned_at = time.time()
        self.log({"event": "order_sent", "tag": tag, "order_id": it.oid, "send": it.send, "returned_at": it.returned_at})
        return True

    def refresh(self, client: Any, today: str) -> bool:
        """Read today's order book once; update today's intents by tag. False (decide nothing) if unreadable."""
        try:
            rows = client.list_orders()
        except Exception as exc:  # noqa: BLE001
            now = time.time()
            if not self.book_error_since:
                self.book_error_since = now
            self.book_error = str(exc)
            if now - self.book_error_since >= BOOK_ALARM_S:
                self._alarm("book_unreadable", f"order book unreadable for {BOOK_ALARM_S:.0f}s: {exc}")
            return False
        self.book_error, self.book_error_since = "", 0.0
        by_tag: dict[str, dict[str, Any]] = {}
        for r in rows:
            for t in [r.get("tag")] + list(r.get("tags") or []):
                if t:
                    by_tag[str(t)] = r
        ours = {it.tag for it in self.intents}
        for leg in LEGS:  # hand trades today in these options (any product), without one of our tags
            ts = self.symbol(leg).split(":", 1)[-1]
            net = 0
            for r in rows:
                rtags = {str(x) for x in [r.get("tag")] + list(r.get("tags") or []) if x}
                if str(r.get("tradingsymbol") or "") != ts or rtags & ours:
                    continue
                f = int(float(r.get("filled_quantity") or 0))
                net += f if str(r.get("transaction_type") or "").upper() == "BUY" else -f
            self.hand[leg] = net
            if net:
                self._alarm(f"hand:{leg}:{net}", f"hand trade in {ts}: net {net:+d} (the book buys back only its own)")
        now = time.time()
        for it in self.intents:
            if it.day != today:
                continue  # not in today's book: its state comes from the ledger (or the position cross-check)
            r = by_tag.get(it.tag)
            if r is not None:
                status = str(r.get("status") or "").upper() or "OPEN"
                filled = int(float(r.get("filled_quantity") or 0))
                if it.final and it.status != "NOT_PLACED" and status not in FINAL:
                    continue  # a stale book never moves a final order backwards
                it.seen = True
                it.oid = str(r.get("order_id") or it.oid)
                it.status = status
                it.filled = max(it.filled, filled) if it.status != "NOT_PLACED" else filled
                it.avg = float(r.get("average_price") or it.avg or 0.0)
            elif not it.seen and not it.final and self._never_placed(it, now):
                it.status = "NOT_PLACED"
            if not it.final and now - (it.returned_at or it.sent_at) >= WORKING_ALARM_S:
                self._alarm(f"working:{it.tag}", f"order {it.tag} still working after {WORKING_ALARM_S:.0f}s")
            state = (it.status, it.filled, it.avg)
            if it.final and state != it.logged:
                if self.log({"event": "order_final", "tag": it.tag, "status": it.status, "filled": it.filled,
                             "avg": it.avg, "order_id": it.oid}) is not None:
                    it.logged = state
        return True

    @staticmethod
    def _never_placed(it: Intent, now: float) -> bool:
        """Only a clean refusal, or a BUY long after an uncertain send. A SELL is never written off (selling again
        could double the short); an order that came back with an id waits for the book."""
        if it.send == "refused":
            return True
        if it.send == "ok" or it.side == "SELL":
            return False
        return it.returned_at > 0 and now - it.returned_at >= UNCERTAIN_LOST_S

    @staticmethod
    def _stuck_sell(it: Intent) -> bool:
        return (it.side == "SELL" and not it.seen and not it.oid and it.returned_at > 0
                and time.time() - it.returned_at >= UNCERTAIN_LOST_S)

    def _cancel_stale(self, client: Any, force: bool = False) -> None:
        now = time.time()
        for it in self.working():
            if not it.oid or now - it.cancel_at < CANCEL_AFTER_S:
                continue
            if force or now - it.sent_at >= CANCEL_AFTER_S:
                it.cancel_at = now
                try:
                    client.cancel(it.oid)
                    self.log({"event": "order_cancel_sent", "tag": it.tag, "order_id": it.oid})
                except Exception:  # noqa: BLE001 - it may have just finished: the book will tell
                    pass

    def cross_check(self, client: Any, today: str) -> bool:
        """First market frame of a day after the entry day: Kite's NRML net position must equal -short for both legs,
        and every order sent on an earlier day must have a recorded outcome. Otherwise freeze. False = not yet known."""
        unresolved = [i.tag for i in self.intents if i.day != today and not i.final]
        if unresolved:
            self.frozen = True
            self._alarm("unresolved", f"orders with no recorded outcome from an earlier day: {unresolved}")
            self.checked_day = today
            return True
        want = {leg: -self.short(leg) for leg in LEGS}
        try:
            net = {leg: int(client.net_position_qty(self.symbol(leg), product=PRODUCT)) for leg in LEGS}
        except Exception as exc:  # noqa: BLE001 - try again next frame
            now = time.time()
            if not self.pos_error_since:
                self.pos_error_since = now
            self.book_error = f"positions:{exc}"
            if now - self.pos_error_since < BOOK_ALARM_S:
                return False
            self._alarm("positions_unreadable", f"Kite positions unreadable for {BOOK_ALARM_S:.0f}s: {exc}")
            if any(a.startswith("hand:") for a in self.alarms):
                return False  # a hand trade was seen: the ledger alone cannot be trusted, keep waiting (manual)
            # Buying back only reduces risk: run the stops and the expiry close on the ledger's holdings.
            self.log({"event": "position_check", "day": today, "kite_net": None, "book_net": want, "skipped": True})
            self.checked_day = today
            return True
        self.pos_error_since = 0.0
        if net != want:
            now = time.time()
            self.mismatch_since = self.mismatch_since or now
            if now - self.mismatch_since < MISMATCH_CONFIRM_S:
                return False  # read again before deciding: one empty reply must not freeze the book
            self.log({"event": "position_check", "day": today, "kite_net": net, "book_net": want})
            self.checked_day = today
            self.frozen = True
            self._alarm("position_mismatch", f"Kite NRML net {net} vs this book {want}: frozen, handle by hand")
            return True
        self.mismatch_since = 0.0
        self.log({"event": "position_check", "day": today, "kite_net": net, "book_net": want})
        self.checked_day = today
        return True

    # ---- one frame ----
    def step(self, client: Any, *, ltps: dict[str, float | None], hm: str, today: str, trading_day: bool,
             exit_at: str) -> dict[str, Any] | None:
        """Advance one frame. Returns the finished result once done (else None)."""
        if today > self.expiry:  # contract settled while the engine was away
            if any(self.short(leg) > 0 for leg in LEGS):
                self._alarm("expired_short", "expiry passed with a leg still short: settled by the exchange")
            return self._finish("expired_unmanaged", estimated=True)
        if not trading_day or hm < MARKET_FROM or hm > MARKET_UNTIL:
            if trading_day and MARKET_UNTIL < hm <= SETTLE_READ_UNTIL and self.working():
                self.refresh(client, today)  # reads only: record how orders working at the close ended
            return None  # BSE closed: nothing to send
        for leg in LEGS:
            p = ltps.get(leg)
            if p and p > 0:
                self.last_ltp[leg] = float(p)
        if self.last_ltp and time.time() - self.marked_at >= MARK_EVERY_S:
            if self.log({"event": "live_mark", "day": today, "ltp": dict(self.last_ltp)}) is not None:
                self.marked_at = time.time()
        if not self.refresh(client, today):
            return None
        if today != self.day and self.checked_day != today and self.phase != "entering":
            if not self.cross_check(client, today):
                return None
        if self.frozen:
            return None
        self._cancel_stale(client)
        if self.phase == "entering":
            if today != self.day:  # sells still unresolved overnight: cannot happen after a clean eve
                self.frozen = True
                self._alarm("entering_next_day", "entry orders never resolved on the eve: frozen")
                return None
            if self.working():
                if hm >= "15:28":
                    self._cancel_stale(client, force=True)
                if not all(self._stuck_sell(i) for i in self.working()):
                    return None
                # A sell whose fate is unknown (no order id, not in the book): never resent, the filled legs bought back
                self._alarm("sell_unknown", "an entry sell's outcome is unknown: buying back what did fill")
                self.cover = set(LEGS)
                self._set_phase("exiting", "entry_incomplete")
            else:
                s = {leg: self.short(leg) for leg in LEGS}
                if all(v == 0 for v in s.values()):
                    if any(i.status == "NOT_PLACED" and i.send != "refused" for i in self.intents):
                        return None
                    return self._finish("entry_failed", estimated=False)
                if s["ce"] == s["pe"]:
                    self._set_phase("holding")
                else:
                    self.cover = set(LEGS)  # a leg whose sell fills late is bought back too
                    self._set_phase("exiting", "entry_incomplete")
        if self.phase == "holding":
            for leg in LEGS:
                if leg in self.cover or self.to_cover(leg) <= 0:
                    continue
                lvl, p = self.stop_level(leg), ltps.get(leg)
                if lvl and p and p >= lvl:
                    self.stop_since[leg] = self.stop_since[leg] or time.time()
                    if time.time() - self.stop_since[leg] >= STOP_CONFIRM_S:
                        self.cover.add(leg)
                        self.log({"event": "live_leg_stop", "leg": leg, "ltp": p, "stop_level": lvl})
                else:
                    self.stop_since[leg] = 0.0
            if today == self.expiry and hm >= exit_at:
                self.cover = set(LEGS)
                self._set_phase("exiting", "expiry_close")
            elif self.cover and all(leg in self.cover or self.short(leg) <= 0 for leg in LEGS):
                self._set_phase("exiting", "all_legs_stopped")
        if today == self.expiry and hm >= LATE_ALARM and any(self.to_cover(leg) > 0 for leg in LEGS):
            self._alarm(f"late:{today}", f"{LATE_ALARM} on expiry day and still short: check by hand")
        return self._cover_step(client, today)

    def _cover_step(self, client: Any, today: str) -> dict[str, Any] | None:
        now = time.time()
        for leg in sorted(self.cover):
            q = self.to_cover(leg)
            if q <= 0 or self.working(leg) or now < self.next_buy_at[leg]:
                continue
            if not self.place(client, leg, "BUY", q, today):
                continue
            self.buys[leg] += 1
            n = self.buys[leg]
            self.next_buy_at[leg] = now + (BUY_BACKOFF_S[n] if n < len(BUY_BACKOFF_S) else MANUAL_RETRY_S)
            if n >= MAX_BUYS:
                self._alarm(f"buys:{leg}", f"{leg} still short after {n} buy-backs")
        for leg in LEGS:
            if self.short(leg) < 0:
                self._alarm(f"long:{leg}", f"{leg} is LONG {-self.short(leg)} (a written-off buy filled): sell it by hand")
        if self.phase in ("holding", "exiting") and all(self.short(leg) <= 0 for leg in LEGS) and not self.working():
            if any(i.status == "NOT_PLACED" and i.send != "refused" for i in self.intents):
                self._alarm("written_off", "a buy-back written off after an uncertain send: watching")
                return None
            return self._finish(self.exit_reason or "covered", estimated=any(self.hand.values()))
        return None

    def _finish(self, reason: str, *, estimated: bool) -> dict[str, Any]:
        fills = [(i.avg, i.filled, "sell" if i.side == "SELL" else "buy") for i in self.intents if i.filled and i.avg]
        sold = sum(p * q for p, q, s in fills if s == "sell")
        bought = sum(p * q for p, q, s in fills if s == "buy")
        for leg in LEGS:  # still short (expired / handled by hand): valued at the last price seen, estimated
            q = self.short(leg)
            if q:  # still short (or long after a late fill): valued at the last price seen
                px = self.last_ltp.get(leg) or self.sale_avg(leg)
                if q > 0:
                    bought += q * px
                    fills.append((px, q, "buy"))
                else:
                    sold += -q * px
                    fills.append((px, -q, "sell"))
                estimated = True
        charges = round(float(kite_nfo_charges(fills)["total"]), 2) if fills else 0.0
        gross = round(sold - bought, 2)
        self.phase = "done"
        return {"reason": reason, "pnl": round(gross - charges, 2), "pnl_gross": gross, "charges": charges,
                "estimated": estimated, "credit": round(self.sale_avg("ce") + self.sale_avg("pe"), 2),
                "ce_sold": sum(i.filled for i in self.intents if i.leg == "ce" and i.side == "SELL"),
                "pe_sold": sum(i.filled for i in self.intents if i.leg == "pe" and i.side == "SELL")}

    def snapshot(self) -> dict[str, Any]:
        return {"phase": self.phase, "day": self.day, "expiry": self.expiry, "qty": self.qty,
                "legs": {leg: {"symbol": self.symbol(leg), "short": self.short(leg), "sale_avg": round(self.sale_avg(leg), 2),
                               "stop_level": self.stop_level(leg), "ltp": self.last_ltp.get(leg),
                               "covering": leg in self.cover} for leg in LEGS},
                "manual_needed": self.manual_needed, "frozen": self.frozen, "alarms": sorted(self.alarms),
                "book_error": self.book_error or None}

    # ---- restore ----
    @classmethod
    def restore(cls, start: dict[str, Any], events: list[dict[str, Any]],
                log: Callable[[dict[str, Any]], dict[str, Any] | None], today: str | None = None) -> "LiveShortStrangle":
        ls = cls(day=str(start["day"]), expiry=str(start["expiry"]), ce_symbol=str(start["ce_symbol"]),
                 pe_symbol=str(start["pe_symbol"]), qty=int(start["qty"]), log=log, stop=float(start.get("stop", 0.5)))
        by_tag: dict[str, Intent] = {}
        for ev in events:
            kind = ev.get("event")
            if kind == "order_intent":
                it = Intent(tag=str(ev["tag"]), leg=str(ev["leg"]), side=str(ev["side"]), qty=int(ev["qty"]),
                            symbol=str(ev["symbol"]), sent_at=float(ev.get("sent_at") or 0.0),
                            day=str(ev.get("day") or ls.day))
                ls.intents.append(it)
                by_tag[it.tag] = it
                ls.seq = max(ls.seq, int(ev.get("seq") or 0))
                if it.side == "BUY":
                    ls.buys[it.leg] += 1
            elif kind == "order_sent" and ev.get("tag") in by_tag:
                it = by_tag[ev["tag"]]
                it.oid = str(ev.get("order_id") or "")
                it.send = str(ev.get("send") or ("ok" if it.oid else "uncertain"))
                it.returned_at = float(ev.get("returned_at") or 0.0)
            elif kind == "order_final" and ev.get("tag") in by_tag:
                it = by_tag[ev["tag"]]
                it.status, it.filled, it.avg = str(ev["status"]), int(ev["filled"]), float(ev["avg"])
                it.oid, it.seen = str(ev.get("order_id") or it.oid), it.status != "NOT_PLACED"
                it.logged = (it.status, it.filled, it.avg)
            elif kind == "live_phase":
                ls.phase = str(ev.get("phase") or ls.phase)
                ls.exit_reason = str(ev.get("reason") or ls.exit_reason)
                if ls.phase == "exiting" and ls.exit_reason in ("expiry_close", "all_legs_stopped"):
                    ls.cover = set(LEGS)
            elif kind == "live_leg_stop":
                ls.cover.add(str(ev.get("leg")))
            elif kind == "live_mark":
                ls.last_ltp.update({k: float(v) for k, v in (ev.get("ltp") or {}).items() if v})
            elif kind == "position_check":
                ls.checked_day = str(ev.get("day") or "")
                if not ev.get("skipped") and ev.get("kite_net") != ev.get("book_net"):
                    ls.frozen = True
            elif kind == "manual_needed":
                ls.manual_needed = True
                ls.alarms.add(str(ev.get("key") or ev.get("why") or ""))
                if ev.get("key") in ("unresolved", "position_mismatch", "entering_next_day"):
                    ls.frozen = True
        if ls.phase == "exiting":
            ls.cover = set(LEGS)  # exiting buys back everything that is short
        now = time.time()
        if today is None:
            from datetime import datetime
            from zoneinfo import ZoneInfo
            today = datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat()
        for it in ls.intents:
            if not it.final and (it.send == "" or (it.send == "uncertain" and not it.returned_at)):
                it.send, it.returned_at = "uncertain", now
            if it.status == "NOT_PLACED" and it.send != "refused" and it.day == today:
                it.status, it.seen = "SENT", False  # a later listing may still show it: look again
        for leg in LEGS:
            sent = [i.sent_at for i in ls.intents if i.leg == leg and i.side == "BUY"]
            n = ls.buys[leg]
            if sent and n:
                ls.next_buy_at[leg] = max(sent) + (BUY_BACKOFF_S[n] if n < len(BUY_BACKOFF_S) else MANUAL_RETRY_S)
        return ls
