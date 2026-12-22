"""Live SENSEX eve-close strangle: real NRML sells at 15:25 the session before expiry, held overnight."""

from __future__ import annotations

import json
import math
from datetime import date, datetime
from pathlib import Path

import pytest

import atlas_lite.live_eve_strangle as L
from atlas_lite.live_eve_strangle import LiveShortStrangle
from atlas_lite.paper_expiry_sell import BOOKS, PaperExpirySell, live_lots

EXPIRY = date(2026, 11, 3)  # Tuesday
EVE = "2026-11-02"
EXP = EXPIRY.isoformat()
F0 = 80000
STRIKES = list(range(76000, 84100, 100))
LOT = 20


def sym(k: int, opt: str) -> str:
    return f"BFO:SENSEX26N03{k}{opt}"


CE, PE = sym(80400, "CE"), sym(79600, "PE")  # nearest F +- 0.5%


def chain(bump: dict[str, float] | None = None) -> dict[str, dict]:
    rows = {}
    for k in STRIKES:
        for opt in ("CE", "PE"):
            intrinsic = max(0.0, (F0 - k) if opt == "CE" else (k - F0))
            px = max(0.05, round(intrinsic + 300 * math.exp(-abs(k - F0) / 500), 2))
            px = (bump or {}).get(sym(k, opt), px)
            rows[sym(k, opt)] = {"last_price": px, "bid": max(0.05, px - 0.5), "ask": px + 0.5}
    return rows


class Book:
    def __init__(self, rows: dict) -> None:
        self.rows = rows

    def get(self, s: str):
        return self.rows.get(s)


def t(day: str, hm: str) -> datetime:
    return datetime.fromisoformat(f"{day}T{hm}:00+05:30")


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(L.time, "time", c)
    return c


class FakeKite:
    """Today's order book (cleared by new_day) and NRML positions that carry over night.
    plan[(symbol, side)]: list of behaviours used in order: fill | open | refuse | lost_placed | partial:<n>."""

    def __init__(self) -> None:
        self.book: dict[str, dict] = {}
        self.plan: dict[tuple[str, str], list[str]] = {}
        self.sent: list[tuple[str, str, int, str]] = []
        self.pos: dict[str, int] = {}
        self.px = {"SELL": 100.0, "BUY": 40.0}
        self.n = 0
        self.unreadable = False
        self.pos_unreadable = False
        self.pos_empty = False

    def new_day(self) -> None:
        self.book = {}

    def _row(self, symbol, side, qty, tag, status, filled):
        self.n += 1
        oid = f"o{self.n}"
        self.book[oid] = {"order_id": oid, "tag": tag, "product": "NRML", "tradingsymbol": symbol.split(":")[1],
                          "transaction_type": side, "quantity": qty, "status": status, "filled_quantity": filled,
                          "average_price": self.px[side] if filled else 0.0}
        self.pos[symbol] = self.pos.get(symbol, 0) + (filled if side == "BUY" else -filled)
        return oid

    def place_market(self, *, symbol, transaction_type, qty, tag, product="MIS", market_protection=-1):
        assert product == "NRML"
        self.sent.append((symbol, transaction_type, qty, tag))
        todo = self.plan.get((symbol, transaction_type)) or ["fill"]
        how = todo.pop(0) if len(todo) > 1 else todo[0]
        if how == "refuse":
            raise RuntimeError("http_400:Insufficient funds")
        if how == "lost_not_placed":
            raise RuntimeError("transport:ReadTimeout")
        if how == "conn":
            raise RuntimeError("transport:ConnectError:refused")
        if how == "lost_placed":
            self._row(symbol, transaction_type, qty, tag, "COMPLETE", qty)
            raise RuntimeError("transport:ReadTimeout")
        if how == "open":
            return self._row(symbol, transaction_type, qty, tag, "OPEN", 0)
        if how.startswith("partial:"):
            return self._row(symbol, transaction_type, qty, tag, "CANCELLED", int(how.split(":")[1]))
        return self._row(symbol, transaction_type, qty, tag, "COMPLETE", qty)

    def hand(self, symbol, side, qty) -> None:  # the operator trades in Kite, no tag of ours
        self._row(symbol, side, qty, "", "COMPLETE", qty)

    def list_orders(self):
        if self.unreadable:
            raise RuntimeError("transport:ConnectError")
        return [dict(r) for r in self.book.values()]

    def cancel(self, oid):
        if self.book[oid]["status"] == "OPEN":
            self.book[oid]["status"] = "CANCELLED"

    def net_position_qty(self, symbol, *, product="MIS"):
        assert product == "NRML"
        if self.pos_unreadable:
            raise RuntimeError("http_503:positions")
        return 0 if self.pos_empty else self.pos.get(symbol, 0)

    def sends(self, side: str) -> list[tuple[str, int]]:
        return [(s, q) for s, sd, q, _ in self.sent if sd == side]


class Flag:
    def __init__(self, on: bool = True) -> None:
        self.on = on

    def is_enabled(self) -> bool:
        return self.on

    def snapshot(self) -> dict:
        return {"enabled": self.on, "allowed": True}


def margin_ok(orders):
    return {"required": 300_000.0, "available": 1_000_000.0}


def mk(tmp_path: Path, kite: FakeKite, on: bool = True, margin=margin_ok) -> PaperExpirySell:
    cfg = BOOKS["sensex_eve_close_strangle"]
    b = PaperExpirySell(path=tmp_path / "sxe.jsonl", strategy="sensex_eve_close_strangle", sessions=cfg["sessions"],
                        dist=cfg["dist"], wing_pct=cfg["wing_pct"], stop=cfg["stop"], min_vix=cfg["min_vix"],
                        lot_size=LOT, entry_at=cfg["entry_at"], entry_closed=cfg["entry_closed"],
                        exit_at=cfg["exit_at"])
    b.attach_live(order_client=kite, live_flag=Flag(on), live_path=tmp_path / "live.jsonl", margin_fn=margin)
    return b


def frame(b: PaperExpirySell, now: datetime, rows: dict | None = None):
    return b.on_frame(now=now, book=Book(rows or chain()), expiry=EXPIRY, strikes=STRIKES, option_symbol=sym,
                      atm=F0, vix=None, allow_entry=True)


def run(b, clock, day, hm, rows=None, secs=1.0):
    clock.now += secs
    return frame(b, t(day, hm), rows)


def lines(tmp_path: Path) -> list[dict]:
    p = tmp_path / "live.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def closes(tmp_path: Path) -> list[dict]:
    return [e for e in lines(tmp_path) if e["event"] == "live_close"]


def open_eve(b, k, clock):
    """15:25 entry, then one frame to see the fills."""
    frame(b, t(EVE, "15:25"))
    assert k.sends("SELL") == [(CE, LOT), (PE, LOT)]
    run(b, clock, EVE, "15:25")
    assert b.live.phase == "holding"


# ---- normal path ----
def test_sells_at_1525_holds_overnight_through_a_restart_and_buys_back_at_1514(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    start = [e for e in lines(tmp_path) if e["event"] == "live_start"][0]
    assert start["ce_symbol"] == CE and start["pe_symbol"] == PE and start["qty"] == LOT and start["lots"] == 1
    assert all(len(tag) <= 20 and tag.isalnum() for *_, tag in k.sent)
    assert k.pos == {CE: -LOT, PE: -LOT}
    run(b, clock, EVE, "15:31")  # BSE closed: nothing
    k.new_day()
    b2 = mk(tmp_path, k)  # the engine restarts over the night
    assert b2.live is not None and b2.live.phase == "holding" and b2.live.short("ce") == LOT
    assert run(b2, clock, EXP, "09:10") is None and len(k.sent) == 2  # before the open: no reads, no orders
    run(b2, clock, EXP, "09:15")
    assert b2.live.checked_day == EXP and not b2.live.frozen  # Kite's NRML net matches the ledger
    run(b2, clock, EXP, "15:13")
    assert k.sends("BUY") == []
    run(b2, clock, EXP, "15:14")
    assert sorted(k.sends("BUY")) == sorted([(CE, LOT), (PE, LOT)])
    run(b2, clock, EXP, "15:14")
    (c,) = closes(tmp_path)
    assert c["reason"] == "expiry_close" and c["estimated"] is False
    assert c["pnl_gross"] == round((100 - 40) * 2 * LOT, 2) and c["pnl"] < c["pnl_gross"]
    assert b2.live is None and b2.live_last["event"] == "live_close" and k.pos == {CE: 0, PE: 0}
    assert b2.snapshot()["live"]["trade"] is None


def test_live_off_or_no_margin_means_no_orders(tmp_path, clock) -> None:
    k = FakeKite()
    off = mk(tmp_path / "off", k, on=False)
    frame(off, t(EVE, "15:25"))
    assert off.position is not None and off.live is None and k.sent == []
    poor = mk(tmp_path / "poor", k, margin=lambda o: {"required": 300_000.0, "available": 320_000.0})
    frame(poor, t(EVE, "15:25"))
    assert poor.live is None and k.sent == [] and poor.live_last["why"].startswith("insufficient_margin")
    broken = mk(tmp_path / "broken", k, margin=lambda o: 1 / 0)
    frame(broken, t(EVE, "15:25"))
    assert broken.live is None and k.sent == [] and broken.live_last["why"].startswith("margin_unavailable")
    again = mk(tmp_path / "poor", k)  # a skip is decided once per expiry, also after a restart
    frame(again, t(EVE, "15:26"))
    assert k.sent == []


def test_margin_basket_is_two_nrml_sells_of_the_live_lots(tmp_path, clock, monkeypatch) -> None:
    monkeypatch.setenv("ATLAS_LITE_SENSEX_EVE_LIVE_LOTS", "5")
    seen = []
    k = FakeKite()
    b = mk(tmp_path, k, margin=lambda o: seen.append(o) or margin_ok(o))
    frame(b, t(EVE, "15:25"))
    (orders,) = seen
    assert [(o["exchange"], o["product"], o["transaction_type"], o["quantity"]) for o in orders] == \
        [("BFO", "NRML", "SELL", 5 * LOT)] * 2
    assert k.sends("SELL") == [(CE, 5 * LOT), (PE, 5 * LOT)]
    assert b.position.qty == LOT  # paper stays 1 lot


def test_live_lots_default_and_clamp(monkeypatch) -> None:
    monkeypatch.delenv("ATLAS_LITE_SENSEX_EVE_LIVE_LOTS", raising=False)
    assert live_lots() == 1
    for raw, want in (("5", 5), ("0", 1), ("50", 10), ("x", 1)):
        monkeypatch.setenv("ATLAS_LITE_SENSEX_EVE_LIVE_LOTS", raw)
        assert live_lots() == want


# ---- entry problems ----
def test_one_sell_refused_buys_the_other_back(tmp_path, clock) -> None:
    k = FakeKite()
    k.plan[(CE, "SELL")] = ["refuse"]
    b = mk(tmp_path, k)
    frame(b, t(EVE, "15:25"))
    run(b, clock, EVE, "15:25")
    assert b.live.phase == "exiting" and b.live.exit_reason == "entry_incomplete"
    assert k.sends("BUY") == [(PE, LOT)]
    run(b, clock, EVE, "15:26")
    (c,) = closes(tmp_path)
    assert c["reason"] == "entry_incomplete" and c["ce_sold"] == 0 and c["pe_sold"] == LOT
    assert k.pos.get(CE, 0) == 0 and k.pos[PE] == 0


def test_partial_fills_buy_back_only_the_difference_never_more(tmp_path, clock) -> None:
    k = FakeKite()
    k.plan[(CE, "SELL")] = ["partial:5"]
    b = mk(tmp_path, k)
    frame(b, t(EVE, "15:25"))
    run(b, clock, EVE, "15:25")
    assert b.live.phase == "exiting"
    assert sorted(k.sends("BUY")) == sorted([(CE, 5), (PE, LOT)])  # what each leg is short, no more
    run(b, clock, EVE, "15:26")
    assert k.pos == {CE: 0, PE: 0} and closes(tmp_path)[0]["reason"] == "entry_incomplete"


def test_a_lost_reply_for_a_placed_sell_is_found_by_its_tag_and_never_resent(tmp_path, clock) -> None:
    k = FakeKite()
    k.plan[(CE, "SELL")] = ["lost_placed"]
    b = mk(tmp_path, k)
    frame(b, t(EVE, "15:25"))
    run(b, clock, EVE, "15:25")
    assert b.live.phase == "holding" and b.live.short("ce") == LOT and len(k.sends("SELL")) == 2


def test_both_refused_is_entry_failed_with_nothing_held(tmp_path, clock) -> None:
    k = FakeKite()
    k.plan[(CE, "SELL")] = ["refuse"]
    k.plan[(PE, "SELL")] = ["refuse"]
    b = mk(tmp_path, k)
    frame(b, t(EVE, "15:25"))
    run(b, clock, EVE, "15:25")
    assert closes(tmp_path)[0]["reason"] == "entry_failed" and k.sends("BUY") == [] and b.live is None


def test_working_sells_are_cancelled_at_1528(tmp_path, clock) -> None:
    k = FakeKite()
    k.plan[(CE, "SELL")] = ["open"]
    b = mk(tmp_path, k)
    frame(b, t(EVE, "15:25"))
    run(b, clock, EVE, "15:27")
    assert b.live.phase == "entering"
    run(b, clock, EVE, "15:28")  # forced cancel of the unfilled call
    run(b, clock, EVE, "15:28")
    assert b.live.phase == "exiting" and k.sends("BUY") == [(PE, LOT)]


# ---- stops ----
def test_leg_stop_buys_back_only_that_leg_after_10_seconds(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    k.new_day()
    run(b, clock, EXP, "09:15")  # cross-check
    hot = chain(bump={PE: 151.0})  # sold at 100: stop at 150
    run(b, clock, EXP, "09:20", hot)
    run(b, clock, EXP, "09:20", hot, secs=5)
    assert k.sends("BUY") == []
    run(b, clock, EXP, "09:20", hot, secs=6)
    assert k.sends("BUY") == [(PE, LOT)] and b.live.phase == "holding"
    run(b, clock, EXP, "09:21", hot)
    assert b.live.short("pe") == 0 and b.live.short("ce") == LOT
    run(b, clock, EXP, "15:14")
    run(b, clock, EXP, "15:14")
    assert k.sends("BUY") == [(PE, LOT), (CE, LOT)] and closes(tmp_path)[0]["reason"] == "expiry_close"


def test_a_brief_touch_of_the_stop_is_not_a_stop(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    k.new_day()
    run(b, clock, EXP, "09:15")
    run(b, clock, EXP, "09:20", chain(bump={PE: 151.0}))
    run(b, clock, EXP, "09:20", chain(bump={PE: 120.0}), secs=5)
    run(b, clock, EXP, "09:20", chain(bump={PE: 151.0}), secs=6)
    assert k.sends("BUY") == []


# ---- safety ----
def test_position_mismatch_on_expiry_morning_freezes_the_book(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    k.pos[CE] = 0  # closed by hand after the eve's book was read (or anything else the ledger does not know)
    k.new_day()
    run(b, clock, EXP, "09:15")
    assert not b.live.frozen  # one read is not enough
    run(b, clock, EXP, "09:16", secs=61)
    assert b.live.frozen and b.live.manual_needed and "position_mismatch" in b.live.alarms
    run(b, clock, EXP, "15:14")
    assert k.sends("BUY") == []  # frozen: no orders at all
    b2 = mk(tmp_path, k)  # a restart stays frozen
    assert b2.live.frozen
    snap = b2.snapshot()["live"]["trade"]
    assert snap["frozen"] and snap["manual_needed"]


def test_a_hand_buy_today_is_never_bought_again(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    k.new_day()
    run(b, clock, EXP, "09:15")
    k.hand(CE, "BUY", LOT)
    run(b, clock, EXP, "10:00")
    assert b.live.manual_needed and b.live.to_cover("ce") == 0
    run(b, clock, EXP, "15:14")
    run(b, clock, EXP, "15:14")
    assert k.sends("BUY") == [(PE, LOT)] and k.pos == {CE: 0, PE: 0}  # never long


def test_unreadable_order_book_sends_nothing(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    k.new_day()
    run(b, clock, EXP, "09:15")
    k.unreadable = True
    run(b, clock, EXP, "15:14")
    assert k.sends("BUY") == []
    clock.now += 200
    run(b, clock, EXP, "15:15")
    assert "book_unreadable" in b.live.alarms


def test_late_alarm_on_expiry_day_when_still_short(tmp_path, clock) -> None:
    k = FakeKite()
    k.plan[(CE, "BUY")] = ["refuse"]
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    k.new_day()
    run(b, clock, EXP, "09:15")
    run(b, clock, EXP, "15:14")
    clock.now += 400
    run(b, clock, EXP, "15:20")
    assert f"late:{EXP}" in b.live.alarms and b.live.manual_needed


def test_engine_away_through_expiry_closes_as_estimated(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    k.new_day()
    run(b, clock, "2026-11-04", "09:30")
    (c,) = closes(tmp_path)
    assert c["reason"] == "expired_unmanaged" and c["estimated"] is True
    assert k.sends("BUY") == []


def test_one_live_trade_per_expiry(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    run(b, clock, EVE, "15:27")
    assert len(k.sends("SELL")) == 2


def test_restore_rebuilds_holdings_from_the_ledger(tmp_path, clock) -> None:
    log: list[dict] = []

    def append(ev):
        log.append(ev)
        return ev

    k = FakeKite()
    ls = LiveShortStrangle(day=EVE, expiry=EXP, ce_symbol=CE, pe_symbol=PE, qty=LOT, log=append)
    ls.place(k, "ce", "SELL", LOT, EVE)
    ls.place(k, "pe", "SELL", LOT, EVE)
    ls.step(k, ltps={"ce": 100.0, "pe": 100.0}, hm="15:25", today=EVE, trading_day=True, exit_at="15:14")
    start = {"day": EVE, "expiry": EXP, "ce_symbol": CE, "pe_symbol": PE, "qty": LOT, "stop": 0.5}
    back = LiveShortStrangle.restore(start, log, append)
    assert back.phase == "holding" and back.short("ce") == LOT and back.short("pe") == LOT
    assert back.stop_level("ce") == 150.0 and back.seq == ls.seq


# ---- review fixes ----
def test_positions_unreadable_still_runs_stops_and_the_expiry_close(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    k.new_day()
    k.pos_unreadable = True
    run(b, clock, EXP, "09:15")
    assert b.live.checked_day != EXP
    run(b, clock, EXP, "09:19", secs=200)
    assert "positions_unreadable" in b.live.alarms and b.live.checked_day == EXP and not b.live.frozen
    run(b, clock, EXP, "15:14")
    run(b, clock, EXP, "15:14")
    assert closes(tmp_path)[0]["reason"] == "expiry_close" and k.pos == {CE: 0, PE: 0}


def test_a_skipped_position_check_is_not_read_back_as_a_mismatch(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    k.new_day()
    k.pos_unreadable = True
    run(b, clock, EXP, "09:15")
    run(b, clock, EXP, "09:19", secs=200)
    again = mk(tmp_path, k)
    assert again.live is not None and not again.live.frozen and again.live.checked_day == EXP


def test_one_empty_positions_reply_does_not_freeze(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    k.new_day()
    k.pos_empty = True
    run(b, clock, EXP, "09:15")
    k.pos_empty = False
    run(b, clock, EXP, "09:15", secs=5)
    assert b.live.checked_day == EXP and not b.live.frozen and not b.live.manual_needed


def test_an_entry_sell_of_unknown_fate_gets_the_filled_leg_bought_back(tmp_path, clock) -> None:
    k = FakeKite()
    k.plan[(PE, "SELL")] = ["lost_not_placed"]
    b = mk(tmp_path, k)
    frame(b, t(EVE, "15:25"))
    run(b, clock, EVE, "15:25")
    assert b.live.phase == "entering" and k.sends("BUY") == []
    run(b, clock, EVE, "15:27", secs=121)
    assert b.live.phase == "exiting" and "sell_unknown" in b.live.alarms
    assert k.sends("BUY") == [(CE, LOT)] and len(k.sends("SELL")) == 2  # never resold


def test_a_connect_error_is_a_clean_refusal(tmp_path, clock) -> None:
    k = FakeKite()
    k.plan[(PE, "SELL")] = ["conn"]
    b = mk(tmp_path, k)
    frame(b, t(EVE, "15:25"))
    run(b, clock, EVE, "15:25")
    assert b.live.phase == "exiting" and k.sends("BUY") == [(CE, LOT)]


def test_an_order_working_at_the_close_is_read_after_it(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    k.plan[(PE, "BUY")] = ["open"]
    hot = chain(bump={PE: 151.0})
    run(b, clock, EVE, "15:29", hot)
    run(b, clock, EVE, "15:29", hot, secs=11)
    (oid,) = [o for o, r in k.book.items() if r["transaction_type"] == "BUY"]
    r = k.book[oid]
    r["status"], r["filled_quantity"], r["average_price"] = "COMPLETE", LOT, 150.0
    k.pos[PE] += LOT
    run(b, clock, EVE, "15:31", hot)  # after the close: read, not sent
    assert b.live.short("pe") == 0 and len(k.sends("BUY")) == 1
    k.new_day()
    run(b, clock, EXP, "09:15")
    assert b.live.checked_day == EXP and not b.live.frozen


def test_restore_keeps_an_earlier_days_written_off_buy_final(tmp_path, clock) -> None:
    log: list[dict] = []
    k = FakeKite()
    ls = LiveShortStrangle(day=EVE, expiry=EXP, ce_symbol=CE, pe_symbol=PE, qty=LOT, log=lambda e: log.append(e) or e)
    ls.place(k, "ce", "SELL", LOT, EVE)
    ls.place(k, "pe", "SELL", LOT, EVE)
    k.plan[(CE, "BUY")] = ["lost_not_placed"]
    ls.place(k, "ce", "BUY", LOT, EVE)
    ls.refresh(k, EVE)
    clock.now += 200
    ls.refresh(k, EVE)
    assert ls.intents[2].status == "NOT_PLACED"
    start = {"day": EVE, "expiry": EXP, "ce_symbol": CE, "pe_symbol": PE, "qty": LOT}
    assert LiveShortStrangle.restore(start, log, lambda e: e, today=EXP).intents[2].final
    assert not LiveShortStrangle.restore(start, log, lambda e: e, today=EVE).intents[2].final


def test_a_late_fill_that_leaves_the_book_long_raises_an_alarm(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k)
    open_eve(b, k, clock)
    ls = b.live
    ls.intents.append(L.Intent(tag="x", leg="ce", side="BUY", qty=2 * LOT, symbol=CE, sent_at=0, day=EVE,
                               status="COMPLETE", filled=2 * LOT, avg=40.0))  # bought back twice: long one lot
    ls._cover_step(k, EVE)
    assert "long:ce" in ls.alarms and ls.manual_needed


def test_ticking_the_switch_after_the_paper_entry_still_enters_inside_the_window(tmp_path, clock) -> None:
    k = FakeKite()
    b = mk(tmp_path, k, on=False)
    frame(b, t(EVE, "15:25"))
    assert k.sent == []
    b.live_flag.on = True
    run(b, clock, EVE, "15:27")
    assert k.sends("SELL") == [(CE, LOT), (PE, LOT)]
    late = mk(tmp_path / "late", FakeKite(), on=False)
    frame(late, t(EVE, "15:25"))
    late.live_flag.on = True
    frame(late, t(EVE, "15:29"))
    assert late.live is None and late.order_client.sent == []
