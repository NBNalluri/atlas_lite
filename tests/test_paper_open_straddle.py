"""Opening straddle fade paper book: sell the ATM straddle at the bids 09:15:15, buy back at the asks 09:20."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from atlas_lite.kite_charges import kite_nfo_charges
from atlas_lite.paper_open_straddle import PaperOpenStraddle

CE0 = "NFO:NIFTY2710525300CE"  # the feed's ATM CE symbol (ATM 25300)


def at(d: str, hms: str) -> datetime:
    return datetime.fromisoformat(f"{d}T{hms}+05:30")


def q(b: float, a: float) -> dict:
    return {"bid": b, "ask": a, "last_price": (a + b) / 2}


def test_sells_at_the_bids_and_buys_back_at_the_asks(tmp_path: Path) -> None:
    b = PaperOpenStraddle(path=tmp_path / "o.jsonl", lot_size=65, lots=50)
    book = {"NFO:NIFTY2710525250CE": q(150.0, 150.3), "NFO:NIFTY2710525250PE": q(140.0, 140.2)}
    d = "2027-01-04"
    assert b.on_tick(now=at(d, "09:15:05"), spot=25262.0, atm=25300, ce_symbol=CE0, book=book) is None  # too early
    ev = b.on_tick(now=at(d, "09:15:16"), spot=25262.0, atm=25300, ce_symbol=CE0, book=book)
    assert ev["event"] == "open" and ev["strike"] == 25250 and ev["credit"] == 290.0 and ev["qty"] == 3250
    assert b.on_tick(now=at(d, "09:19:59"), spot=25262.0, atm=25300, ce_symbol=CE0, book=book) is None
    # restart while holding keeps the position
    b2 = PaperOpenStraddle(path=tmp_path / "o.jsonl", lot_size=65, lots=50)
    book2 = {"NFO:NIFTY2710525250CE": q(146.0, 146.2), "NFO:NIFTY2710525250PE": q(137.0, 137.3)}
    out = b2.on_tick(now=at(d, "09:20:01"), spot=25255.0, atm=25250, ce_symbol=CE0, book=book2)
    ch = kite_nfo_charges([(150.0, 3250, "sell"), (140.0, 3250, "sell"), (146.2, 3250, "buy"), (137.3, 3250, "buy")])["total"]
    assert out["event"] == "close" and out["pts"] == 6.5
    assert out["pnl"] == round(6.5 * 3250 - ch, 2)
    assert b2.on_tick(now=at(d, "09:20:30"), spot=25255.0, atm=25250, ce_symbol=CE0, book=book2) is None  # once a day
    assert b2.trades_total == 1


def test_skips_the_day_without_a_two_sided_quote(tmp_path: Path) -> None:
    b = PaperOpenStraddle(path=tmp_path / "o.jsonl", lot_size=65, lots=50)
    d = "2027-01-04"
    wide = {"NFO:NIFTY2710525250CE": q(150.0, 155.0), "NFO:NIFTY2710525250PE": q(140.0, 140.2)}
    assert b.on_tick(now=at(d, "09:15:20"), spot=25250.0, atm=25300, ce_symbol=CE0, book=wide) is None
    assert "spread too wide" in b.last_reject
    ev = b.on_tick(now=at(d, "09:15:46"), spot=25250.0, atm=25300, ce_symbol=CE0, book=wide)
    assert ev["event"] == "skip"
    lines = [json.loads(x) for x in (tmp_path / "o.jsonl").read_text().splitlines()]
    assert [x["event"] for x in lines] == ["skip"]


def test_no_trade_on_weekends_or_holidays(tmp_path: Path) -> None:
    b = PaperOpenStraddle(path=tmp_path / "o.jsonl", lot_size=65, lots=50)
    book = {"NFO:NIFTY2710525250CE": q(150.0, 150.3), "NFO:NIFTY2710525250PE": q(140.0, 140.2)}
    assert b.on_tick(now=at("2027-01-02", "09:15:20"), spot=25250.0, atm=25300, ce_symbol=CE0, book=book) is None  # Sat
    assert b.on_tick(now=at("2027-01-26", "09:15:20"), spot=25250.0, atm=25300, ce_symbol=CE0, book=book) is None  # holiday
    assert not (tmp_path / "o.jsonl").exists()


def test_unclosed_short_survives_restart_and_next_day_then_is_bought_back(tmp_path: Path) -> None:
    """A missed 09:20 buy-back (app down) must not be forgotten: restored on restart and on later days, bought back at
    once ('late_exit'), and the new day's own trade still happens."""
    path = tmp_path / "o.jsonl"
    b = PaperOpenStraddle(path=path, lot_size=65, lots=50)
    book = {"NFO:NIFTY2710525250CE": q(150.0, 150.3), "NFO:NIFTY2710525250PE": q(140.0, 140.2)}
    assert b.on_tick(now=at("2027-01-04", "09:15:16"), spot=25262.0, atm=25300, ce_symbol=CE0, book=book)["event"] == "open"
    # app down through 09:20; restart the next morning before the open
    b2 = PaperOpenStraddle(path=path, lot_size=65, lots=50)
    assert b2.position is not None and b2.position["day"] == "2027-01-04"
    assert b2.snapshot(book)["position"]["strike"] == 25250  # still shown as held
    nxt = {"NFO:NIFTY2710525250CE": q(160.0, 160.4), "NFO:NIFTY2710525250PE": q(120.0, 120.2),
           "NFO:NIFTY2710525300CE": q(130.0, 130.2), "NFO:NIFTY2710525300PE": q(135.0, 135.3)}
    out = b2.on_tick(now=at("2027-01-05", "09:15:01"), spot=25300.0, atm=25300, ce_symbol=CE0, book=nxt)
    assert out["event"] == "close" and out["reason"] == "late_exit" and out["open_day"] == "2027-01-04"
    assert out["pts"] == round(290.0 - 160.4 - 120.2, 2)
    # today's own trade still goes ahead, and a restart after the late close does not block or repeat it
    b3 = PaperOpenStraddle(path=path, lot_size=65, lots=50)
    assert b3.position is None
    ev = b3.on_tick(now=at("2027-01-05", "09:15:20"), spot=25300.0, atm=25300, ce_symbol=CE0, book=nxt)
    assert ev["event"] == "open" and ev["strike"] == 25300
    events = [json.loads(x)["event"] for x in path.read_text().splitlines()]
    assert events == ["open", "close", "open"]
