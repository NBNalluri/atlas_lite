"""Review fixes, 2 Jan 2027: half-up ATM strikes, depth fills for big paper orders, session days for late square-off,
vol-buy keeping an unclosed straddle across days, Trades-tab pairing of the new two-leg / overnight books, and the
indicator vote waiting for a complete 5-minute bar."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from atlas_lite.feed_engine import FeedEngine
from atlas_lite.instruments import round_atm_strike
from atlas_lite.metrics import depth_fill
from atlas_lite.paper_g2t10 import in_session, session_day
from atlas_lite.paper_open_straddle import PaperOpenStraddle
from atlas_lite.paper_turn_of_month import PaperTurnOfMonth
from atlas_lite.paper_vol_buy import PaperVolBuy


def at(d: str, hms: str) -> datetime:
    return datetime.fromisoformat(f"{d}T{hms}+05:30")


def test_atm_strike_rounds_exact_halves_up() -> None:
    assert round_atm_strike(25225.0) == 25250 and round_atm_strike(25325.0) == 25350  # banker's round gave 25200 / 25300
    assert round_atm_strike(25224.9) == 25200 and round_atm_strike(25274.0) == 25250
    assert round_atm_strike(78650.0, 100) == 78700


def test_depth_fill_walks_the_book_and_prices_beyond_it() -> None:
    row = {"bid": 100.0, "ask": 100.5, "depth": {
        "buy": [{"price": 100.0, "quantity": 1000}, {"price": 99.5, "quantity": 1000}],
        "sell": [{"price": 100.5, "quantity": 650}, {"price": 101.0, "quantity": 650}]}}
    assert depth_fill(row, 650, "buy") == 100.5  # fits at the best ask
    assert depth_fill(row, 1300, "buy") == 100.75  # half at each level
    # 3,250 to sell: 1,000 @ 100 + 1,000 @ 99.5 + 1,250 beyond the book @ 99.5 - 1.99
    assert depth_fill(row, 3250, "sell") == round((100_000 + 99_500 + 1250 * (99.5 - 1.99)) / 3250, 2)
    assert depth_fill({"bid": 50.0, "ask": 50.2}, 3250, "buy") == 50.2  # no depth: top of book


def test_session_day_points_back_outside_market_hours() -> None:
    assert session_day(at("2027-01-04", "16:10:00")) == "2027-01-04"  # Mon evening: today
    assert session_day(at("2027-01-05", "08:30:00")) == "2027-01-04"  # Tue before the open: Monday
    assert session_day(at("2027-01-09", "11:00:00")) == "2027-01-08"  # Saturday: Friday
    assert session_day(at("2027-01-26", "10:00:00")) == "2027-01-25"  # 26 Jan holiday: Monday's session
    assert not in_session(at("2027-01-04", "15:31:00")) and in_session(at("2027-01-04", "10:00:00"))


def test_vol_buy_keeps_an_unclosed_straddle_across_midnight(tmp_path: Path) -> None:
    path = tmp_path / "vb.jsonl"
    opens = [{"event": "open", "day": "2027-01-04", "trade_id": "2027-01-04-14:00", "leg": leg, "symbol": sym,
              "strike": 25250, "qty": 65, "fill": 100.0, "ts": "2027-01-04T14:00:03+05:30"}
             for leg, sym in (("ce", "NFO:NIFTY2710525250CE"), ("pe", "NFO:NIFTY2710525250PE"))]
    path.write_text("\n".join(json.dumps(x) for x in opens) + "\n")
    b = PaperVolBuy(path=path, lot_size=65)
    book = {"NFO:NIFTY2710525250CE": {"bid": 90.0, "ask": 90.5, "last_price": 90.2},
            "NFO:NIFTY2710525250PE": {"bid": 95.0, "ask": 95.5, "last_price": 95.2}}
    assert b.on_frame(now=at("2027-01-05", "00:00:10"), feed={}, book=book) is None  # after midnight: still held
    assert b.position is not None and b.position["day"] == "2027-01-04" and b.traded_today is False
    out = b.on_frame(now=at("2027-01-05", "09:16:05"), feed={}, book=book)  # first session minute: sold
    assert out is not None and out["reason"] == "late_exit" and b.position is None


def _pair(rows: list[dict]) -> list[dict]:
    return FeedEngine._pair_paper_trade_rows(rows)


def test_trades_tab_pairs_the_open_straddle_and_turn_of_month(tmp_path: Path) -> None:
    os_path = tmp_path / "paper_open_straddle_fade.jsonl"
    b = PaperOpenStraddle(path=os_path, lot_size=65, lots=50)
    ce0 = "NFO:NIFTY2710525300CE"
    q = {"NFO:NIFTY2710525250CE": {"bid": 150.0, "ask": 150.3}, "NFO:NIFTY2710525250PE": {"bid": 140.0, "ask": 140.2}}
    b.on_tick(now=at("2027-01-04", "09:15:16"), spot=25262.0, atm=25300, ce_symbol=ce0, book=q)
    b.on_tick(now=at("2027-01-04", "09:20:01"), spot=25262.0, atm=25300, ce_symbol=ce0, book=q)
    tom_path = tmp_path / "paper_turn_of_month.jsonl"
    t = PaperTurnOfMonth(path=tom_path, lot_size=65)
    t.on_tick(now=at("2027-01-28", "15:25:05"), spot=25000.0)
    t.on_tick(now=at("2027-02-03", "15:25:05"), spot=25100.0)
    rows = []
    for p in (os_path, tom_path):
        for ev in (json.loads(x) for x in p.read_text().splitlines()):
            rows.append({"event": ev["event"], "ts": ev["ts"], "day": ev["day"], "side": ev.get("side"),
                         "symbol": ev.get("symbol"), "opened_at": ev.get("opened_at"), "book_file": p.name,
                         "entry": ev.get("entry") or ev.get("credit"), "exit": ev.get("exit"), "pnl": ev.get("pnl")})
    paired = _pair(rows)
    assert [r["event"] for r in paired] == ["close", "close"]  # no open row left 'still open'
    fade = next(r for r in paired if r["book_file"] == os_path.name)
    assert fade["symbol"] == "25250 straddle (short CE + PE)" and fade["exit"] is not None and fade["entry"] == 290.0
