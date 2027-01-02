"""Turn-of-the-month paper book: long NIFTY from day -2 to day +3, NSE holidays respected, restart-safe."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

from atlas_lite.paper_turn_of_month import COST, PaperTurnOfMonth, entry_day, exit_day_after


def at(d: str, hms: str) -> datetime:
    return datetime.fromisoformat(f"{d}T{hms}+05:30")


def test_days_use_the_nse_holiday_list() -> None:
    assert entry_day(2027, 1) == date(2027, 1, 28)  # Thu; Fri 29 Jan is the last trading day
    assert exit_day_after(date(2027, 1, 28)) == date(2027, 2, 3)
    assert entry_day(2027, 3) == date(2027, 3, 30)  # 26 Mar Good Friday is a holiday, 31 Mar the last day
    assert exit_day_after(date(2027, 3, 30)) == date(2027, 4, 5)


def test_enters_on_day_minus_2_and_exits_on_day_plus_3(tmp_path: Path) -> None:
    b = PaperTurnOfMonth(path=tmp_path / "t.jsonl", lot_size=65)
    assert b.on_tick(now=at("2027-01-27", "15:26:00"), spot=25000.0) is None  # day -3: nothing
    assert b.on_tick(now=at("2027-01-28", "15:20:00"), spot=25000.0) is None  # before the window
    ev = b.on_tick(now=at("2027-01-28", "15:25:05"), spot=25000.0)
    assert ev["event"] == "open" and ev["qty"] == 65 and ev["exit_day"] == "2027-02-03"
    assert b.on_tick(now=at("2027-01-28", "15:26:00"), spot=25010.0) is None  # no second buy
    assert b.on_tick(now=at("2027-02-03", "15:24:00"), spot=25200.0) is None  # exit window not yet
    # restart keeps the position
    again = PaperTurnOfMonth(path=tmp_path / "t.jsonl", lot_size=65)
    assert again.position is not None and again.position["entry"] == 25000.0
    out = again.on_tick(now=at("2027-02-03", "15:25:10"), spot=25200.0)
    assert out["reason"] == "day_plus_3" and out["pts"] == 200.0
    assert out["pnl"] == round(200 * 65 - COST * 25100 * 65, 2)
    lines = [json.loads(x) for x in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert [x["event"] for x in lines] == ["open", "close"]


def test_late_exit_after_a_missed_day(tmp_path: Path) -> None:
    b = PaperTurnOfMonth(path=tmp_path / "l.jsonl", lot_size=65)
    b.on_tick(now=at("2027-01-28", "15:25:05"), spot=25000.0)
    out = b.on_tick(now=at("2027-02-04", "09:20:00"), spot=24900.0)
    assert out["reason"] == "late_exit" and out["pnl"] < 0
