"""Momentum scalper paper book: 12 pts / 60 s + EMA trend + order-book pressure, 50 lots, +10 / -5 trailing target."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from atlas_lite.paper_momentum_scalp import PaperMomentumScalp, ema_side

DAY = "2027-01-01"
CE, PE = "NFO:NIFTY2710525300CE", "NFO:NIFTY2710525300PE"


class Book:
    def __init__(self) -> None:
        self.bid = {CE: 100.0, PE: 100.0}

    def get(self, s: str):
        b = self.bid.get(s)
        return None if b is None else {"last_price": b + 0.5, "bid": b, "ask": b + 1.0}


def minute_feed(trend_up: bool) -> dict:
    bars = []
    for i in range(40):
        m = 9 * 60 + 15 + i
        c = 25300 + (i if trend_up else -i)
        bars.append({"t": f"{DAY} {m // 60:02d}:{m % 60:02d}", "o": c, "h": c + 1, "l": c - 1, "c": c})
    return {"atm": 25300, "ce_symbol": CE, "pe_symbol": PE, "bars_today": bars}


def at(hms: str) -> datetime:
    return datetime.fromisoformat(f"{DAY}T{hms}+05:30")


def run_up(b: PaperMomentumScalp, bk: Book, pressure: float, move: float = 15.0):
    """60+ s of flat spot from 10:00:00, then a jump of `move` points."""
    t0 = at("10:00:00")
    ev = None
    for k in range(70):
        ev = b.on_tick(now=t0 + timedelta(seconds=k), spot=25340.0, pressure=pressure, minute_feed=minute_feed(True),
                       book=bk) or ev
    return b.on_tick(now=t0 + timedelta(seconds=70), spot=25340.0 + move, pressure=pressure,
                     minute_feed=minute_feed(True), book=bk)


def test_ema_side() -> None:
    assert ema_side([float(i) for i in range(30)]) == 1
    assert ema_side([float(-i) for i in range(30)]) == -1
    assert ema_side([1.0] * 5) == 0


def test_buys_50_lots_on_move_with_trend_and_pressure(tmp_path: Path) -> None:
    bk = Book()
    b = PaperMomentumScalp(path=tmp_path / "s.jsonl", lot_size=65)
    ev = run_up(b, bk, pressure=1.5)
    assert ev and ev["event"] == "open" and ev["leg"] == "ce" and ev["qty"] == 65
    assert b.levels == {"stop": ev["fill"] - 5, "target": ev["fill"] + 10, "steps": 0}


def test_no_trade_when_pressure_is_against_or_move_small(tmp_path: Path) -> None:
    bk = Book()
    b = PaperMomentumScalp(path=tmp_path / "a.jsonl", lot_size=65)
    assert run_up(b, bk, pressure=0.9) is None and "pressure" in (b.last_reject or "")
    c = PaperMomentumScalp(path=tmp_path / "b.jsonl", lot_size=65)
    assert run_up(c, bk, pressure=1.5, move=8.0) is None


def test_trailing_target_then_stop_and_time_stop(tmp_path: Path) -> None:
    bk = Book()
    b = PaperMomentumScalp(path=tmp_path / "t.jsonl", lot_size=65)
    ev = run_up(b, bk, pressure=1.5)
    fill = ev["fill"]
    bk.bid[CE] = fill + 10.5  # first target: stop locks at +5, next target +20
    b.on_tick(now=at("10:01:20"), spot=25360.0, pressure=1.5, minute_feed=minute_feed(True), book=bk)
    assert b.levels["steps"] == 1 and b.levels["stop"] == fill + 5 and b.levels["target"] == fill + 20
    bk.bid[CE] = fill + 4.5
    out = b.on_tick(now=at("10:01:30"), spot=25355.0, pressure=1.5, minute_feed=minute_feed(True), book=bk)
    assert out["event"] == "close" and out["reason"] == "trail_stop" and out["pnl"] > 0
    # a new trade that goes nowhere: out after 30 minutes
    ev2 = run_up(PaperMomentumScalp(path=tmp_path / "u.jsonl", lot_size=65), bk, pressure=1.5)
    assert ev2 is not None
    c = PaperMomentumScalp(path=tmp_path / "u.jsonl", lot_size=65)
    c._new_day(DAY)
    bk.bid[CE] = ev2["fill"] - 2
    out2 = c.on_tick(now=at("10:31:20"), spot=25350.0, pressure=1.5, minute_feed=minute_feed(True), book=bk)
    assert out2["reason"] == "time_stop"


def test_aggressive_copy_takes_smaller_moves_and_any_lean(tmp_path: Path) -> None:
    from atlas_lite.paper_momentum_scalp import AGGR_MOVE_PTS, AGGR_PRESSURE
    bk = Book()
    normal = PaperMomentumScalp(path=tmp_path / "n.jsonl", lot_size=65)
    assert run_up(normal, bk, pressure=1.05, move=9.0) is None
    aggr = PaperMomentumScalp(path=tmp_path / "g.jsonl", lot_size=65, strategy="momentum_scalp_aggr",
                              move_pts=AGGR_MOVE_PTS, pressure_min=AGGR_PRESSURE)
    ev = run_up(aggr, bk, pressure=1.05, move=9.0)
    assert ev and ev["leg"] == "ce" and ev["qty"] == 65 and ev["strategy"] == "momentum_scalp_aggr"
    assert "9.0 pts" in ev["reason"]
    # no order-book check: trades even with the book leaning against, or with no book data
    a2 = PaperMomentumScalp(path=tmp_path / "h.jsonl", lot_size=65, move_pts=AGGR_MOVE_PTS, pressure_min=AGGR_PRESSURE)
    assert run_up(a2, bk, pressure=None, move=9.0) is not None
