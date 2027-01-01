"""Indicator vote paper book: 8-indicator vote on 5-min bars, 50 lots, stop / trailing target on the option's bid."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from atlas_lite.paper_indicator_vote import (
    LOCK_PTS, STOP_PTS, TARGET_STEP, PaperIndicatorVote, bars_5m, indicator_states, vote_at,
)

PREV, DAY = "2026-12-31", "2027-01-01"
CE, PE = "NFO:NIFTY2710525300CE", "NFO:NIFTY2710525300PE"


class Book:
    def __init__(self) -> None:
        self.bid = {CE: 100.0, PE: 100.0}

    def get(self, s: str):
        if s not in self.bid:
            return None
        b = self.bid[s]
        return {"last_price": b + 0.5, "bid": b, "ask": b + 1.0}


def hm_of(i: int) -> str:
    m = 9 * 60 + 15 + i
    return f"{m // 60:02d}:{m % 60:02d}"


def bars(day: str, start: float, slope: float, n: int = 375, wiggle: bool = True) -> list[dict]:
    out = []
    for i in range(n):
        c = start + slope * i + (3 if wiggle and i % 2 else 0)
        o = out[-1]["c"] if out else c
        out.append({"t": f"{day} {hm_of(i)}", "o": o, "h": max(o, c) + 1, "l": min(o, c) - 1, "c": c})
    return out


def flat_prev() -> list[dict]:
    return bars(PREV, 25300, 0.0)


def feed(today: list[dict], hm: str) -> dict:
    recent = flat_prev() + [b for b in today if b["t"][11:16] < hm]
    return {"atm": 25300, "ce_symbol": CE, "pe_symbol": PE, "bars_recent": recent,
            "bars_today": [b for b in recent if b["t"].startswith(DAY)]}


def t(hm: str, sec: int = 5) -> datetime:
    return datetime.fromisoformat(f"{DAY}T{hm}:{sec:02d}+05:30")


def test_bars_5m_aligned_and_complete() -> None:
    b5 = bars_5m(bars(DAY, 25300, 1.0, n=12))
    assert [x["end"] for x in b5] == ["09:19", "09:24", "09:29"]
    assert [x["complete"] for x in b5] == [True, True, False]


def test_strong_uptrend_votes_all_up() -> None:
    today = bars(DAY, 25320, 2.0, n=120)  # well above yesterday's high, rising all morning
    b5 = [x for x in bars_5m(flat_prev() + today) if x["complete"]]
    v = vote_at(b5, len(b5) - 1, indicator_states(b5), DAY)
    assert v["sum"] >= 6
    assert v["votes"]["prev_day"] == 1 and v["votes"]["open"] == 1 and v["votes"]["supertrend"] == 1


def test_buys_50_lots_on_a_fresh_vote_then_trails_and_stops(tmp_path: Path) -> None:
    flat = bars(DAY, 25300, 0.0, n=40)  # flat to 09:54, then a steady climb
    climb = bars(DAY, 25300, 3.0, n=335)
    today = flat + [{**b, "t": f"{DAY} {hm_of(40 + i)}"} for i, b in enumerate(climb[:335])]
    bk = Book()
    b = PaperIndicatorVote(path=tmp_path / "iv.jsonl", lot_size=65)
    opened = None
    for i in range(1, 200):
        hm = hm_of(i)
        ev = b.on_frame(now=t(hm), feed=feed(today, hm), book=bk)
        if ev and ev.get("event") == "open":
            opened = ev
            break
    assert opened is not None and opened["leg"] == "ce" and opened["qty"] == 65 * 50
    assert "09:30" <= opened["ts"][11:16]
    fill = opened["fill"]
    assert b.levels == {"stop": fill - STOP_PTS, "target": fill + TARGET_STEP, "steps": 0}
    # bid reaches two targets: stop locks below the second one
    bk.bid[CE] = fill + 2 * TARGET_STEP + 1
    b.on_frame(now=t(hm, 30), feed={}, book=bk)
    assert b.levels["steps"] == 2 and b.levels["stop"] == fill + 2 * TARGET_STEP - LOCK_PTS
    # restart: the trail levels come back from the ledger
    again = PaperIndicatorVote(path=tmp_path / "iv.jsonl", lot_size=65)
    again._new_day(DAY)
    assert again.position is not None and again.levels == b.levels
    # bid falls to the locked stop: sold, a winning trailing-stop exit
    bk.bid[CE] = b.levels["stop"] - 0.5
    ev = b.on_frame(now=t(hm, 40), feed={}, book=bk)
    assert ev["event"] == "close" and ev["reason"] == "trail_stop" and ev["pnl"] > 0
    lines = [json.loads(x) for x in (tmp_path / "iv.jsonl").read_text().splitlines()]
    assert any(x["event"] == "vote" for x in lines) and any(x["event"] == "trail" for x in lines)


def test_plain_stop_and_square_off(tmp_path: Path) -> None:
    bk = Book()
    b = PaperIndicatorVote(path=tmp_path / "s.jsonl", lot_size=65)
    b._new_day(DAY)
    b.position = {"leg": "pe", "symbol": PE, "strike": 25300, "qty": 3250, "fill": 100.0, "opened_at": f"{DAY}T10:00:05+05:30"}
    bk.bid[PE] = 100.0 - STOP_PTS
    ev = b.on_frame(now=t("10:10"), feed={}, book=bk)
    assert ev["reason"] == "stop" and ev["pnl"] < 0
    b.position = {"leg": "pe", "symbol": PE, "strike": 25300, "qty": 3250, "fill": 100.0, "opened_at": f"{DAY}T11:00:05+05:30"}
    b.levels = None
    bk.bid[PE] = 105.0
    ev = b.on_frame(now=t("15:14"), feed={}, book=bk)
    assert ev["reason"] == "square_off"
