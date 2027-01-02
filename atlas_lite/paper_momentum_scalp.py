"""Momentum scalper: direction + momentum + order-book pressure, checked every second; +10 / -5 with a trailing
target; 1 lot (50 lots on 1 Jan 2027, back to 1 lot 2 Jan: operator's call). Paper only, never live, no LLM.

Operator's call, 1 Jan 2027 ("I need a new scalper .. we know the direction, volume, momentum; if it is strong up buy
call, target 10 points and stop loss 5 points; same for put"; then trailing SL / target, 50 lots). The closest tested
version (research/scripts/momentum_scalp_ticks.py, app depth recordings Oct-Dec 2026, buy at the ask / sell at the
bid): 12 pts in 60 s + pressure, +10 / -5: 423 trades, -Rs 43 a lot a trade (t -1.7), target hit 37%; the pressure
data only exists from December. No version was positive on the minute data 2023-26. Expect a loss.

Every second 09:20-14:45, flat:
  direction : EMA9 vs EMA21 of today's closed 1-minute NIFTY candles (from the minute feed)
  momentum  : NIFTY spot moved >= MOVE_PTS in the last WINDOW_S seconds in that direction
  pressure  : NIFTY future's total resting buy quantity / sell quantity >= PRESSURE (up) or <= 1 / PRESSURE (down);
              the index has no volume, so order-book pressure stands in for it
  -> buy 1 lot of the ATM CE (up) / PE (down) at the ask. One trade at a time.
Exits on the option's bid, every second: stop entry - 5; at entry + 10 the trade stays in, the stop locks 5 below that
target and the next target is 10 higher (trailing target); time stop 30 minutes; square-off 15:14.
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from atlas_lite.paper_g2t10 import QuoteSource
from atlas_lite.paper_indicator_vote import PaperIndicatorVote

STRATEGY = "momentum_scalp"
LEDGER_NAME = "paper_momentum_scalp.jsonl"
NAME = "Momentum scalper · +10 / −5 trailing · 1 lot"
MOVE_PTS, WINDOW_S, PRESSURE = 12.0, 60, 1.2
FIRST_ENTRY, LAST_ENTRY, EXIT_AT = "09:20", "14:45", "15:14"
HOLD_S = 1800
# Aggressive copy (operator's call 1 Jan 2027, "make it more aggressive"): more trades, same exits. Tick test (+10 / -5,
# no trail): 8 pts / 60 s + pressure 1.2 -> 11 a day, -Rs 68 a lot a trade; without pressure 43 a day, -Rs 79.
AGGR_STRATEGY = "momentum_scalp_aggr"
AGGR_LEDGER_NAME = "paper_momentum_scalp_aggr.jsonl"
AGGR_NAME = "Momentum scalper · aggressive (8 pts / 60 s, no order-book check) · 1 lot"
# 2 Jan 2027 (operator: "more trades a day"): order-book check off (was >= 1); tick test ~43 trades a day, -Rs 79 a lot.
AGGR_MOVE_PTS, AGGR_PRESSURE = 8.0, 0.0


def paper_momentum_scalp_enabled() -> bool:
    return os.environ.get("ATLAS_LITE_PAPER_MOMENTUM_SCALP", "1").strip().lower() in ("1", "true", "yes")


def ema_side(closes: list[float]) -> int:
    """+1 when EMA9 > EMA21 of the closes, -1 below, 0 with fewer than 21 closes."""
    if len(closes) < 21:
        return 0
    e9 = e21 = closes[0]
    for c in closes[1:]:
        e9 += (c - e9) * 0.2
        e21 += (c - e21) * 2 / 22
    return 1 if e9 > e21 else -1 if e9 < e21 else 0


@dataclass
class PaperMomentumScalp(PaperIndicatorVote):
    strategy: str = STRATEGY
    name: str = NAME
    wants_recent_bars: bool = False
    stop_pts: float = 5.0
    target_step: float = 10.0
    lock_pts: float = 5.0
    spots: deque = field(default_factory=lambda: deque(maxlen=400))  # (epoch seconds, NIFTY spot)
    trend: int = 0
    trend_minute: str = ""
    last_signal: dict[str, Any] | None = None
    move_pts: float = MOVE_PTS
    pressure_min: float = PRESSURE  # 0 = no order-book check
    lots: int = 1

    def on_tick(self, *, now: datetime, spot: float | None, pressure: float | None, minute_feed: dict[str, Any],
                book: QuoteSource) -> dict[str, Any] | None:
        """Called every second with NIFTY spot, the future's buy / sell quantity ratio and the latest minute feed."""
        today, hm = now.strftime("%Y-%m-%d"), now.strftime("%H:%M")
        self._new_day(today)
        ts = now.timestamp()
        if spot:
            if self.spots and self.spots[-1][0] > ts - 0.5:
                self.spots[-1] = (ts, float(spot))
            else:
                self.spots.append((ts, float(spot)))
        if self.position is not None:
            if hm >= EXIT_AT:
                ev = self._close(now, book, "square_off")
                if ev is not None:
                    self.levels = None
                return ev
            opened = str(self.position.get("opened_at") or "")
            try:
                age = ts - datetime.fromisoformat(opened).timestamp()
            except ValueError:
                age = 0.0
            if age >= HOLD_S:
                ev = self._close(now, book, "time_stop")
                if ev is not None:
                    self.levels = None
                return ev
            return self._exit_step(now, book)
        if not (FIRST_ENTRY <= hm <= LAST_ENTRY) or not spot or not minute_feed:
            return None
        if self.trend_minute != hm:  # EMA9 / EMA21 on today's closed 1-minute candles, once a minute
            closes = [float(b["c"]) for b in (minute_feed.get("bars_today") or [])
                      if isinstance(b, dict) and b.get("c") is not None and str(b.get("t") or "").startswith(today)
                      and str(b["t"])[11:16] < hm]
            self.trend, self.trend_minute = ema_side(closes), hm
        old = [s for t, s in self.spots if t <= ts - WINDOW_S]
        if not old or self.spots[0][0] > ts - WINDOW_S - 5:
            return None  # not 60 s of spot yet
        move = float(spot) - old[-1]
        side = 1 if (self.trend > 0 and move >= self.move_pts) else -1 if (self.trend < 0 and -move >= self.move_pts) else 0
        if not side:
            return None
        self.last_signal = {"at": now.strftime("%H:%M:%S"), "side": side, "move": round(move, 2),
                            "pressure": round(pressure, 3) if pressure else None}
        if self.pressure_min > 0 and pressure is None:
            self.last_reject = "no order-book pressure (future's buy / sell quantity missing)"
            return None
        if self.pressure_min > 0 and ((side > 0 and pressure < self.pressure_min)
                                      or (side < 0 and pressure > 1 / self.pressure_min)):
            self.last_reject = f"pressure {pressure:.2f} against the move"
            return None
        leg = "ce" if side > 0 else "pe"
        v = {"nifty": round(float(spot), 2), "votes": {"ema_trend": self.trend, "move_60s": round(move, 2),
                                                        "pressure": round(pressure, 3) if pressure else None},
             "sum": side, "bar": hm,
             "why": f"NIFTY {move:+.1f} pts in {WINDOW_S}s with the EMA9/21 trend, future buy/sell qty {pressure if pressure else float('nan'):.2f}"}
        ev = self._buy(now, minute_feed, book, leg, v)
        return ev

    def on_frame(self, *, now: datetime, feed: dict[str, Any], book: QuoteSource) -> dict[str, Any] | None:
        raise NotImplementedError("the scalper runs on on_tick (every second)")

    def snapshot(self, book: QuoteSource | None = None) -> dict[str, Any]:
        snap = super().snapshot(book)
        snap.pop("last_vote", None)
        snap["trend"] = {1: "UP", -1: "DOWN"}.get(self.trend, "—")
        snap["last_signal"] = self.last_signal
        book_rule = (f"the future's buy/sell qty ≥ {self.pressure_min:g} (≤ {1 / self.pressure_min:.2f} down)"
                     if self.pressure_min > 0 else "no order-book check")
        snap["window"] = (f"every second {FIRST_ENTRY}-{LAST_ENTRY}: NIFTY ≥ {self.move_pts:g} pts in {WINDOW_S}s with the "
                          f"EMA9/21 trend, {book_rule} → "
                          f"{self.lots} lot{'s' if self.lots != 1 else ''} ATM CE / PE at the ask · stop −{self.stop_pts:g}; at each "
                          f"+{self.target_step:g} the stop locks {self.lock_pts:g} below, target +{self.target_step:g} "
                          f"more · time stop {HOLD_S // 60} min · square-off {EXIT_AT} · tick test (1 lot) "
                          + ("−₹43 a trade" if self.move_pts >= MOVE_PTS else "≈ −₹79 a trade, ~43 a day"))
        return snap
