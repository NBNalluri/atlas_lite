"""Indicator vote buyer: 8 standard indicators vote on NIFTY's direction; trailing stop and trailing target on the
option. Paper only, never live, no LLM.

Operator's call, 1 Jan 2027 ("build book, get vote from all these indicators to take position, then use trailing SL
and target"; 50 lots). Built to watch although the offline test FAILED (research/scripts/indicator_trail_buy.py, 712
days 2023-26, real 1-min option prices, 1 lot: -Rs 101 / -Rs 60 a trade in 2023-24 / 2025-26, t -1.4 / -0.9, ~2.3
trades a day; no indicator, vote or exit of 275 tried was positive in both periods). Expect a loss.

Vote, on NIFTY 5-minute bars built from closed 1-minute candles (yesterday's bars warm the indicators up); each
indicator says +1 (up), -1 (down) or 0:
  Supertrend(10, 3) direction · MACD(12, 26, 9) histogram sign · RSI(14) > 55 / < 45 · EMA9 vs EMA21 · close vs the
  day's 09:15 open · ADX(14) > 20 -> the +DI / -DI side · close beyond the 09:15-09:29 range (from 09:29) · close
  beyond yesterday's high / low.
Entry: at a 5-minute close 09:30-14:30 the sum reaches +VOTE_NEED (buy 50 lots of the ATM CE at the ask) or
-VOTE_NEED (ATM PE), and the previous 5-minute bar's sum did not (a fresh signal). One trade at a time, no reverse.
Exits on the option's bid, checked every second:
  stop: entry - STOP_PTS;  trailing target: when the bid reaches entry + TARGET_STEP the trade stays in, the stop
  moves to that target - LOCK_PTS and the next target is TARGET_STEP higher (and so on);  square-off 15:14.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from atlas_lite.paper_g2t10 import PaperG2T10, QuoteSource, _mins

STRATEGY = "indicator_vote"
LEDGER_NAME = "paper_indicator_vote.jsonl"
NAME = "Indicator vote (8) · trailing SL + target · 50 lots"
LOTS = 50
VOTE_NEED = 6  # of 8
STOP_PTS, TARGET_STEP, LOCK_PTS = 20.0, 30.0, 15.0
FIRST_SIGNAL, LAST_SIGNAL, EXIT_AT = "09:30", "14:30", "15:14"
INDICATORS = ("supertrend", "macd", "rsi", "ema", "open", "adx", "orb", "prev_day")


def paper_indicator_vote_enabled() -> bool:
    return os.environ.get("ATLAS_LITE_PAPER_INDICATOR_VOTE", "1").strip().lower() in ("1", "true", "yes")


def bars_5m(bars: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """1-minute bars (t 'YYYY-MM-DD HH:MM', o/h/l/c) -> 5-minute bars aligned to 09:15, each stamped with its last
    minute ('end'). Only complete buckets of the day are kept up to the last 1-minute bar given."""
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for b in bars:
        t = str(b.get("t") or "")
        if len(t) < 16 or b.get("c") is None:
            continue
        m = _mins(t[11:16])
        if m < _mins("09:15") or m >= _mins("15:30"):
            continue
        k = (t[:10], (m - _mins("09:15")) // 5)
        o, h, lo, c = (float(b.get(x) if b.get(x) is not None else b["c"]) for x in ("o", "h", "l", "c"))
        x = out.get(k)
        if x is None:
            out[k] = {"day": t[:10], "end_m": m, "o": o, "h": h, "l": lo, "c": c, "n": 1}
        else:
            x["h"], x["l"], x["c"], x["end_m"], x["n"] = max(x["h"], h), min(x["l"], lo), c, m, x["n"] + 1
    res = []
    for (d, i), x in sorted(out.items()):
        x["end"] = f"{(555 + i * 5 + 4) // 60:02d}:{(555 + i * 5 + 4) % 60:02d}"
        x["complete"] = x["end_m"] == 555 + i * 5 + 4
        res.append(x)
    return res


def _ema(vals: list[float], n: int) -> list[float]:
    k, e, out = 2 / (n + 1), None, []
    for v in vals:
        e = v if e is None else e + (v - e) * k
        out.append(e)
    return out


def _wilder(vals: list[float], p: int) -> list[float]:
    a, out = None, []
    for v in vals:
        a = v if a is None else a + (v - a) / p
        out.append(a)
    return out


def indicator_states(b: list[dict[str, Any]]) -> list[dict[str, float]]:
    """Per 5-minute bar: Supertrend(10, 3) direction, MACD histogram, RSI(14), ADX(14), DI side, EMA9 vs EMA21."""
    n = len(b)
    if n == 0:
        return []
    c = [x["c"] for x in b]
    h = [x["h"] for x in b]
    lo = [x["l"] for x in b]
    tr = [h[0] - lo[0]] + [max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1])) for i in range(1, n)]
    atr10 = _wilder(tr, 10)
    st, fu, fl = [1] * n, [0.0] * n, [0.0] * n
    for i in range(n):
        mid = (h[i] + lo[i]) / 2
        bu, bl = mid + 3 * atr10[i], mid - 3 * atr10[i]
        if i == 0:
            fu[i], fl[i] = bu, bl
            continue
        fu[i] = bu if (bu < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = bl if (bl > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        st[i] = 1 if c[i] > fu[i - 1] else -1 if c[i] < fl[i - 1] else st[i - 1]
    macd = [a - z for a, z in zip(_ema(c, 12), _ema(c, 26))]
    hist = [a - z for a, z in zip(macd, _ema(macd, 9))]
    up = [0.0] + [max(0.0, c[i] - c[i - 1]) for i in range(1, n)]
    dn = [0.0] + [max(0.0, c[i - 1] - c[i]) for i in range(1, n)]
    rsi = [100 - 100 / (1 + u / d) if d else 100.0 for u, d in zip(_wilder(up, 14), _wilder(dn, 14))]
    pdm = [0.0] + [max(0.0, h[i] - h[i - 1]) if (h[i] - h[i - 1]) > (lo[i - 1] - lo[i]) else 0.0 for i in range(1, n)]
    mdm = [0.0] + [max(0.0, lo[i - 1] - lo[i]) if (lo[i - 1] - lo[i]) > (h[i] - h[i - 1]) else 0.0 for i in range(1, n)]
    a14, p14, m14 = _wilder(tr, 14), _wilder(pdm, 14), _wilder(mdm, 14)
    pdi = [100 * p / a if a else 0.0 for p, a in zip(p14, a14)]
    mdi = [100 * m / a if a else 0.0 for m, a in zip(m14, a14)]
    dx = [100 * abs(p - m) / (p + m) if (p + m) else 0.0 for p, m in zip(pdi, mdi)]
    adx = _wilder(dx, 14)
    e9, e21 = _ema(c, 9), _ema(c, 21)
    return [{"st": st[i], "hist": hist[i], "rsi": rsi[i], "adx": adx[i], "di": 1 if pdi[i] > mdi[i] else -1,
             "ema": 1 if e9[i] > e21[i] else -1} for i in range(n)]


def vote_at(b5: list[dict[str, Any]], j: int, ind: list[dict[str, float]], today: str) -> dict[str, Any]:
    """The 8 votes on 5-minute bar j (of today)."""
    x, bar = ind[j], b5[j]
    cl = bar["c"]
    day = [z for z in b5 if z["day"] == today]
    prev = [z for z in b5 if z["day"] < today]
    prev_day = [z for z in prev if z["day"] == prev[-1]["day"]] if prev else []
    day_open = day[0]["o"] if day else cl
    or_bars = [z for z in day if z["end"] <= "09:29"]
    orb = 0
    if bar["end"] >= "09:29" and or_bars:
        orh, orl = max(z["h"] for z in or_bars), min(z["l"] for z in or_bars)
        orb = 1 if cl > orh else -1 if cl < orl else 0
    pd = 0
    if prev_day:
        pdh, pdl = max(z["h"] for z in prev_day), min(z["l"] for z in prev_day)
        pd = 1 if cl > pdh else -1 if cl < pdl else 0
    v = {"supertrend": x["st"], "macd": 1 if x["hist"] > 0 else -1,
         "rsi": 1 if x["rsi"] > 55 else -1 if x["rsi"] < 45 else 0, "ema": x["ema"],
         "open": 1 if cl > day_open else -1 if cl < day_open else 0, "adx": x["di"] if x["adx"] > 20 else 0,
         "orb": orb, "prev_day": pd}
    return {"bar": bar["end"], "nifty": round(cl, 2), "votes": v, "sum": sum(v.values()),
            "rsi": round(x["rsi"], 1), "adx": round(x["adx"], 1)}


@dataclass
class PaperIndicatorVote(PaperG2T10):
    """G2T10's ledger, restart, fills and square-off; the indicator vote decides, trailing levels exit. Paper only."""

    strategy: str = STRATEGY
    name: str = NAME
    lots: int = LOTS
    wants_recent_bars: bool = True  # the engine adds 'bars_recent' (yesterday + today) for the indicators' warm-up
    last_vote: dict[str, Any] | None = None
    levels: dict[str, Any] | None = None  # open trade: stop, target, steps (restored from the ledger)
    stop_pts: float = STOP_PTS
    target_step: float = TARGET_STEP
    lock_pts: float = LOCK_PTS

    def decision_due(self, now: datetime) -> bool:
        hm = now.strftime("%H:%M")
        return hm != self.done_minute and now.second >= 3 and "09:16" <= hm < EXIT_AT

    def _new_day(self, today: str) -> None:
        fresh = self.day != today
        super()._new_day(today)
        if fresh:
            self._restore_levels(today)

    def _restore_levels(self, today: str) -> None:
        """The open trade's stop / target: from its open line, then the latest 'trail' line after it."""
        self.levels = None
        if self.position is None or not self.path.is_file():
            return
        fill = float(self.position["fill"])
        lv = {"stop": round(fill - self.stop_pts, 2), "target": round(fill + self.target_step, 2), "steps": 0}
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for line in lines:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("day") == today and ev.get("event") == "trail" and ev.get("opened_at") == self.position.get("opened_at"):
                lv = {"stop": float(ev["stop"]), "target": float(ev["target"]), "steps": int(ev.get("steps") or 0)}
        self.levels = lv

    def on_frame(self, *, now: datetime, feed: dict[str, Any], book: QuoteSource) -> dict[str, Any] | None:
        today, hm = now.strftime("%Y-%m-%d"), now.strftime("%H:%M")
        self._new_day(today)
        if self.position is not None:
            if hm >= EXIT_AT:
                ev = self._close(now, book, "square_off")
                if ev is not None:
                    self.levels = None
                return ev
            ev = self._exit_step(now, book)
            if ev is not None:
                return ev
        if not self.decision_due(now) or not feed or feed.get("error"):
            return None
        m = _mins(hm)
        if m <= _mins("09:15") or (m - _mins("09:15")) % 5:
            self.done_minute = hm  # not the minute after a 5-minute bar closes
            return None
        raw = feed.get("bars_recent") or feed.get("bars_today") or []
        bars = [b for b in raw if isinstance(b, dict) and str(b.get("t") or "")[:16] < f"{today} {hm}"]
        allb = bars_5m(bars)
        cur = allb[-1] if allb else None
        ready = bool(cur) and cur["day"] == today and _mins(cur["end"]) == m - 1
        if ready and not cur["complete"]:
            # The bar's last 1-minute candle is not in yet: retry every second; late in the minute accept 4 of 5
            # (a minute with no trade never arrives). done_minute is set only once the vote is taken or given up.
            ready = now.second >= 50 and cur["n"] >= 4
        if not ready:
            if now.second >= 50:
                self.done_minute = hm
            return None
        self.done_minute = hm
        b5 = [x for x in allb if x["complete"] or x is cur]
        ind = indicator_states(b5)
        j = len(b5) - 1
        v = vote_at(b5, j, ind, today)
        prev_sum = vote_at(b5, j - 1, ind, today)["sum"] if j >= 1 and b5[j - 1]["day"] == today else 0
        side = 1 if v["sum"] >= VOTE_NEED else -1 if v["sum"] <= -VOTE_NEED else 0
        was = 1 if prev_sum >= VOTE_NEED else -1 if prev_sum <= -VOTE_NEED else 0
        fresh = side != 0 and side != was
        action = "hold" if self.position is not None else "no trade"
        opened = None
        if fresh and self.position is None:
            if not (FIRST_SIGNAL <= v["bar"] <= LAST_SIGNAL):
                action = f"signal outside {FIRST_SIGNAL}-{LAST_SIGNAL}"
            else:
                opened = self._buy(now, feed, book, "ce" if side > 0 else "pe", v)
                action = f"buy {'CE' if side > 0 else 'PE'}" if opened else f"signal, not filled ({self.last_reject})"
        elif fresh:
            action = "hold: signal ignored while in a trade"
        self.last_vote = {**v, "at": hm, "side": side, "fresh": fresh, "action": action}
        last_event = self.last_event
        self._append({"event": "vote", "ts": now.isoformat(), "day": self.day, **self.last_vote})
        self.last_event = opened or last_event  # the card's last event stays the last trade
        return opened

    def _buy(self, now: datetime, feed: dict[str, Any], book: QuoteSource, leg: str,
             v: dict[str, Any]) -> dict[str, Any] | None:
        symbol, strike = feed.get(f"{leg}_symbol"), int(feed.get("atm") or 0)
        if not symbol or not strike:
            self.last_reject = "no_atm_symbol"
            return None
        qty = int(self.lot_size) * max(1, int(self.lots))
        px = self._buy_px(book, str(symbol), qty)  # 50 lots: walk the visible asks
        if not px:
            self.last_reject = "no_quote"
            return None
        ev = self._append({"event": "open", "ts": now.isoformat(), "day": self.day, "leg": leg, "symbol": symbol,
                           "strike": strike, "qty": qty, "lots": self.lots, "fill": round(px, 2),
                           "entry": round(px, 2), "side": "long", "nifty": v["nifty"], "votes": v["votes"],
                           "stop": round(px - self.stop_pts, 2), "target": round(px + self.target_step, 2),
                           "reason": v.get("why") or f"indicator vote {v['sum']:+d} of 8 on the {v['bar']} 5-min bar"})
        if ev is None:
            return None
        self.trades += 1
        self.position = {"leg": leg, "symbol": symbol, "strike": strike, "qty": qty, "fill": round(px, 2),
                         "opened_at": now.isoformat()}
        self.levels = {"stop": round(px - self.stop_pts, 2), "target": round(px + self.target_step, 2), "steps": 0}
        self.last_reject = None
        return ev

    def _exit_step(self, now: datetime, book: QuoteSource) -> dict[str, Any] | None:
        """Every second: raise the trailing levels when the bid reaches the target; sell when it falls to the stop."""
        pos = self.position
        assert pos is not None
        if self.levels is None:
            fill = float(pos["fill"])
            self.levels = {"stop": round(fill - self.stop_pts, 2), "target": round(fill + self.target_step, 2), "steps": 0}
        bid = self._sell_px(book, str(pos["symbol"]))
        if bid is None:
            return None
        lv = self.levels
        stepped = False
        while bid >= lv["target"]:
            lv["stop"] = round(max(lv["stop"], lv["target"] - self.lock_pts), 2)
            lv["target"] = round(lv["target"] + self.target_step, 2)
            lv["steps"] += 1
            stepped = True
        if stepped:
            last_event = self.last_event
            self._append({"event": "trail", "ts": now.isoformat(), "day": self.day, "opened_at": pos.get("opened_at"),
                          "bid": round(bid, 2), **lv})
            self.last_event = last_event
        if bid <= lv["stop"]:
            ev = self._close(now, book, "trail_stop" if lv["steps"] else "stop")
            if ev is not None:
                self.levels = None
            return ev
        return None

    def snapshot(self, book: QuoteSource | None = None) -> dict[str, Any]:
        snap = super().snapshot(book)
        snap.pop("entries_stopped", None)
        snap.pop("losses_today", None)
        if snap.get("position") and self.levels:
            snap["position"].update({"stop": self.levels["stop"], "target": self.levels["target"],
                                     "steps": self.levels["steps"], "lots": self.lots})
        snap["last_vote"] = self.last_vote
        snap["lots"] = self.lots
        snap["window"] = (f"8 indicators vote on 5-min NIFTY bars (Supertrend, MACD, RSI, EMA9/21, day's open, ADX, "
                          f"opening range, yesterday's high/low) · a fresh {VOTE_NEED}+ of 8 at a 5-min close "
                          f"{FIRST_SIGNAL}-{LAST_SIGNAL} buys {self.lots} lots ATM CE / PE at the ask · stop -{STOP_PTS:g}; "
                          f"at each +{TARGET_STEP:g} the stop locks {LOCK_PTS:g} below and the target moves up "
                          f"{TARGET_STEP:g} · square-off {EXIT_AT} · backtest (1 lot) -₹101 / -₹60 a trade")
        return snap
