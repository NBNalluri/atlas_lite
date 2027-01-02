"""Vol-buy paper book: buy the ATM straddle only when a trained size model expects much more NIFTY movement to the
close than the straddle's price implies. Paper only, never live.

Operator's call, 4 Dec 2026, after the buying deep-dive (doc/research/buying-mindmap.md, study 13):
- Model: gradient-boosted forecast of |NIFTY move from T to 15:10| (19 inputs: recent 1-min ranges, the day's range and
  move, gap, VIX level / changes, time, weekday, previous 1 / 5-day ranges, previous moves, overnight VIX change, today's
  range so far vs normal), trained on 2019-05..2022-12 NIFTY + VIX only, exported to vol_buy_model.json (pure Python).
- R = forecast / implied move to 15:10 (ATM straddle x sqrt(minutes to 15:10 / trading minutes to expiry)).
- At 09:30, 10:00, 11:00, 12:00, 13:00, 14:00 on NON-expiry days: R >= the 2023-24 top-10% cut (1.11) -> buy 1 lot ATM
  CE + PE at the asks (one trade a day). Exit: straddle worth +50% of its cost (take profit), -25% (stop), else 15:10.
- Research (real 1-min option prices): top 10%, one a day, +Rs 272 / +Rs 512 a trade 2023-24 / 2025-26, positive in all
  5 model settings tried, but t ~1.2 and ~40 trades a year — a LEAD, built to collect new days.
- Needs the previous 5 sessions' NIFTY OHLC and VIX close: kept in vol_buy_daily.json (seed once with
  scripts/seed_vol_buy_daily.py; the book appends each day at 15:29-15:40).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from atlas_lite.agent_gates import NSE_HOLIDAYS
from atlas_lite.kite_charges import kite_nfo_charges
from atlas_lite.metrics import quote_ltp
from atlas_lite.instruments import round_atm_strike

STRATEGY = "vol_buy"
LEDGER_NAME = "paper_vol_buy.jsonl"
# Second book (operator's call 1 Jan 2027): same model and exits, R cut 1.25 and the straddle priced at the bid / ask
# mid. Research 2023-26 by R band (straddle held to 15:10, a trade): 1.11-1.25 +Rs 95 / -Rs 66, 1.25-1.50 +Rs 449 /
# +Rs 360; fresh replay 19 Aug - 22 Dec 2026 (vol_buy_replay.py): R < 1.25 -Rs 3,442 on 3, R >= 1.25 +Rs 5,926 on 5.
# The cut was read off those numbers (one more trial): a side-by-side comparison, the 1.113 book stays the control.
R125_STRATEGY = "vol_buy_r125"
R125_LEDGER_NAME = "paper_vol_buy_r125.jsonl"
R125_NAME = "Vol-buy R ≥ 1.25 · bid/ask mid (comparison)"
R125_CUT = 1.25
DAILY_NAME = "vol_buy_daily.json"
NAME = "Vol-buy · size model vs straddle price"
MODEL_FILE = Path(__file__).with_name("vol_buy_model.json")
SLOTS = ("09:30", "10:00", "11:00", "12:00", "13:00", "14:00")
EXIT_AT = "15:10"
TAKE_PROFIT, STOP = 0.50, 0.25
LOT_DEFAULT = 65


def paper_vol_buy_enabled() -> bool:
    return os.environ.get("ATLAS_LITE_PAPER_VOL_BUY", "1").strip().lower() in ("1", "true", "yes")


def _mins(hm: str) -> int:
    return int(hm[:2]) * 60 + int(hm[3:5])


def _hm(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


class TreeModel:
    """sklearn HistGradientBoostingRegressor exported as node lists: [value, feature, threshold, missing_left, left,
    right, is_leaf]. Prediction = baseline + the sum of the trees' leaf values."""

    def __init__(self, path: Path = MODEL_FILE) -> None:
        m = json.loads(path.read_text(encoding="utf-8"))
        self.baseline, self.trees, self.r_cut = float(m["baseline"]), m["trees"], float(m["r_cut"])
        self.features, self.version, self.parity = list(m["features"]), str(m.get("version") or ""), m.get("parity", [])

    def predict(self, x: list[float]) -> float:
        out = self.baseline
        for nodes in self.trees:
            i = 0
            while True:
                value, f, thr, miss_left, left, right, leaf = nodes[i]
                if leaf:
                    out += value
                    break
                v = x[f]
                i = (left if miss_left else right) if v is None or v != v else (left if v <= thr else right)
        return out


def trading_days_after(d: date, until: date) -> int:
    """Trading days x with d < x <= until (weekends and NSE holidays skipped)."""
    n, x = 0, d
    while x < until:
        x += timedelta(days=1)
        if x.weekday() < 5 and x.isoformat() not in NSE_HOLIDAYS:
            n += 1
    return n


def chain_symbol(ce_symbol: str, atm: int, strike: int, side: str) -> str:
    return f"{ce_symbol[: -(len(str(atm)) + 2)]}{int(strike)}{side}"


def build_inputs(bars: list[dict[str, Any]], prev_days: list[dict[str, float]], vix: float, vix_chg: float,
                 vix_15: float, hm_last: str, weekday: int, t_minute: int) -> list[float] | None:
    """The model's 19 inputs at decision minute t_minute (bars = today's closed 1-min candles, last = t_minute - 1;
    prev_days = the previous sessions oldest -> newest, each {o, h, l, c, vix_close})."""
    if len(bars) < 10 or len(prev_days) < 5:
        return None
    rng = [float(b["h"]) - float(b["l"]) for b in bars]
    def mean_last(k: int) -> float:
        xs = rng[-k:]
        return sum(xs) / len(xs)
    hi, lo = max(float(b["h"]) for b in bars), min(float(b["l"]) for b in bars)
    o, c = float(bars[0]["o"]), float(bars[-1]["c"])
    p1, p2 = prev_days[-1], prev_days[-2]
    r = [(p["h"] - p["l"]) / p["o"] * 100 for p in prev_days[-5:]]
    r1, r5 = r[-1], sum(r) / 5
    vix_open = vix - vix_chg
    return [mean_last(5), mean_last(15), mean_last(30), mean_last(60), hi - lo, abs(c - o), abs(o - p1["c"]),
            vix, vix_chg, vix - vix_15, float(_mins(hm_last)), float(weekday),
            r1, r5, abs(p1["c"] - p1["o"]) / p1["o"] * 100, abs(p1["c"] / p2["c"] - 1) * 100,
            vix_open - p1["vix_close"], ((hi - lo) / o * 100) / max(r5, 1e-6), float(_mins(EXIT_AT) - t_minute)]


@dataclass
class PaperVolBuy:
    path: Path
    daily_path: Path | None = None
    lot_size: int = LOT_DEFAULT
    strategy: str = STRATEGY
    name: str = NAME
    wants_prev_day: bool = False
    model: TreeModel | None = None
    r_cut: float | None = None  # None: the model file's cut (1.113)
    use_mid: bool = False  # price the straddle for R at the bid / ask mid (else the last traded price)
    record_daily: bool = True  # False: read the shared daily history, never write it (the second book)
    day: str = ""
    done_minute: str = ""
    position: dict[str, Any] | None = None
    trades: int = 0
    realized: float = 0.0
    traded_today: bool = False
    last_reject: str | None = None
    last_slot: dict[str, Any] | None = None
    vix_by_min: dict[str, float] = field(default_factory=dict)
    daily_written: str = ""

    def __post_init__(self) -> None:
        if self.model is None:
            self.model = TreeModel()
        if self.r_cut is None:
            self.r_cut = self.model.r_cut
        if self.daily_path is None:
            self.daily_path = self.path.with_name(DAILY_NAME)

    # ---- ledger ----
    def _append(self, ev: dict[str, Any]) -> dict[str, Any] | None:
        ev = {"strategy": self.strategy, "mode": "paper", "live_orders": False, **ev}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ev, separators=(",", ":"), default=str) + "\n")
        except OSError:
            return None
        return ev

    def _new_day(self, today: str) -> None:
        if self.day == today:
            return
        # An unclosed straddle is never dropped at a day change (a 15:10 buy-back that found no quotes keeps retrying
        # through the evening): it is restored from the whole ledger and sold at the next session's first quotes.
        self.day, self.position, self.trades, self.realized, self.traded_today = today, None, 0, 0.0, False
        self.vix_by_min, self.last_slot, self.done_minute = {}, None, ""
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.is_file() else []
        except OSError:
            lines = []
        opened: dict[str, dict[str, Any]] = {}
        for line in lines:
            if '"open"' not in line and '"close"' not in line:  # quick skip of slot lines (any JSON spacing)
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            k, on_today = ev.get("event"), ev.get("day") == today
            if k == "open":
                opened.setdefault(str(ev.get("trade_id")), {})[str(ev.get("leg"))] = ev
                self.traded_today = self.traded_today or on_today
            elif k == "close":
                opened.pop(str(ev.get("trade_id")), None)
                if on_today:
                    self.realized += float(ev.get("pnl") or 0)
                    if ev.get("leg") == "pe":
                        self.trades += 1
        for tid, legs in opened.items():  # restart while holding (today or an earlier day): restore the straddle
            if "ce" in legs and "pe" in legs:
                ce, pe = legs["ce"], legs["pe"]
                self.position = {"trade_id": tid, "day": str(ce.get("day") or tid[:10]), "strike": ce.get("strike"),
                                 "ce_symbol": ce["symbol"], "pe_symbol": pe["symbol"],
                                 "ce_fill": float(ce["fill"]), "pe_fill": float(pe["fill"]), "qty": int(ce.get("qty") or self.lot_size),
                                 "cost": float(ce["fill"]) + float(pe["fill"]), "opened_at": ce.get("ts")}

    def decision_due(self, now: datetime) -> bool:
        hm = now.strftime("%H:%M")
        if "15:29" <= hm <= "15:40":  # once after the close: append today's OHLC + VIX close to the daily history
            return self.daily_written != now.strftime("%Y-%m-%d") and hm != self.done_minute and now.second >= 3
        return hm != self.done_minute and now.second >= 3 and "09:15" <= hm <= EXIT_AT

    # ---- daily history ----
    def _daily(self) -> dict[str, dict[str, float]]:
        try:
            return json.loads(self.daily_path.read_text(encoding="utf-8")) if self.daily_path and self.daily_path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _prev_days(self, today: str) -> list[dict[str, float]]:
        d = self._daily()
        return [d[k] for k in sorted(d) if k < today and all(x in d[k] for x in ("o", "h", "l", "c", "vix_close"))][-5:]

    def _record_day(self, today: str, bars: list[dict[str, Any]], vix: float | None) -> None:
        if not self.record_daily:
            self.daily_written = today
            return
        if self.daily_written == today or not bars or vix is None:
            return
        d = self._daily()
        d[today] = {"o": float(bars[0]["o"]), "h": max(float(b["h"]) for b in bars), "l": min(float(b["l"]) for b in bars),
                    "c": float(bars[-1]["c"]), "vix_close": float(vix)}
        keep = dict(sorted(d.items())[-30:])
        try:
            self.daily_path.write_text(json.dumps(keep, indent=0), encoding="utf-8")
            self.daily_written = today
        except OSError:
            pass

    # ---- trading ----
    def _bid(self, book: Any, sym: str) -> float | None:
        q = book.get(sym) or {}
        b = q.get("bid")
        return float(b) if b else quote_ltp(q)

    def _price(self, book: Any, sym: str) -> float | None:
        """Straddle leg price for R: last trade, or (use_mid) the bid / ask mid when both sides are quoted."""
        q = book.get(sym) or {}
        if self.use_mid:
            b, a = q.get("bid"), q.get("ask")
            if b and a and float(b) > 0 and float(a) >= float(b):
                return (float(b) + float(a)) / 2
        return quote_ltp(q)

    def _ask(self, book: Any, sym: str) -> float | None:
        q = book.get(sym) or {}
        a = q.get("ask")
        return float(a) if a else quote_ltp(q)

    def _close(self, now: datetime, book: Any, why: str) -> dict[str, Any] | None:
        pos = self.position
        if pos is None:
            return None
        bc, bp = self._bid(book, pos["ce_symbol"]), self._bid(book, pos["pe_symbol"])
        if bc is None or bp is None:
            return None
        q = int(pos["qty"])
        ch = kite_nfo_charges([(pos["ce_fill"], q, "buy"), (pos["pe_fill"], q, "buy"), (max(0.05, bc), q, "sell"),
                               (max(0.05, bp), q, "sell")])["total"]
        gross_ce, gross_pe = (bc - pos["ce_fill"]) * q, (bp - pos["pe_fill"]) * q
        evs = []
        for leg, sym, fill, out, gross in (("ce", pos["ce_symbol"], pos["ce_fill"], bc, gross_ce),
                                           ("pe", pos["pe_symbol"], pos["pe_fill"], bp, gross_pe)):
            evs.append(self._append({"event": "close", "ts": now.isoformat(), "day": self.day, "trade_id": pos["trade_id"],
                                     "leg": leg, "symbol": sym, "strike": pos["strike"], "qty": q, "entry": fill,
                                     "exit": round(out, 2), "reason": why, "pnl": round(gross - ch / 2, 2)}))
        pnl = round(gross_ce + gross_pe - ch, 2)
        self.realized = round(self.realized + pnl, 2)
        self.trades += 1
        self.position = None
        return {**(evs[-1] or {}), "pnl_trade": pnl}

    def on_frame(self, *, now: datetime, feed: dict[str, Any], book: Any) -> dict[str, Any] | None:
        today, hm = now.strftime("%Y-%m-%d"), now.strftime("%H:%M")
        self._new_day(today)
        pos = self.position
        if pos is not None:  # every second: take profit / stop on the bids, 15:10
            bc, bp = self._bid(book, pos["ce_symbol"]), self._bid(book, pos["pe_symbol"])
            if str(pos.get("day") or today) != today:  # left from an earlier session: sell at the first quotes
                live = now.weekday() < 5 and today not in NSE_HOLIDAYS and "09:16" <= hm <= "15:30"
                return self._close(now, book, "late_exit") if live else None
            if hm >= EXIT_AT:
                return self._close(now, book, "exit_1510")
            if bc is not None and bp is not None:
                val = bc + bp
                if val >= pos["cost"] * (1 + TAKE_PROFIT):
                    return self._close(now, book, "take_profit")
                if val <= pos["cost"] * (1 - STOP):
                    return self._close(now, book, "stop")
        if not self.decision_due(now) or not feed or feed.get("error"):
            return None
        self.done_minute = hm
        if feed.get("vix") is not None:
            self.vix_by_min[hm] = float(feed["vix"])
        bars = [b for b in (feed.get("bars_today") or []) if isinstance(b, dict) and str(b.get("t") or "").startswith(today)
                and str(b["t"])[11:16] < hm and b.get("c") is not None]
        if hm >= "15:29":
            self._record_day(today, bars, feed.get("vix"))
            return None
        if hm not in SLOTS or pos is not None:
            return None
        return self._slot(now, hm, feed, book, bars)

    def _slot(self, now: datetime, hm: str, feed: dict[str, Any], book: Any, bars: list[dict[str, Any]]) -> dict[str, Any] | None:
        today = self.day
        expiry = str(feed.get("expiry") or "")[:10]
        def log(action: str, **kw: Any) -> None:
            self.last_slot = {"hm": hm, "action": action, **kw}
            self._append({"event": "slot", "ts": now.isoformat(), "day": today, "hm": hm, "action": action, **kw})
        if not expiry or expiry == today:
            log("expiry day: no trade" if expiry == today else "no expiry in the feed")
            return None
        if self.traded_today:
            log("already traded today")
            return None
        vix, vix_chg = feed.get("vix"), feed.get("vix_chg")
        m15 = _hm(_mins(hm) - 15)  # vix_by_min[k] is read at minute k = the close of candle k-1
        older = [k for k in self.vix_by_min if k <= m15]
        if vix is None or vix_chg is None:
            log("no VIX")
            return None
        vix_15 = self.vix_by_min[max(older)] if older else float(vix) - float(vix_chg)
        prev = self._prev_days(today)
        x = build_inputs(bars, prev, float(vix), float(vix_chg), float(vix_15), str(bars[-1]["t"])[11:16] if bars else hm,
                         now.weekday(), _mins(hm))
        if x is None:
            log(f"not enough history ({len(prev)}/5 previous days, {len(bars)} candles)")
            return None
        forecast = self.model.predict(x)
        spot = float(bars[-1]["c"])
        K = round_atm_strike(spot, 50)
        atm, ce_sym0 = int(feed.get("atm") or 0), str(feed.get("ce_symbol") or "")
        if not atm or not ce_sym0:
            log("no option symbols")
            return None
        ce_sym, pe_sym = chain_symbol(ce_sym0, atm, K, "CE"), chain_symbol(ce_sym0, atm, K, "PE")
        ce, pe = self._price(book, ce_sym), self._price(book, pe_sym)
        if not ce or not pe:
            log("no straddle quote", strike=K)
            return None
        n_left = trading_days_after(date.fromisoformat(today), date.fromisoformat(expiry))
        left = (_mins("15:30") - _mins(hm)) + 375 * n_left
        implied = (ce + pe) * math.sqrt((_mins(EXIT_AT) - _mins(hm)) / left)
        R = forecast / implied if implied > 0 else 0.0
        info = {"forecast_pts": round(forecast, 1), "implied_pts": round(implied, 1), "R": round(R, 3),
                "cut": round(self.r_cut, 3), "strike": K}
        if R < self.r_cut:
            log("no trade: the price already covers the expected move", **info)
            return None
        ca, pa = self._ask(book, ce_sym), self._ask(book, pe_sym)
        if not ca or not pa:
            log("no ask", **info)
            return None
        q = int(self.lot_size)
        tid = f"{today}-{hm}"
        for leg, sym, fill in (("ce", ce_sym, ca), ("pe", pe_sym, pa)):
            self._append({"event": "open", "ts": now.isoformat(), "day": today, "trade_id": tid, "leg": leg, "symbol": sym,
                          "strike": K, "qty": q, "fill": round(fill, 2), "entry": round(fill, 2), "side": "long", "nifty": spot,
                          "reason": f"model expects {forecast:.0f} pts to 15:10 vs {implied:.0f} priced (R {R:.2f} ≥ {self.r_cut:.2f})"})
        self.position = {"trade_id": tid, "day": today, "strike": K, "ce_symbol": ce_sym, "pe_symbol": pe_sym, "ce_fill": round(ca, 2),
                         "pe_fill": round(pa, 2), "qty": q, "cost": round(ca + pa, 2), "opened_at": now.isoformat()}
        self.traded_today = True
        log("buy straddle", **info)
        return {"event": "open", "trade_id": tid, "strike": K}

    def snapshot(self, book: Any | None = None) -> dict[str, Any]:
        pos = None
        if self.position is not None:
            p = self.position
            val = None
            if book is not None:
                bc, bp = self._bid(book, p["ce_symbol"]), self._bid(book, p["pe_symbol"])
                if bc is not None and bp is not None:
                    val = round(bc + bp, 2)
            pos = {**p, "value": val, "open_pnl": None if val is None else round((val - p["cost"]) * p["qty"], 0),
                   "take_profit_at": round(p["cost"] * (1 + TAKE_PROFIT), 2), "stop_at": round(p["cost"] * (1 - STOP), 2)}
        return {"ok": True, "mode": "paper", "enabled": True, "live_orders": False, "book": self.strategy, "name": self.name,
                "day": self.day, "position": pos, "trades_today": self.trades, "realized_today": round(self.realized, 2),
                "last_slot": self.last_slot, "history_days": len(self._prev_days(self.day or "9999")),
                "window": "09:30 / 10:00 / 11:00 / 12:00 / 13:00 / 14:00 on non-expiry days · buy the ATM straddle when the "
                          f"size model expects ≥ {self.r_cut:.2f}× the move the price implies to 15:10 · +50% take "
                          "profit / −25% stop / 15:10 · one a day · research +₹272 / +₹512 a trade (t ≈ 1.2, a lead)"}
