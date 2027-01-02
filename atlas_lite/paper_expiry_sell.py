"""Expiry-week NIFTY and SENSEX selling paper books, with VIX deciding whether the straddle trades; 1 lot each.
Paper only, never Kite orders. The research below is NIFTY's unless marked SENSEX.

Research (6 Nov 2026, real NSE option prices Apr 2019 – Nov 2026, rules picked on 2019–23 and
judged on 2024–26; scratchpad fresh_search.py / sell_dynamic.py / sell_combo.py):

- expiry_eve_strangle*: at the open one session before expiry, sell the call nearest F*(1+0.5%)
  and the put nearest F*(1-0.5%). Per-leg stop: buy back a leg once it costs 2x its sale price
  (+100%). Hold the rest to expiry day, close 15:14. Per week, 1 lot: +Rs 2,151 / +Rs 1,732
  (t 4.3 / 4.1); with 5% wings +Rs 1,403 / +Rs 1,296.
- expiry_day_straddle*: at the open on expiry day, only if VIX >= 13, sell the ATM straddle.
  Per-leg stop at +50%. Close 15:14. +Rs 1,595 / +Rs 1,527 (t 4.6 / 4.0); 5% wings
  +Rs 1,092 / +Rs 1,309. VIX < 13 days earned ~nothing.
- Both together with 5% wings (fits Rs 2.5L margin): +Rs 2,659 / +Rs 2,510 a week, worst week
  -Rs 31k / -Rs 15k, no losing year. Doubling lots at VIX >= 17 adds profit but more drawdown (worst week
  -Rs 87k in Mar 2020); 1 lot always has the best profit per unit of drawdown in both periods (8 Nov
  re-test, scratchpad rich_premium.py), so the books trade 1 lot. ``size_up_vix`` can switch doubling back on.

Wings, when set, are bought first at the strikes nearest F*(1 +- 5%), as backtested, and
held to the close. Fills: sells at bid, buys at ask, else last price -/+ SLIP_PTS. Kite charges.
Positions carry overnight and are restored from the ledger after a restart.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Protocol
from zoneinfo import ZoneInfo

from atlas_lite.agent_gates import _is_nse_trading_day
from atlas_lite.kite_charges import kite_nfo_charges
from atlas_lite.live_eve_strangle import LiveShortStrangle
from atlas_lite.log_util import get_logger
from atlas_lite.metrics import depth_fill, quote_ask, quote_bid, quote_ltp
from atlas_lite.minute_bars import hm_ge, hm_lt
from atlas_lite.paper_weekly_sell import sessions_until

IST = ZoneInfo("Asia/Kolkata")
ENTRY_AT = (9, 16)
ENTRY_CLOSED = (9, 30)
EXIT_AT = (15, 14)
MARKET_OPEN, MARKET_CLOSE = (9, 15), (15, 30)  # stops are checked only while the market trades
SLIP_PTS = 1.0
DEFAULT_LOT_SIZE = 65
SIZE_UP_VIX: float | None = None  # 1 lot always; 17.0 doubled lots at VIX >= 17 until 8 Nov 2026
# Live orders (operator's call 22 Dec 2026): only the SENSEX eve-close strangle, on a day its dashboard box is ticked and
# the host allows it. Overnight NRML on BSE (an exception to the same-day rule for this book); live_eve_strangle.py.
LIVE_BOOK = "sensex_eve_close_strangle"
LIVE_ENV = "ATLAS_LITE_SENSEX_EVE_LIVE_ALLOWED"
LIVE_LOTS_ENV = "ATLAS_LITE_SENSEX_EVE_LIVE_LOTS"
LIVE_FLAG_NAME = "sensex_eve_live.json"
LIVE_LEDGER_NAME = "live_sensex_eve.jsonl"
LIVE_MARGIN_HEADROOM = 1.10  # funds must cover Kite's basket margin for the two sells + 10%


def live_lots() -> int:
    """Lots for the live trade only (paper size is each book's own "lots", 50 on the eve-close books from 1 Jan 2027).
    Default 1; set on the host, never above 10."""
    try:
        n = int(os.environ.get(LIVE_LOTS_ENV, "1").strip())
    except ValueError:
        return 1
    return max(1, min(10, n))

BOOKS: dict[str, dict[str, Any]] = {
    # Retired 21 Nov 2026 (operator's call): superseded by the ±1% book below (the 14 Nov head-to-head found the 5% wings
    # lowered results). No new trades; the position opened 20 Nov runs to its stops / the 23 Nov expiry close.
    "expiry_eve_strangle": {"index": "nifty", "ledger": "paper_expiry_eve_strangle.jsonl", "sessions": 1, "dist": 0.005,
                            "wing_pct": 0.05, "stop": 1.0, "min_vix": None, "name": "Expiry-eve strangle ±0.5% (5% wings)",
                            "retired": True},
    # 14 Nov 2026 head-to-head winner (scratchpad sell_best.py / sell_robust.py, 2026 STT): ±1%, no wings, per-leg
    # stop +100%. Per week, 1 lot: +Rs 1,524 / +Rs 1,253 (t 3.7 / 4.7), max drawdown -Rs 25k / -Rs 16k, every year
    # positive; still t >= 2.8 with stop fills 5% worse and sales 3% cheaper. Wings and the VIX gate lowered results.
    "expiry_eve_strangle_1pct": {"index": "nifty", "ledger": "paper_expiry_eve_strangle_1pct.jsonl", "sessions": 1,
                                 "dist": 0.01, "wing_pct": None, "stop": 1.0, "min_vix": None,
                                 "name": "Expiry-eve strangle ±1% (no wings)"},
    # From 21 Nov 2026 (operator's call) the tested version: plain ATM straddle, +50% leg stop, no wings, no VIX gate
    # (wide-band re-run: +Rs 1,580 / +Rs 1,572 per expiry, t 4.6 / 4.0; the 14 Nov head-to-head found wings and the
    # VIX >= 13 gate lowered results). Trades to 17 Nov had 5% wings and the VIX gate.
    "expiry_day_straddle": {"index": "nifty", "ledger": "paper_expiry_day_straddle.jsonl", "sessions": 0, "dist": 0.0,
                            "wing_pct": None, "stop": 0.5, "min_vix": None, "name": "Expiry-day straddle (no wings)"},
    # SENSEX (BSE, Thursday expiry). India VIX (NIFTY options) stands in for SENSEX volatility; charges use the NSE
    # schedule (BSE's option transaction charge is within ~0.003% of NSE's).
    # 14 Nov 2026, real BSE prices Jan 2024 - Nov 2026, 150 expiries (scratchpad sensex_sell_bt.py), 1 lot at
    # SENSEX 82,000: expiry-day strangle +-0.5%, +50% leg stop, no wings +Rs 956 / +Rs 1,364 a week (t 2.4 / 4.6,
    # 2024 / 2025-26), worst week -Rs 5k; best of 7 variants and the only one with t >= 2 in both. The expiry-eve
    # strangle (5% wings) was the weakest (-Rs 183 / +Rs 852) and was retired that day (ledger kept).
    # Retired 2 Dec 2026 (operator's call, shrink to the expiry-selling core): paper -Rs 4,241 on 2 expiries.
    "sensex_expiry_day_strangle": {"index": "sensex", "ledger": "paper_sensex_expiry_day_strangle.jsonl", "sessions": 0,
                                   "dist": 0.005, "wing_pct": None, "stop": 0.5, "min_vix": None,
                                   "name": "SENSEX expiry-day strangle ±0.5% (no wings)", "retired": True},
    # Retired 21 Nov 2026 (operator's call): not proven on real BSE prices (day ATM straddle +Rs 529 / +Rs 1,569 a week,
    # t 0.7 / 3.3: fails 2024). Ledger kept; no new trades.
    "sensex_expiry_day_straddle": {"index": "sensex", "ledger": "paper_sensex_expiry_day_straddle.jsonl", "sessions": 0,
                                   "dist": 0.0, "wing_pct": 0.05, "stop": 0.5, "min_vix": 13.0,
                                   "name": "SENSEX expiry-day straddle (5% wings)", "retired": True},
    # Non-expiry days (21 Nov 2026, operator's call): sold at 09:16, closed the same day at 15:14; never on an expiry day.
    # (a) +-0.5% strangle, +100% leg stop. Real NSE O/H/L/C 2019-05..2026-11, 1,467 non-expiry days, crash days kept,
    #     2026 costs (scratchpad daily_sell.py): +Rs 711 / +Rs 374 a day (t 4.3 / 2.6), worst day -Rs 30k, every year >= 0.
    # (b) the marketfeed-telugu video's rule: OTM call and put priced nearest Rs 50, +30% leg stop, -Rs 2,000 day stop
    #     (1% of ~Rs 2L margin). Same data, no day stop (scratchpad premium_strangle.py): non-expiry +Rs 69 / -Rs 4 a
    #     day: run side by side to compare on real prices.
    # Both retired 2 Dec 2026 (operator's call): (a) real 09:16 prices -Rs 1,553 a day over 25 days (open-print trap),
    # paper -Rs 233 on 4 days; (b) backtest ~Rs 0 a day, paper +Rs 1,469 on 4 days (luck-sized). Ledgers kept.
    "daily_strangle_05": {"index": "nifty", "ledger": "paper_daily_strangle_05.jsonl", "sessions": 0, "dist": 0.005,
                          "wing_pct": None, "stop": 1.0, "min_vix": None, "kind": "daily",
                          "name": "Daily strangle ±0.5% (non-expiry days)", "retired": True},
    "daily_premium50": {"index": "nifty", "ledger": "paper_daily_premium50.jsonl", "sessions": 0, "dist": 0.0,
                        "wing_pct": None, "stop": 0.3, "min_vix": None, "kind": "daily", "target_premium": 50.0,
                        "day_stop_rs": 2000.0, "name": "Daily ₹50-premium strangle (non-expiry days)", "retired": True},
    # 1 Dec 2026 (operator's call): NIFTY expiry-afternoon straddle sale. Real quotes (recorder depth tape), all 8 expiries
    # 6 Oct - 23 Nov 2026: sell the ATM CE+PE at the bids at 13:00, buy back at the asks at 15:10, Kite charges:
    # +Rs 1,578 a lot, 8/8 won, worst +Rs 518 (scratchpad sell_scalp_real.py). Model: +Rs 3,259 a day since the closing
    # auction (11/14) but -Rs 1,590 in 2024 - Jul 2026, so the edge is a closing-auction-era effect. Leg stop +100%:
    # the worst leg rise in the 8 days was +60% (a +50% stop would have cut 3 winning days).
    "expiry_afternoon_straddle": {"index": "nifty", "ledger": "paper_expiry_afternoon_straddle.jsonl", "sessions": 0,
                                  "dist": 0.0, "wing_pct": None, "stop": 1.0, "min_vix": None,
                                  "entry_at": (13, 0), "entry_closed": (13, 15), "exit_at": (15, 10),
                                  "name": "Expiry-afternoon straddle 13:00 → 15:10"},
    # 2 Dec 2026 (operator's call), from the selling search (doc/research/selling-search.md): SENSEX, sell at ~15:25
    # the session before expiry, ±0.5% strangle, per-leg stop +50%, held over the night to the expiry-day 15:14 close.
    # Real BSE prices Jan 2024 - Nov 2026 (scratchpad sell_sensex.py), close entries: +Rs 1,043 / +Rs 1,201 a week
    # (t 3.2 / 3.3) search / test; with sales 3% cheaper and stops 20% worse +Rs 754 / +Rs 999 (t 2.3 / 2.8); 82% of
    # weeks won, worst week -Rs 17.5k. BSE's close overstated a 15:30 sale by 2-4% on 3 checked eves, so the paper book
    # sells at the real bid. Not in the sample: an overnight gap of 4-5% would cost ~Rs 65-75k a lot. skip_expiries:
    # expiry dates whose eve night carries a known event (Budget, election result, ...); empty = trade every week.
    "sensex_eve_close_strangle": {"index": "sensex", "ledger": "paper_sensex_eve_close_strangle.jsonl", "sessions": 1,
                                  "dist": 0.005, "wing_pct": None, "stop": 0.5, "min_vix": None,
                                  "entry_at": (15, 25), "entry_closed": (15, 29), "exit_at": (15, 14),
                                  "skip_expiries": (), "lots": 50,  # paper 50 lots from 1 Jan 2027 (operator's call)
                                  "hmm_shadow": True,  # 2 Jan 2027: record the HMM regime on each trade (shadow)
                                  "name": "SENSEX eve-close strangle ±0.5% (15:25)"},
    # 1 Jan 2027 (operator's call: "let both books run"): the SENSEX rule above on NIFTY, as a paper COMPARISON. It
    # failed its backtests on NIFTY: real 1-minute prices Aug 2023 - Jul 2026 +Rs 125 a week (t 0.3), worst week -Rs 60k
    # (scratchpad eve_intraday.py); daily closes 2024-26 +Rs 450 a week (t 1.1). The NIFTY book that passed is the
    # +-1% eve strangle above. Never live on this evidence.
    "nifty_eve_close_strangle": {"index": "nifty", "ledger": "paper_nifty_eve_close_strangle.jsonl", "sessions": 1,
                                 "dist": 0.005, "wing_pct": None, "stop": 0.5, "min_vix": None,
                                 "entry_at": (15, 25), "entry_closed": (15, 29), "exit_at": (15, 14),
                                 "skip_expiries": (), "lots": 50,  # paper 50 lots from 1 Jan 2027 (operator's call)
                                 "hmm_shadow": True,  # 2 Jan 2027: record the HMM regime on each trade (shadow)
                                 "name": "NIFTY eve-close strangle ±0.5% (15:25, comparison)"},
}


def paper_expiry_sell_enabled() -> bool:
    raw = os.environ.get("ATLAS_LITE_PAPER_EXPIRY_SELL", "1").strip().lower()
    return raw in ("1", "true", "yes")


class QuoteSource(Protocol):
    def get(self, symbol: str) -> dict[str, Any] | None: ...


def nearest(strikes: list[int], target: float) -> int | None:
    return min(strikes, key=lambda k: (abs(k - target), k)) if strikes else None


def lots_for_vix(vix: float | None, size_up_vix: float | None = SIZE_UP_VIX) -> int:
    return 2 if (size_up_vix is not None and vix is not None and vix >= size_up_vix) else 1


@dataclass
class Leg:
    strike: int
    opt: str  # "CE" | "PE"
    sign: int  # -1 sold, +1 bought
    symbol: str
    entry: float  # last traded price at entry (stops are measured from it)
    fill: float  # paper fill price
    mark: float | None = None
    exit: float | None = None  # set once the leg is closed (stop)


@dataclass
class ExpiryPosition:
    day: str
    expiry: str
    opened_at: str
    legs: list[Leg]
    qty: int
    charges_open: float
    vix: float | None
    credit: float = 0.0  # net credit per unit at entry (fills)
    realized: float = 0.0  # points x qty already booked by leg stops (before charges)
    charges_stops: float = 0.0


@dataclass
class PaperExpirySell:
    path: Path
    strategy: str
    sessions: int = 1
    dist: float = 0.005
    wing_pct: float | None = 0.05
    stop: float = 1.0
    min_vix: float | None = None
    size_up_vix: float | None = SIZE_UP_VIX
    lot_size: int = DEFAULT_LOT_SIZE
    lots: int = 1  # paper lots a trade (the live trade has its own size: live_lots())
    hmm_shadow: bool = False  # record the HMM calm / normal / wild state on each open (never acts); 2 Jan 2027
    name: str = ""
    retired: bool = False  # no new trades; an open position still runs to its stops or the expiry close
    entry_at: tuple[int, int] = ENTRY_AT  # entry window [entry_at, entry_closed) and the expiry-day close (IST)
    entry_closed: tuple[int, int] = ENTRY_CLOSED
    exit_at: tuple[int, int] = EXIT_AT
    skip_expiries: tuple[str, ...] = ()  # ISO expiry dates not traded (event nights)
    position: ExpiryPosition | None = None
    entered_for: str = ""  # expiry already entered (one trade per weekly expiry)
    last_reject: str | None = None
    last_event: dict[str, Any] | None = None
    on_event: Callable[[dict[str, Any]], None] | None = field(default=None, repr=False)  # e.g. the dry-run order log
    # Live (LIVE_BOOK only; set by the engine through attach_live()): real orders on a day live_flag is on.
    order_client: Any = field(default=None, repr=False)
    live_flag: Any = field(default=None, repr=False)  # DayLiveFlag
    margin_fn: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = field(default=None, repr=False)
    live_path: Path | None = None
    live: LiveShortStrangle | None = field(default=None, repr=False)
    live_entered_for: str = ""  # expiry a live trade was started (or skipped) for
    live_last: dict[str, Any] | None = None  # last live_close / live_skip line, for the dashboard
    _log: Any = field(default_factory=lambda: get_logger("atlas_lite.paper_expiry_sell"), repr=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self._restore()

    # ---- live (real orders) ----

    def attach_live(self, *, order_client: Any, live_flag: Any, live_path: Path,
                    margin_fn: Callable[[list[dict[str, Any]]], dict[str, Any]] | None) -> None:
        self.order_client, self.live_flag, self.margin_fn = order_client, live_flag, margin_fn
        self.live_path = Path(live_path)
        self._restore_live()

    def _live_append(self, event: dict[str, Any]) -> dict[str, Any] | None:
        if self.live_path is None:
            return None
        event.setdefault("strategy", self.strategy)
        event.setdefault("ts", datetime.now(IST).isoformat())
        event["live_orders"] = True
        try:
            self.live_path.parent.mkdir(parents=True, exist_ok=True)
            with self.live_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, separators=(",", ":")) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        except OSError as exc:
            self._log.warning("%s live ledger write failed: %s", self.strategy, exc)
            return None
        return event

    def _restore_live(self) -> None:
        if self.live_path is None or not self.live_path.is_file():
            return
        try:
            lines = self.live_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        start: dict[str, Any] | None = None
        events: list[dict[str, Any]] = []
        for line in lines:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = ev.get("event")
            if kind == "live_start":
                start, events = ev, []
                self.live_entered_for = str(ev.get("expiry") or "")
            elif kind == "live_skip":
                self.live_entered_for = str(ev.get("expiry") or "")
                self.live_last = ev
            elif kind == "live_close":
                start, events = None, []
                self.live_last = ev
            elif start is not None:
                events.append(ev)
        if start is not None:
            self.live = LiveShortStrangle.restore(start, events, self._live_append)

    def live_wanted(self) -> bool:
        return bool(self.order_client is not None and self.live_flag is not None and self.live_flag.is_enabled())

    def _live_skip(self, now: datetime, expiry: str, why: str) -> None:
        self.live_entered_for = expiry
        self.live_last = self._live_append({"event": "live_skip", "ts": now.isoformat(), "day": now.strftime("%Y-%m-%d"),
                                            "expiry": expiry, "why": why})
        self._log.warning("LIVE %s skipped: %s", self.strategy, why)

    def _open_live(self, now: datetime, pos: "ExpiryPosition") -> None:
        """Start the live trade on the paper trade's strikes: margin check, durable start line, then both sells."""
        shorts = {leg.opt: leg.symbol for leg in pos.legs if leg.sign < 0}
        if set(shorts) != {"CE", "PE"} or any(leg.sign > 0 for leg in pos.legs):
            return self._live_skip(now, pos.expiry, "not_a_plain_strangle")
        qty = live_lots() * int(self.lot_size)
        orders = []
        for sym in (shorts["CE"], shorts["PE"]):
            exch, ts = sym.split(":", 1) if ":" in sym else ("BFO", sym)
            orders.append({"exchange": exch, "tradingsymbol": ts, "transaction_type": "SELL", "variety": "regular",
                           "product": "NRML", "order_type": "MARKET", "quantity": qty, "price": 0})
        if self.margin_fn is None:
            return self._live_skip(now, pos.expiry, "no_margin_check")
        try:
            m = self.margin_fn(orders)
            need, avail = float(m["required"]), float(m["available"])
        except Exception as exc:  # noqa: BLE001 - no margin reading, no order
            return self._live_skip(now, pos.expiry, f"margin_unavailable:{exc}")
        if need <= 0 or avail < need * LIVE_MARGIN_HEADROOM:
            return self._live_skip(now, pos.expiry,
                                   f"insufficient_margin:avail={avail:.0f}:need={need:.0f}x{LIVE_MARGIN_HEADROOM}")
        self.live_entered_for = pos.expiry
        start = self._live_append({"event": "live_start", "ts": now.isoformat(), "day": pos.day, "expiry": pos.expiry,
                                   "ce_symbol": shorts["CE"], "pe_symbol": shorts["PE"], "qty": qty, "lots": live_lots(),
                                   "stop": self.stop, "margin_required": need, "funds_available": avail})
        if start is None:  # no durable record: no real orders
            self.last_reject = "live_ledger_write_failed"
            return None
        self.live = LiveShortStrangle(day=pos.day, expiry=pos.expiry, ce_symbol=shorts["CE"], pe_symbol=shorts["PE"],
                                      qty=qty, log=self._live_append, stop=self.stop)
        for leg in ("ce", "pe"):
            if not self.live.place(self.order_client, leg, "SELL", qty, pos.day):
                self.last_reject = "live_ledger_write_failed"  # whatever was sent is handled by the live layer
                break
        self._log.warning("LIVE %s started: sell %s / %s x%d (NRML)", self.strategy, shorts["CE"], shorts["PE"], qty)
        return None

    def _live_step(self, now: datetime, book: QuoteSource) -> None:
        ls = self.live
        if ls is None or self.order_client is None:
            return
        today = now.date()
        ltps = {"ce": quote_ltp(book.get(ls.ce_symbol)), "pe": quote_ltp(book.get(ls.pe_symbol))}
        result = ls.step(self.order_client, ltps=ltps, hm=now.strftime("%H:%M"), today=today.isoformat(),
                         trading_day=_is_nse_trading_day(today), exit_at=f"{self.exit_at[0]:02d}:{self.exit_at[1]:02d}")
        if result is None:
            return
        ev = self._live_append({"event": "live_close", "ts": now.isoformat(), "day": today.isoformat(),
                                "expiry": ls.expiry, "opened": ls.day, "qty": ls.qty, **result})
        if ev is None:
            return  # the finished trade stays in memory (phase done, sends nothing); the close is retried next frame
        self.live_last = ev
        self.live = None

    def _append(self, event: dict[str, Any]) -> dict[str, Any] | None:
        event.setdefault("strategy", self.strategy)
        event.setdefault("live_orders", False)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, separators=(",", ":")) + "\n")
        except OSError as exc:
            self._log.warning("%s ledger write failed: %s", self.strategy, exc)
            return None
        self.last_event = event
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception as exc:  # noqa: BLE001 - a listener never breaks the paper book
                self._log.warning("%s event listener failed: %s", self.strategy, exc)
        return event

    def _restore(self) -> None:
        if not self.path.is_file():
            return
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        pos: ExpiryPosition | None = None
        for line in lines:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("strategy") != self.strategy:
                continue
            if ev.get("event") == "skip":
                self.entered_for = str(ev.get("expiry") or "")
            elif ev.get("event") == "open":
                self.entered_for = str(ev.get("expiry") or "")
                pos = ExpiryPosition(
                    day=str(ev["day"]), expiry=str(ev["expiry"]), opened_at=str(ev["ts"]),
                    legs=[Leg(**{k: leg[k] for k in ("strike", "opt", "sign", "symbol", "entry", "fill")}) for leg in ev["legs"]],
                    qty=int(ev["qty"]), charges_open=float(ev["charges_open"]), vix=ev.get("vix"),
                    credit=float(ev.get("credit_fill") or 0.0),
                )
            elif ev.get("event") == "leg_stop" and pos is not None:
                for leg in pos.legs:
                    if leg.symbol == ev.get("leg") and leg.exit is None:
                        leg.exit = float(ev["exit"])
                pos.realized += float(ev.get("pnl_pts_qty") or 0.0)
                pos.charges_stops += float(ev.get("charges") or 0.0)
            elif ev.get("event") == "close":
                pos = None
        self.position = pos

    # ---- pricing ----

    @staticmethod
    def _fill(row: dict[str, Any] | None, selling: bool, qty: int | None = None) -> float | None:
        """Bid / ask (qty given: the average through the visible depth, so 50 paper lots pay for size)."""
        ltp = quote_ltp(row)
        if ltp is None or ltp <= 0:
            return None
        if selling:
            bid = quote_bid(row)
            if bid and bid > 0 and qty:
                bid = depth_fill(row, qty, "sell") or bid
            return bid if bid and bid > 0 else max(0.05, ltp - SLIP_PTS)
        ask = quote_ask(row)
        if ask and ask > 0 and qty:
            ask = depth_fill(row, qty, "buy") or ask
        return ask if ask and ask > 0 else ltp + SLIP_PTS

    # ---- open ----

    def _try_open(self, now: datetime, book: QuoteSource, expiry: date, strikes: list[int],
                  option_symbol: Callable[[int, str], str], atm: int, vix: float | None) -> dict[str, Any] | None:
        if self.min_vix is not None and vix is None:
            self.last_reject = "no_vix"  # retried until the entry window closes
            return None
        if self.min_vix is not None and vix is not None and vix < self.min_vix:
            self.last_reject = f"vix_{vix:.1f}_below_{self.min_vix:g}"
            self.entered_for = expiry.isoformat()  # decided for this expiry: skip
            self._append({"event": "skip", "ts": now.isoformat(), "day": now.strftime("%Y-%m-%d"),
                          "expiry": expiry.isoformat(), "vix": vix, "reason": self.last_reject})
            return None
        ce = quote_ltp(book.get(option_symbol(atm, "CE")))
        pe = quote_ltp(book.get(option_symbol(atm, "PE")))
        if not ce or not pe:
            self.last_reject = "no_atm_quote"
            return None
        F = atm + ce - pe

        def live(opt: str) -> list[int]:
            return [k for k in strikes if (quote_ltp(book.get(option_symbol(k, opt))) or 0) > 0]

        pes, ces = live("PE"), live("CE")
        sc, sp = self._pick_shorts(book, option_symbol, F, ces, pes)
        if sc is None or sp is None:
            self.last_reject = "no_short_strike"
            return None
        spec = []
        if self.wing_pct:
            lc, lp = nearest(ces, F * (1 + self.wing_pct)), nearest(pes, F * (1 - self.wing_pct))
            if lc is None or lp is None or lc <= sc or lp >= sp:
                self.last_reject = "no_wing_strike"
                return None
            spec += [(lc, "CE", +1), (lp, "PE", +1)]  # wings first, as live orders would be
        spec += [(sc, "CE", -1), (sp, "PE", -1)]
        lots = lots_for_vix(vix, self.size_up_vix) * max(1, int(self.lots))
        qty = lots * int(self.lot_size)
        legs: list[Leg] = []
        for k, opt, sign in spec:
            sym = option_symbol(k, opt)
            row = book.get(sym)
            ltp, fill = quote_ltp(row), self._fill(row, selling=sign < 0, qty=qty)
            if not ltp or fill is None:
                self.last_reject = f"no_quote_{k}{opt}"
                return None
            legs.append(Leg(k, opt, sign, sym, round(ltp, 2), round(fill, 2), round(ltp, 2)))
        credit = round(sum(-leg.sign * leg.fill for leg in legs), 2)
        if credit <= 0:
            self.last_reject = "no_credit"
            return None
        charges_open = round(float(kite_nfo_charges([(leg.fill, qty, "sell" if leg.sign < 0 else "buy") for leg in legs])["total"]), 2)
        pos = ExpiryPosition(day=now.strftime("%Y-%m-%d"), expiry=expiry.isoformat(), opened_at=now.isoformat(),
                             legs=legs, qty=qty, charges_open=charges_open, vix=vix, credit=credit)
        ev = self._append({
            "event": "open", "ts": now.isoformat(), "day": pos.day, "expiry": pos.expiry, "side": "short", "style": "short",
            "symbol": ",".join(leg.symbol for leg in legs),
            "legs": [{"strike": leg.strike, "opt": leg.opt, "sign": leg.sign, "symbol": leg.symbol, "entry": leg.entry,
                      "fill": leg.fill} for leg in legs],
            "qty": qty, "lots": lots, "vix": vix, "forward": round(F, 2), "atm": atm,
            "credit_fill": credit, "entry": credit, "charges_open": charges_open,
            "stops": {leg.symbol: round(leg.entry * (1 + self.stop), 2) for leg in legs if leg.sign < 0},
            "reason": self._open_reason(lots, vix),
            **({"hmm": self.hmm_state(pos.day)} if self.hmm_shadow else {}),
        })
        if ev is None:
            return None
        self.position = pos
        self.entered_for = pos.expiry
        self.last_reject = None
        return ev

    def _pick_shorts(self, book: QuoteSource, option_symbol: Callable[[int, str], str], F: float,
                     ces: list[int], pes: list[int]) -> tuple[int | None, int | None]:
        return nearest(ces, F * (1 + self.dist)), nearest(pes, F * (1 - self.dist))

    def _open_reason(self, lots: int, vix: float | None) -> str:
        when = "" if self.entry_at == ENTRY_AT else f"{self.entry_at[0]:02d}:{self.entry_at[1]:02d} entry, "
        return (f"{when}{self.sessions} session(s) to expiry, short ±{self.dist:.1%}"
                + (f", wings {self.wing_pct:.0%}" if self.wing_pct else ", no wings") + f", {lots} lot(s) at VIX {vix}")

    # ---- stops / close ----

    def _leg_stop(self, now: datetime, book: QuoteSource, leg: Leg) -> dict[str, Any] | None:
        pos = self.position
        assert pos is not None
        px = self._fill(book.get(leg.symbol), selling=False, qty=pos.qty)
        if px is None:
            return None
        pts_qty = round((leg.fill - px) * pos.qty, 2)
        charges = round(float(kite_nfo_charges([(px, pos.qty, "buy")])["total"]), 2)
        ev = self._append({"event": "leg_stop", "ts": now.isoformat(), "day": now.strftime("%Y-%m-%d"), "expiry": pos.expiry,
                           "leg": leg.symbol, "entry": leg.fill, "exit": round(px, 2), "mark": leg.mark,
                           "stop_level": round(leg.entry * (1 + self.stop), 2), "pnl_pts_qty": pts_qty, "charges": charges})
        if ev is None:
            return None
        leg.exit = round(px, 2)
        pos.realized += pts_qty
        pos.charges_stops += charges
        return ev

    def _close(self, now: datetime, book: QuoteSource, reason: str) -> dict[str, Any] | None:
        pos = self.position
        if pos is None:
            return None
        known = reason not in ("expiry_missed", "day_missed")
        gross = pos.realized
        fills = []
        exits = []
        for leg in pos.legs:
            if leg.exit is not None:
                exits.append({"strike": leg.strike, "opt": leg.opt, "exit": leg.exit, "stopped": True})
                continue
            px = self._fill(book.get(leg.symbol), selling=leg.sign > 0, qty=pos.qty)
            if px is None:
                px = leg.mark
                known = False
            exits.append({"strike": leg.strike, "opt": leg.opt, "exit": None if px is None else round(px, 2)})
            if px is None:
                continue
            gross += leg.sign * (px - leg.fill) * pos.qty
            if px > 0:
                fills.append((px, pos.qty, "buy" if leg.sign < 0 else "sell"))
        charges = round(pos.charges_open + pos.charges_stops + float(kite_nfo_charges(fills)["total"]), 2)
        pnl = round(gross - charges, 2) if known else None
        ev = self._append({
            "event": "close", "ts": now.isoformat(), "day": now.strftime("%Y-%m-%d"), "expiry": pos.expiry,
            "side": "short", "style": "short", "symbol": ",".join(leg.symbol for leg in pos.legs),
            "opened_at": pos.opened_at, "qty": pos.qty, "vix": pos.vix, "legs": exits,
            "entry": pos.credit, "exit": round(pos.credit - gross / pos.qty, 2) if known else None,
            "pnl_gross": round(gross, 2) if known else None, "charges": charges, "pnl": pnl, "pnl_known": known,
            "reason": reason,
        })
        if ev is None:
            return None
        self.position = None
        return ev

    # ---- frame ----

    def on_frame(self, *, now: datetime, book: QuoteSource, expiry: date | None, strikes: list[int],
                 option_symbol: Callable[[int, str], str] | None, atm: int | None, vix: float | None,
                 allow_entry: bool = True) -> dict[str, Any] | None:
        today = now.date()
        if self.live is not None:
            try:
                self._live_step(now, book)
            except Exception as exc:  # noqa: BLE001 - the paper book carries on; the next frame retries
                self._log.warning("%s live step failed: %s", self.strategy, exc)
        pos = self.position
        if (pos is not None and self.live is None and pos.day == today.isoformat() and self.live_entered_for != pos.expiry
                and hm_lt(now, self.entry_closed) and self.live_wanted()):
            try:  # the switch was ticked after the paper entry, still inside the entry window
                self._open_live(now, pos)
            except Exception as exc:  # noqa: BLE001
                self._log.warning("%s live open failed: %s", self.strategy, exc)
        if pos is not None:
            for leg in pos.legs:
                ltp = quote_ltp(book.get(leg.symbol))
                if ltp is not None and ltp >= 0:
                    leg.mark = ltp
            exp = date.fromisoformat(pos.expiry)
            if today > exp:  # engine was down at the expiry close: book at last marks, P&L unknown
                return self._close(now, book, "expiry_missed")
            if not _is_nse_trading_day(today) or not hm_ge(now, MARKET_OPEN) or not hm_lt(now, MARKET_CLOSE):
                return None
            if today == exp and hm_ge(now, self.exit_at):
                return self._close(now, book, "expiry")
            out = None
            for leg in pos.legs:
                if leg.sign < 0 and leg.exit is None and leg.mark is not None:
                    # Trigger on what the buy-back costs (the ask) when the quote is two-sided and sane; the last trade
                    # alone lagged: the stop fired only after buying back already cost more.
                    row = book.get(leg.symbol)
                    bid, ask = quote_bid(row), quote_ask(row)
                    sane = bool(bid and ask and 0 < bid <= ask and ask - bid <= max(2.0, 0.1 * bid))
                    trig = float(ask) if sane else leg.mark
                    if trig >= leg.entry * (1 + self.stop):
                        out = self._leg_stop(now, book, leg) or out
            if all(leg.exit is not None for leg in pos.legs if leg.sign < 0):
                return self._close(now, book, "all_legs_stopped")
            return out
        if not _is_nse_trading_day(today):
            return None
        if self.retired:
            self.last_reject = "retired"
            return None
        if expiry is None or option_symbol is None or atm is None:
            self.last_reject = "no_chain"  # shown on the dashboard: the index's option chain is not loaded
            return None
        if self.last_reject == "no_chain":
            self.last_reject = None
        if self.entered_for == expiry.isoformat():
            return None
        if not hm_ge(now, self.entry_at) or hm_ge(now, self.entry_closed):
            return None
        if sessions_until(today, expiry) != self.sessions:
            return None
        if not allow_entry:
            self.last_reject = "gate_paused"
            return None
        if expiry.isoformat() in self.skip_expiries:  # a known event night: no trade this week
            self.entered_for = expiry.isoformat()
            self.last_reject = "event_night"
            self._append({"event": "skip", "ts": now.isoformat(), "day": now.strftime("%Y-%m-%d"),
                          "expiry": expiry.isoformat(), "vix": vix, "reason": "event_night"})
            return None
        ev = self._try_open(now, book, expiry, strikes, option_symbol, atm, vix)
        if (ev is not None and self.position is not None and self.live is None and self.live_wanted()
                and self.live_entered_for != self.position.expiry):
            try:
                self._open_live(now, self.position)
            except Exception as exc:  # noqa: BLE001
                self._log.warning("%s live open failed: %s", self.strategy, exc)
        return ev

    def hmm_state(self, day: str) -> dict[str, Any] | None:
        """HMM regime known before `day` from vol_buy_daily.json beside the ledger (shadow: recorded, never acts)."""
        try:
            from atlas_lite.hmm_regime import state_from_file
            return state_from_file(day, self.path.parent / "vol_buy_daily.json")
        except Exception:  # noqa: BLE001 - a missing model or file never blocks a trade
            return None

    def snapshot(self, book: QuoteSource | None = None) -> dict[str, Any]:
        pos = self.position
        body: dict[str, Any] = {
            "ok": True, "mode": "paper", "live_orders": False, "enabled": True, "book": self.strategy,
            "name": self.name or BOOKS.get(self.strategy, {}).get("name", self.strategy),
            "sessions": self.sessions, "min_vix": self.min_vix, "size_up_vix": self.size_up_vix,
            "entry_at": f"{self.entry_at[0]:02d}:{self.entry_at[1]:02d}", "exit_at": f"{self.exit_at[0]:02d}:{self.exit_at[1]:02d}",
            "last_reject": self.last_reject, "position": None, "retired": self.retired,
        }
        if self.hmm_shadow:
            today = datetime.now(IST).strftime("%Y-%m-%d")  # IST day (the container clock is UTC)
            if getattr(self, "_hmm_day", None) != today:
                self._hmm_day, self._hmm_today = today, self.hmm_state(today)
            body["hmm"] = self._hmm_today
        if self.live_flag is not None:
            live = self.live  # the frame runs in a worker thread: read it once
            body["live"] = {"flag": self.live_flag.snapshot(), "lots": live_lots(),
                            "trade": live.snapshot() if live is not None else None, "last": self.live_last}
        if pos is not None:
            open_pts = 0.0
            known = True
            for leg in pos.legs:
                if leg.exit is not None:
                    continue
                m = quote_ltp(book.get(leg.symbol)) if book is not None else leg.mark
                m = m if m is not None else leg.mark
                if m is None:
                    known = False
                    continue
                open_pts += leg.sign * (m - leg.fill)
            body["position"] = {
                "expiry": pos.expiry, "qty": pos.qty, "vix": pos.vix,
                "legs": [f"{'sell' if leg.sign < 0 else 'buy'} {leg.strike} {leg.opt}" + (" (stopped)" if leg.exit is not None else "")
                         for leg in pos.legs],
                "open_pnl": round(pos.realized + open_pts * pos.qty - pos.charges_open - pos.charges_stops, 2) if known else None,
            }
        return body


@dataclass
class PaperDailySell(PaperExpirySell):
    """Non-expiry-day intraday strangle: sold at 09:16-09:30 on a trading day that is not the nearest expiry, one trade a
    day, legs stopped at +stop, everything else bought back at 15:14 the same day. Strikes at F +- dist, or (with
    target_premium) the OTM call and put whose price is nearest that premium. day_stop_rs closes the whole position
    once its marked P&L after charges falls to -day_stop_rs."""

    target_premium: float | None = None
    day_stop_rs: float | None = None
    entered_day: str = ""

    def _restore(self) -> None:
        super()._restore()
        if not self.path.is_file():
            return
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                ev = json.loads(line)
                if ev.get("strategy") == self.strategy and ev.get("event") == "open":
                    self.entered_day = str(ev.get("day") or "")
        except (OSError, json.JSONDecodeError):
            pass

    def _pick_shorts(self, book: QuoteSource, option_symbol: Callable[[int, str], str], F: float,
                     ces: list[int], pes: list[int]) -> tuple[int | None, int | None]:
        if self.target_premium is None:
            return super()._pick_shorts(book, option_symbol, F, ces, pes)
        target = float(self.target_premium)

        def pick(ks: list[int], opt: str) -> int | None:
            px = {k: quote_ltp(book.get(option_symbol(k, opt))) or 0.0 for k in ks}
            px = {k: v for k, v in px.items() if v > 0 and abs(v - target) <= 0.4 * target}
            return min(px, key=lambda k: (abs(px[k] - target), k)) if px else None

        return pick([k for k in ces if k > F], "CE"), pick([k for k in pes if k < F], "PE")

    def _open_reason(self, lots: int, vix: float | None) -> str:
        how = f"premium ≈ ₹{self.target_premium:g}" if self.target_premium is not None else f"±{self.dist:.1%}"
        stop = f", day stop −₹{self.day_stop_rs:,.0f}" if self.day_stop_rs else ""
        return f"non-expiry day, short {how}, leg stop +{self.stop:.0%}{stop}, {lots} lot(s) at VIX {vix}"

    def _try_open(self, now: datetime, book: QuoteSource, expiry: date, strikes: list[int],
                  option_symbol: Callable[[int, str], str], atm: int, vix: float | None) -> dict[str, Any] | None:
        ev = super()._try_open(now, book, expiry, strikes, option_symbol, atm, vix)
        if ev is not None:
            self.entered_day = now.strftime("%Y-%m-%d")
        return ev

    def marked_pnl(self) -> float | None:
        pos = self.position
        if pos is None:
            return None
        open_pts = 0.0
        for leg in pos.legs:
            if leg.exit is None:
                if leg.mark is None:
                    return None
                open_pts += leg.sign * (leg.mark - leg.fill)
        return pos.realized + open_pts * pos.qty - pos.charges_open - pos.charges_stops

    def on_frame(self, *, now: datetime, book: QuoteSource, expiry: date | None, strikes: list[int],
                 option_symbol: Callable[[int, str], str] | None, atm: int | None, vix: float | None,
                 allow_entry: bool = True) -> dict[str, Any] | None:
        today = now.date()
        pos = self.position
        if pos is not None:
            for leg in pos.legs:
                ltp = quote_ltp(book.get(leg.symbol))
                if ltp is not None and ltp >= 0:
                    leg.mark = ltp
            if pos.day != today.isoformat():  # engine was down at 15:14: book at last marks, P&L unknown
                return self._close(now, book, "day_missed")
            if not _is_nse_trading_day(today) or not hm_ge(now, MARKET_OPEN) or not hm_lt(now, MARKET_CLOSE):
                return None
            if hm_ge(now, self.exit_at):
                return self._close(now, book, "day_close")
            out = None
            for leg in pos.legs:
                if leg.sign < 0 and leg.exit is None and leg.mark is not None and leg.mark >= leg.entry * (1 + self.stop):
                    out = self._leg_stop(now, book, leg) or out
            if all(leg.exit is not None for leg in pos.legs if leg.sign < 0):
                return self._close(now, book, "all_legs_stopped")
            if self.day_stop_rs:
                mtm = self.marked_pnl()
                if mtm is not None and mtm <= -float(self.day_stop_rs):
                    return self._close(now, book, "day_stop")
            return out
        if not _is_nse_trading_day(today):
            return None
        if self.retired:
            self.last_reject = "retired"
            return None
        if expiry is None or option_symbol is None or atm is None:
            self.last_reject = "no_chain"
            return None
        if self.last_reject == "no_chain":
            self.last_reject = None
        if self.entered_day == today.isoformat():
            return None
        if not hm_ge(now, self.entry_at) or hm_ge(now, self.entry_closed):
            return None
        if expiry <= today:
            self.last_reject = "expiry_day"  # the expiry books trade today; this book only on other days
            return None
        if not allow_entry:
            self.last_reject = "gate_paused"
            return None
        return self._try_open(now, book, expiry, strikes, option_symbol, atm, vix)

    def snapshot(self, book: QuoteSource | None = None) -> dict[str, Any]:
        body = super().snapshot(book)
        body.update({"kind": "daily", "target_premium": self.target_premium, "day_stop_rs": self.day_stop_rs})
        return body
