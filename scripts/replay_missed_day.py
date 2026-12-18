#!/usr/bin/env python3
"""Rebuild the paper books for a session the engine missed (expired Kite token), from Kite 1-minute candles.

Operator 8 Dec 2026: "Kite token is not updated today morning .. can we get the data now and record the books".
1. `scripts/kite_fetch_day.py --day D` saves D's candles (index, VIX, options with OI) to data/backfill/D.json.
2. This script runs the books' OWN code minute by minute on those candles, each on a copy of its ledger with D's
   (frozen-feed) lines removed, and writes the rebuilt lines to data/backfill/replay_D/<ledger>.
   With --apply it backs each ledger up (<ledger>.bak-D) and replaces D's lines with the rebuilt ones (tagged
   "replay": "kite_1m"). Restart the engine afterwards so the books reload their ledgers.

Quotes: no bid / ask in minute candles, so every quote is a last price only (the books then fill at last price ±
their own slippage). 16 readings a minute walk each candle open -> low / high -> high / low -> close, so stops fire near their level.
Not rebuilt: LLM V3 (its decisions came from live Gemini calls) and Vol-buy (rules decide without prices on an expiry
day; its slot lines stay).
Run in the container:  docker exec atlas-lite python scripts/replay_missed_day.py --day 2026-12-08 [--apply]
  [--only paper_model_vote.jsonl,...]  apply only these ledgers (keep books whose day was traded on a live feed)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas_lite.config import load_settings  # noqa: E402
from atlas_lite.kite_rest import KiteRest  # noqa: E402
from atlas_lite.paper_darvas_st import LEDGER_NAME as DARVAS_LEDGER, PaperDarvasST  # noqa: E402
from atlas_lite.paper_expiry_sell import BOOKS as EXPIRY_SELL_BOOKS, PaperExpirySell  # noqa: E402
from atlas_lite.paper_model_vote import (  # noqa: E402
    AGGR_LEDGER_NAME, LEDGER_NAME as VOTE_LEDGER, PaperModelVote)
from atlas_lite.paper_size_colour import LEDGER_NAME as SC_LEDGER, PaperSizeColour  # noqa: E402
from atlas_lite.paper_supertrend_1m import LEDGER_NAME as ST_LEDGER, PaperSupertrend1m  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
DATA = ROOT / "data"
LOT = 65
EXPIRY_BOOKS = ("expiry_eve_strangle_1pct", "expiry_day_straddle", "expiry_afternoon_straddle")


STEPS = 16  # readings a minute (seconds 01, 04, ... 46); steps 5 and 10 land exactly on the extremes


def path_px(r, j):
    """Price at step j of a 1-min candle r = [hm, o, h, l, c, ...]: open -> low -> high -> close for a green candle,
    open -> high -> low -> close for a red one, linear in between (5 steps a leg)."""
    o, h, lo, c = r[1], r[2], r[3], r[4]
    pts = [o, lo, h, c] if c >= o else [o, h, lo, c]
    seg, f = divmod(j * 3 / (STEPS - 1), 1.0) if j < STEPS - 1 else (2, 1.0)
    seg = int(seg)
    return pts[seg] + (pts[seg + 1] - pts[seg]) * f


def strip_day(src: Path, dst: Path, day: str) -> int:
    """Copy a ledger without the lines time-stamped on `day`; returns how many were dropped."""
    kept, dropped = [], 0
    if src.exists():
        for line in src.read_text().splitlines():
            try:
                ts = str(json.loads(line).get("ts") or "")
            except json.JSONDecodeError:
                kept.append(line)
                continue
            if ts.startswith(day):
                dropped += 1
            else:
                kept.append(line)
    dst.write_text("\n".join(kept) + ("\n" if kept else ""))
    return dropped


class Quotes:
    def __init__(self):
        self.rows: dict[str, dict] = {}

    def get(self, symbol):
        return self.rows.get(symbol)


async def prev_close(day: str) -> float:
    s = load_settings()
    rest = KiteRest(s.api_key, s.access_token)
    d0 = (date.fromisoformat(day) - timedelta(days=10)).isoformat()
    c = await rest.historical(256265, "day", from_date=f"{d0} 00:00:00", to_date=f"{day} 00:00:00")
    await rest.close()
    prev = [x for x in c if str(x[0])[:10] < day]
    return float(prev[-1][4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--only", default="", help="comma list of ledger files to apply (default: all rebuilt ledgers)")
    a = ap.parse_args()
    day = a.day
    raw = json.loads((DATA / "backfill" / f"{day}.json").read_text())
    series, meta = raw["series"], raw["meta"]
    out = DATA / "backfill" / f"replay_{day}"
    out.mkdir(parents=True, exist_ok=True)
    pc = asyncio.run(prev_close(day))

    idx = {r[0]: r for r in series["NSE:NIFTY 50"]}
    vix = {r[0]: r for r in series.get("NSE:INDIA VIX", [])}
    exp0 = meta["nifty_expiries"][0]
    sym_of = {(int(f["strike"]), f["opt"]): f["sym"] for f in meta["fetched"]
              if f["sym"].startswith("NFO:") and f["expiry"] == exp0}
    strikes = sorted({k for k, _ in sym_of})
    opt = {sym: {r[0]: r for r in series[sym]} for sym in sym_of.values() if sym in series}
    last_px: dict[str, tuple[float, float | None]] = {}

    def option_symbol(k, side):
        return sym_of.get((int(k), side.upper()), f"NFO:NIFTY?{k}{side}")

    # ---- books, each on a stripped copy of its ledger
    books, paths = {}, {}

    def ledger(name):
        dst = out / name
        n = strip_day(DATA / name, dst, day)
        paths[name] = (dst, n)
        return dst

    books["model_vote"] = PaperModelVote(path=ledger(VOTE_LEDGER), lot_size=LOT)
    from atlas_lite.paper_model_vote import (  # noqa: E402
        AGGR_CONF_CUT as AGGR_CUT, AGGR_FLAT_AFTER_TRAIL, AGGR_NAME, AGGR_STRATEGY)
    books["model_vote_aggr"] = PaperModelVote(path=ledger(AGGR_LEDGER_NAME), lot_size=LOT, strategy=AGGR_STRATEGY,
                                              name=AGGR_NAME, conf_cut=AGGR_CUT, hurdle_min_share=None,
                                              flat_after_trail=AGGR_FLAT_AFTER_TRAIL)
    books["darvas_st"] = PaperDarvasST(path=ledger(DARVAS_LEDGER), lot_size=LOT)
    books["supertrend_1m"] = PaperSupertrend1m(path=ledger(ST_LEDGER), lot_size=LOT)
    books["size_colour"] = PaperSizeColour(path=ledger(SC_LEDGER), lot_size=LOT)
    ebooks = {}
    for name in EXPIRY_BOOKS:
        cfg = EXPIRY_SELL_BOOKS[name]
        ebooks[name] = PaperExpirySell(
            path=ledger(cfg["ledger"]), strategy=name, sessions=cfg["sessions"], dist=cfg["dist"],
            wing_pct=cfg["wing_pct"], stop=cfg["stop"], min_vix=cfg["min_vix"], lot_size=LOT, name=cfg["name"],
            retired=cfg.get("retired", False),
            **{k: cfg[k] for k in ("entry_at", "entry_closed", "exit_at") if k in cfg},
            **({"skip_expiries": tuple(cfg["skip_expiries"])} if cfg.get("skip_expiries") else {}))

    q = Quotes()
    bars: list[dict] = []
    vix_open = None
    hms = sorted(idx)
    for i, hm in enumerate(hms):
        if hm > "15:29":
            break
        run_h = run_l = idx[hm][1]
        for j in range(STEPS):  # walk open -> first extreme -> second extreme -> close, STEPS readings a minute
            now = datetime.fromisoformat(f"{day}T{hm}:{1 + 3 * j:02d}").replace(tzinfo=IST)
            spot = path_px(idx[hm], j)
            run_h, run_l = max(run_h, spot), min(run_l, spot)
            for sym, rows in opt.items():
                r = rows.get(hm)
                if r:
                    last_px[sym] = (path_px(r, j), r[6] if len(r) > 6 else None)
                if sym in last_px:
                    px, oi = last_px[sym]
                    q.rows[sym] = {"last_price": px, "oi": oi}
            v = vix.get(hm)
            if v:
                q.rows["NSE:INDIA VIX"] = {"last_price": path_px(v, j)}
                vix_open = vix_open if vix_open is not None else v[1]
            vx = q.rows.get("NSE:INDIA VIX", {}).get("last_price")
            k0 = int(round(spot / 50) * 50)
            ce, pe = q.get(option_symbol(k0, "CE")), q.get(option_symbol(k0, "PE"))
            fwd = k0 + ce["last_price"] - pe["last_price"] if ce and pe else spot
            atm = int(round(fwd / 50) * 50)
            feed = {"spot": spot, "nifty_ltp": spot, "expiry": exp0, "atm": atm,
                    "ce_symbol": option_symbol(atm, "CE"), "pe_symbol": option_symbol(atm, "PE"),
                    "vix": vx, "vix_chg": (vx - vix_open) if vx is not None and vix_open is not None else None,
                    "prev_day": {"close": pc},
                    "bars_today": bars + [{"t": f"{day} {hm}", "o": idx[hm][1], "h": run_h, "l": run_l, "c": spot}]}
            for name, b in books.items():
                try:
                    b.on_frame(now=now, feed=feed, book=q)
                except Exception as exc:  # noqa: BLE001
                    print(f"{hm} {name} failed: {exc}")
            for name, b in ebooks.items():
                try:
                    b.on_frame(now=now, book=q, expiry=date.fromisoformat(exp0), strikes=strikes,
                               option_symbol=option_symbol, atm=atm, vix=vx, allow_entry=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"{hm} {name} failed: {exc}")
        bars.append({"t": f"{day} {hm}", "o": idx[hm][1], "h": idx[hm][2], "l": idx[hm][3], "c": idx[hm][4]})

    # ---- report and (optionally) apply
    print(f"replay {day}: prev close {pc}, expiry {exp0}, {len(opt)} option series")
    for name, (dst, dropped) in paths.items():
        new = [json.loads(x) for x in dst.read_text().splitlines() if x.strip() and day in x[:400]
               and str(json.loads(x).get("ts") or "").startswith(day)]
        trades = [e for e in new if e.get("event") in ("open", "close", "stop", "leg_stop")]
        pnl = sum(float(e.get("pnl") or e.get("net_pnl") or 0) for e in new if e.get("event") == "close")
        print(f"  {name:36} dropped {dropped:3} frozen lines | rebuilt {len(new):3} lines, {len(trades)} trade lines, "
              f"closed P&L ₹{pnl:+,.0f}")
        for e in trades:
            print(f"      {e.get('event'):6} {str(e.get('ts'))[11:16]} {e.get('leg') or e.get('symbol') or ''} "
                  f"fill {e.get('fill') or e.get('entry')} exit {e.get('exit')} pnl {e.get('pnl')} {e.get('reason') or ''}"[:200])
        if a.apply and (not a.only or name in a.only.split(",")):
            src = DATA / name
            if src.exists():
                shutil.copy2(src, src.with_name(src.name + f".bak-{day}"))
            lines = []
            for x in dst.read_text().splitlines():
                if not x.strip():
                    continue
                e = json.loads(x)
                if str(e.get("ts") or "").startswith(day):
                    e["replay"] = "kite_1m"
                lines.append(json.dumps(e))
            src.write_text("\n".join(lines) + "\n")
    if a.apply:
        print("applied: ledgers replaced (backups *.bak-%s); restart the engine to reload" % day)


if __name__ == "__main__":
    main()
