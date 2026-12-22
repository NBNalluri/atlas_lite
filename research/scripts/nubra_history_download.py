#!/usr/bin/env python3
"""Download Nubra's 1-second history (best bid / ask, last price, volume, OI) before it ages out.

Nubra keeps intraday intervals (< 1d) for about 3 months only, so run a backfill once and then this
script every trading day after 15:35 IST; it skips files it already has.

Groups (--groups, comma list; default nifty_idx,nifty_fut,nifty_opt):
  nifty_idx   NIFTY index (NSE)
  nifty_fut   NIFTY front-month future (NSE)
  nifty_opt   NIFTY nearest weekly expiry, strikes covering the day's range +- --strikes (CE and PE)
  sensex_idx  SENSEX index (BSE)
  sensex_opt  SENSEX nearest weekly expiry, same strike rule
  nifty_mon   NIFTY month-end options (expire with the future), same strike rule
  nifty_opt2 / sensex_opt2   the following weekly expiry (calendars)
  banknifty / finnifty / midcpnifty / niftynxt50 / bankex / sensex50: _idx, _fut, _mon (monthly-only options)
  stocks      NSE and BSE quotes of the same stocks (--stocks, or data/arb_universe.json --universe large)
Fields: close, l1bid, l1ask, cumulative_volume (+ cumulative_oi for F&O; --greeks adds iv_mid, delta).

Expired contracts are not in today's refdata, so their names are built in the exchange style
(weekly NIFTY2611326000CE, monthly NIFTY26JAN26000CE, future NIFTY26JANFUT). --check compares these
formatters with today's live names first; if they disagree the script stops and prints examples.
Each expiry date is found by asking for the ATM call on the candidate days (holiday shifts).

Output: data/nubra/history/<group>/<YYYY-MM-DD>/<chunk>.npz, arrays "<symbol>|<field>|ts" (raw epoch,
unit as sent) and "<symbol>|<field>|v" (raw values, prices in paise). Empty days (holidays) leave a
.empty marker. A day's plan is in plan.json.

Usage (Nubra venv, see nubra_common.py):
  data/nubra/venv/bin/python research/scripts/nubra_history_download.py --check
  data/nubra/venv/bin/python research/scripts/nubra_history_download.py --days 90 --dry-run
  data/nubra/venv/bin/python research/scripts/nubra_history_download.py --days 90 --groups nifty_idx,nifty_fut,nifty_opt,sensex_idx,sensex_opt
  data/nubra/venv/bin/python research/scripts/nubra_history_download.py --days 1        # daily, after 15:35
Rate limit: historical 60 requests a minute; this script spaces requests 1.1 s apart.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nubra_common as nc  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
OUT = nc.NUBRA_DIR / "history"
GAP_S = 1.1
INTERVAL = "1s"  # set by --interval; 1s history is kept ~7 calendar days, 1m about 4 months (checked 22 Dec 2026)
SPEC = {  # asset, exchange, strike step, weekly expiry weekday (Mon=0), index name
    "nifty": ("NIFTY", "NSE", 50, 1, "NIFTY"),
    "sensex": ("SENSEX", "BSE", 100, 3, "SENSEX"),
    # monthly-only index options (use the _mon group): NSE last Tuesday, BSE last Thursday
    "banknifty": ("BANKNIFTY", "NSE", 100, 1, "BANKNIFTY"),
    "finnifty": ("FINNIFTY", "NSE", 50, 1, "FINNIFTY"),
    "midcpnifty": ("MIDCPNIFTY", "NSE", 25, 1, "MIDCPNIFTY"),
    "niftynxt50": ("NIFTYNXT50", "NSE", 100, 1, "NIFTYNXT50"),
    "bankex": ("BANKEX", "BSE", 100, 3, "BANKEX"),
    "sensex50": ("SENSEX50", "BSE", 50, 3, "SENSEX50"),
}


class Api:
    def __init__(self, md):
        self.md = md
        self.last = 0.0
        self.calls = 0

    def series(self, exchange, typ, values, fields, day: date | None, interval=None, start=None, end=None):
        """One historical_data call -> {symbol: {field: (ts array, value array)}}."""
        wait = GAP_S - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        interval = interval or INTERVAL
        if day is not None:  # NSE / BSE session 09:15-15:30 IST = 03:45-10:00 UTC
            start, end = f"{day}T03:44:00.000Z", f"{day}T10:01:00.000Z"
        req = {"exchange": exchange, "type": typ, "values": list(values), "fields": list(fields),
               "startDate": start, "endDate": end, "interval": interval, "intraDay": False, "realTime": False}
        for attempt in range(4):
            try:
                self.last = time.time()
                self.calls += 1
                resp = self.md.historical_data(req)
                break
            except Exception as e:  # SDK raises BadRequestError / ServerError / RetryLimitExceeded
                msg = str(e)
                if "429" in msg or "ServerError" in type(e).__name__ or "Retry" in type(e).__name__:
                    time.sleep(5 * (attempt + 1))
                    continue
                print(f"    request failed ({type(e).__name__}): {msg[:200]}")
                return None  # failed: callers write nothing, so a later run retries
        else:
            return None
        out = {}
        if resp is None or not resp.result:
            return out
        for chart in resp.result:
            for entry in chart.values or []:
                for sym, sc in entry.items():
                    d = {}
                    for f in fields:
                        pts = getattr(sc, f, None) or []
                        if pts:
                            ts = np.array([p.timestamp or 0 for p in pts], dtype=np.int64)
                            v = np.array([np.nan if p.value is None else p.value for p in pts], dtype=float)
                            d[f] = (ts, v)
                    if d:
                        out[sym] = d
        return out


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for sym, fields in data.items():
        for f, (ts, v) in fields.items():
            arrays[f"{sym}|{f}|ts"] = ts
            arrays[f"{sym}|{f}|v"] = v
    np.savez_compressed(path, **arrays)


def trading_days(n: int) -> list[date]:
    today = datetime.now(IST).date()
    if datetime.now(IST).hour < 16:  # today's session not finished (and not yet in history)
        today -= timedelta(days=1)
    days, d = [], today
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d -= timedelta(days=1)
    return sorted(days)


def daily_ranges(api: Api, spec, days) -> dict:
    """{day: (low, high)} of the index in rupees from 1d candles (one call)."""
    asset, ex, step, wd, idx = spec
    s = api.series(ex, "INDEX", [idx], ["open", "high", "low", "close"], None, interval="1d",
                   start=f"{days[0] - timedelta(days=3)}T00:00:00.000Z", end=f"{days[-1] + timedelta(days=1)}T23:59:00.000Z") or {}
    out = {}
    d = s.get(idx) or next(iter(s.values()), {})
    if "high" in d and "low" in d:
        for t, hi, lo in zip(d["high"][0], d["high"][1], d["low"][1]):
            ns = nc.to_ns(int(t))
            if ns:
                day = datetime.fromtimestamp(ns / 1e9, IST).date()
                out[day] = (lo / 100.0, hi / 100.0)
    return out


class Expiries:
    """Weekly expiry on/after a day, confirmed against Nubra (holiday shifts), cached on disk."""

    def __init__(self, api: Api, spec, cache: Path):
        self.api, self.spec, self.cache = api, spec, cache
        self.known = json.loads(cache.read_text()) if cache.exists() else {}

    def live_expiries(self) -> set:
        if not hasattr(self, "_live"):
            asset, ex = self.spec[0], self.spec[1]
            df = nc.refdata()
            d = df[(df["asset"] == asset) & (df["exchange"] == ex) & (df["derivative_type"] == "OPT")]
            self._live = {date(int(str(int(e))[:4]), int(str(int(e))[4:6]), int(str(int(e))[6:])) for e in d["expiry"].dropna().unique()}
        return self._live

    def name(self, exp: date, k: int, opt: str) -> str:
        asset, ex, step, wd, _ = self.spec
        nominal_last = nc.last_weekday_of_month(exp.year, exp.month, wd)
        monthly = exp >= nominal_last - timedelta(days=2)  # last expiry of the month (shifted or not)
        return (nc.monthly_name if monthly else nc.weekly_name)(asset, exp, k, opt)

    def for_day(self, day: date, atm: int) -> date | None:
        asset, ex, step, wd, _ = self.spec
        nominal = day + timedelta(days=(wd - day.weekday()) % 7)
        key = nominal.isoformat()
        if key in self.known:
            v = self.known[key]
            exp = date.fromisoformat(v) if v else None
            return exp if exp is None or exp >= day else self.for_day(nominal + timedelta(days=1), atm)
        found = None
        live = self.live_expiries()
        for cand in (nominal, nominal - timedelta(days=1), nominal - timedelta(days=2), nominal + timedelta(days=1)):
            if cand in live and cand >= day:  # not expired yet: today's contract list is the truth
                return cand
        for cand in (nominal, nominal - timedelta(days=1), nominal - timedelta(days=2), nominal + timedelta(days=1)):
            if cand < day or cand.weekday() >= 5 or (live and cand >= min(live)):
                continue
            sym = self.name(cand, atm, "CE")
            s = self.api.series(ex, "OPT", [sym], ["close"], None, interval="1d",
                                start=f"{day}T00:00:00.000Z", end=f"{cand}T23:59:00.000Z")
            if s:
                found = cand
                break
        self.known[key] = found.isoformat() if found else None
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        self.cache.write_text(json.dumps(self.known, indent=1))
        return found


def front_future_name(asset: str, wd: int, day: date) -> str:
    last = nc.last_weekday_of_month(day.year, day.month, wd)
    if day > last:
        y, m = (day.year + 1, 1) if day.month == 12 else (day.year, day.month + 1)
        last = nc.last_weekday_of_month(y, m, wd)
    return nc.future_name(asset, last)


def run_group(api: Api, group: str, days: list[date], a) -> None:
    fo_fields = ["close", "l1bid", "l1ask", "cumulative_volume", "cumulative_oi"] + (["iv_mid", "delta"] if a.greeks else [])
    if group == "stocks":
        syms = [s.strip() for s in a.stocks.split(",") if s.strip()]
        if not syms and a.universe:
            u = json.loads((nc.ROOT / "data" / "arb_universe.json").read_text())
            syms = [x if isinstance(x, str) else x.get("nse") for x in u.get(a.universe, [])]
        pairs = nc.nse_bse_pairs(syms)
        print(f"  {len(pairs)} NSE/BSE pairs (ISIN-matched) of {len(syms)} symbols")
        for day in days:
            for ex, col in (("NSE", 0), ("BSE", 1)):
                names = [p[col]["stock_name"] for p in pairs.values()]
                for i in range(0, len(names), 5):
                    path = OUT / group / str(day) / f"{ex}_{a.universe or 'list'}_{i // 5:03d}.npz"
                    if path.exists() or path.with_suffix(".empty").exists():
                        continue
                    if a.dry_run:
                        print(f"  {day} {ex} {names[i:i + 5]}")
                        continue
                    data = api.series(ex, "STOCK", names[i:i + 5], ["close", "l1bid", "l1ask", "cumulative_volume"], day)
                    if data is None:
                        continue
                    save(path, data) if data else (path.parent.mkdir(parents=True, exist_ok=True), path.with_suffix(".empty").touch())
        return

    spec = SPEC[group.split("_")[0]]
    asset, ex, step, wd, idx = spec
    kind = group.split("_")[1]
    for day in days:
        ddir = OUT / group / str(day)
        if kind == "idx":
            path = ddir / "index.npz"
            if path.exists() or path.with_suffix(".empty").exists():
                continue
            if a.dry_run:
                print(f"  {day} {ex} INDEX {idx}")
                continue
            data = api.series(ex, "INDEX", [idx], ["close", "value"], day)
            if data is None:
                continue
            save(path, data) if data else (ddir.mkdir(parents=True, exist_ok=True), path.with_suffix(".empty").touch())
        elif kind == "fut":
            path = ddir / "future.npz"
            if path.exists() or path.with_suffix(".empty").exists():
                continue
            sym = front_future_name(asset, wd, day)
            if a.dry_run:
                print(f"  {day} {ex} FUT {sym}")
                continue
            data = api.series(ex, "FUT", [sym], fo_fields, day)
            if data is None:
                continue
            save(path, data) if data else (ddir.mkdir(parents=True, exist_ok=True), path.with_suffix(".empty").touch())
    if kind not in ("opt", "opt2", "mon"):
        return

    ranges = daily_ranges(api, spec, days)
    exps = Expiries(api, spec, OUT / f"{group.split('_')[0]}_expiries.json")
    for day in days:
        ddir = OUT / group / str(day)
        if (ddir / "done").exists() or (ddir / "index.empty").exists():
            continue
        if day not in ranges:  # no 1d candle (e.g. today): take the range from the 1s index series
            f = OUT / f"{group.split('_')[0]}_idx" / str(day) / "index.npz"
            if f.exists():
                z = np.load(f)
                vals = [z[k] for k in z.files if k.endswith("|v")]
            else:
                s = api.series(ex, "INDEX", [idx], ["close"], day) or {}
                vals = [v for d in s.values() for (_, v) in d.values()]
            vals = [v[v > 0] for v in vals if len(v)]
            if not vals or not len(vals[0]):
                print(f"  {day}: no index data (holiday?)")
                continue
            ranges[day] = (float(vals[0].min()) / 100.0, float(vals[0].max()) / 100.0)
        lo, hi = ranges[day]
        k_lo = int(lo // step) * step - a.strikes * step
        k_hi = int(-(-hi // step)) * step + a.strikes * step
        atm = int(round((lo + hi) / 2 / step) * step)
        if kind == "mon":  # month-end contract (same expiry as the future): conversion / reversal tests
            last = nc.last_weekday_of_month(day.year, day.month, wd)
            if day > last:
                y, mo = (day.year + 1, 1) if day.month == 12 else (day.year, day.month + 1)
                last = nc.last_weekday_of_month(y, mo, wd)
            exp = last  # nominal date; the month-end name carries only the month
        else:
            exp = exps.for_day(day, atm)
            if kind == "opt2" and exp is not None:  # the following weekly expiry (calendar spreads)
                exp = exps.for_day(exp + timedelta(days=1), atm)
        if exp is None:
            print(f"  {day}: no expiry found near {day} (name format? run --check)")
            continue
        mk = (lambda k, o: nc.monthly_name(asset, exp, k, o)) if kind == "mon" else (lambda k, o: exps.name(exp, k, o))
        syms = [mk(k, o) for k in range(k_lo, k_hi + step, step) for o in ("CE", "PE")]
        plan = {"day": str(day), "expiry": str(exp), "low": lo, "high": hi, "symbols": syms}
        if a.dry_run:
            print(f"  {day} exp {exp} strikes {k_lo}-{k_hi}: {len(syms)} symbols, {-(-len(syms) // 5)} requests")
            continue
        ddir.mkdir(parents=True, exist_ok=True)
        (ddir / "plan.json").write_text(json.dumps(plan, indent=1))
        failed = False
        for i in range(0, len(syms), 5):
            path = ddir / f"opt_{i // 5:03d}.npz"
            if path.exists():
                continue
            data = api.series(ex, "OPT", syms[i:i + 5], fo_fields, day)
            if data is None:
                failed = True
                continue
            missing = [x for x in syms[i:i + 5] if x not in data]
            if missing:
                print(f"    {day} no data: {missing}")
            save(path, data)
        if failed:
            continue
        (ddir / "done").touch()
        print(f"  {day} exp {exp}: {len(syms)} options saved ({api.calls} calls so far)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="PROD", choices=["PROD", "UAT"])
    ap.add_argument("--days", type=int, default=1, help="last N weekdays (90 for the first backfill)")
    ap.add_argument("--groups", default="nifty_idx,nifty_fut,nifty_opt")
    ap.add_argument("--strikes", type=int, default=5, help="strikes beyond the day's range on each side")
    ap.add_argument("--stocks", default="", help="comma list of NSE symbols for the stocks group")
    ap.add_argument("--universe", default="", choices=["", "small", "mid", "large"],
                    help="take the stocks group from data/arb_universe.json")
    ap.add_argument("--interval", default="1s", choices=["1s", "1m"],
                    help="1s (last ~7 days only) -> data/nubra/history; 1m (about 4 months) -> data/nubra/history_1m")
    ap.add_argument("--greeks", action="store_true", help="also iv_mid and delta for F&O")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; no 1s downloads")
    ap.add_argument("--check", action="store_true", help="compare our contract names with live refdata, exit")
    a = ap.parse_args()

    global INTERVAL, OUT
    INTERVAL = a.interval
    OUT = nc.NUBRA_DIR / ("history" if a.interval == "1s" else "history_1m")
    client = nc.login(a.env)
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    for asset, ex in {(SPEC[g.split("_")[0]][0], SPEC[g.split("_")[0]][1]) for g in groups if g != "stocks"}:
        res = nc.check_name_formats(asset, ex)
        print(f"name check {ex} {asset}: weekly {res['weekly']}, monthly {res['monthly']}, neither {res['neither']}; "
              f"futures e.g. {res['fut_examples']}")
        if res["neither"] and not (res["weekly"] or res["monthly"]):
            print(f"  our formatters do not match Nubra's names, e.g. {res['examples']}; fix nubra_common before downloading")
            return
    if a.check:
        return

    from nubra_python_sdk.marketdata.market_data import MarketData

    api = Api(MarketData(client))
    days = trading_days(a.days)
    print(f"{len(days)} weekdays {days[0]} .. {days[-1]}, groups {groups}")
    for g in groups:
        print(f"[{g}]")
        run_group(api, g, days, a)
    print(f"done, {api.calls} requests")


if __name__ == "__main__":
    main()
