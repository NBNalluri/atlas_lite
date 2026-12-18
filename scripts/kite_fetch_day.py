#!/usr/bin/env python3
"""Fetch one day's Kite 1-minute candles (with OI) for a missed session, so the paper books can be rebuilt.

Fetches: NIFTY 50, INDIA VIX, NIFTY near-month future, NIFTY options of the next two weekly expiries (strikes within
--width of the day's open, CE + PE, with OI), SENSEX index and SENSEX options of the next weekly expiry.
Run inside the container (it uses the live token):
  docker exec atlas-lite python scripts/kite_fetch_day.py --day 2026-12-08
Writes data/backfill/<day>.json: {"meta":..., "series": {"NSE:NIFTY 50": [[hm,o,h,l,c,v,oi],...], ...}}.
Expired contracts drop out of Kite's instrument list after their expiry day, so run it the same evening.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas_lite.config import load_settings  # noqa: E402
from atlas_lite.kite_rest import KiteRest  # noqa: E402

NIFTY, VIX, SENSEX = 256265, 264969, 265


def rows(candles):
    out = []
    for c in candles:
        ts = str(c[0]).replace("T", " ")
        out.append([ts[11:16]] + [float(x) if x is not None else None for x in c[1:7]])
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default=date.today().isoformat())
    ap.add_argument("--width", type=int, default=1000)
    a = ap.parse_args()
    s = load_settings()
    rest = KiteRest(s.api_key, s.access_token)
    day = a.day
    frm, to = f"{day} 09:00:00", f"{day} 15:35:00"
    series, meta = {}, {"day": day, "fetched": []}

    async def get(key, token, oi=0):
        for attempt in range(4):
            try:
                c = await rest.historical_minute(token, from_date=frm, to_date=to, oi=oi)
                series[key] = rows(c)
                return
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    meta.setdefault("errors", []).append(f"{key}: {e}")
                await asyncio.sleep(1.0 + attempt)
            finally:
                await asyncio.sleep(0.36)  # ~3 requests a second

    await get("NSE:NIFTY 50", NIFTY)
    await get("NSE:INDIA VIX", VIX)
    await get("BSE:SENSEX", SENSEX)
    n_open = series["NSE:NIFTY 50"][0][1]
    s_open = series["BSE:SENSEX"][0][1] if series.get("BSE:SENSEX") else None

    nfo = list(csv.DictReader(io.StringIO(await rest.instruments_csv("NFO"))))
    opts = [r for r in nfo if r["name"] == "NIFTY" and r["instrument_type"] in ("CE", "PE") and r["expiry"] >= day]
    exps = sorted({r["expiry"] for r in opts})[:2]
    futs = sorted((r for r in nfo if r["name"] == "NIFTY" and r["instrument_type"] == "FUT"), key=lambda r: r["expiry"])
    if futs:
        await get(f"NFO:{futs[0]['tradingsymbol']}", int(futs[0]["instrument_token"]), oi=1)
    for r in opts:
        if r["expiry"] in exps and abs(float(r["strike"]) - n_open) <= a.width:
            await get(f"NFO:{r['tradingsymbol']}", int(r["instrument_token"]), oi=1)
            meta["fetched"].append({"sym": f"NFO:{r['tradingsymbol']}", "strike": float(r["strike"]),
                                    "opt": r["instrument_type"], "expiry": r["expiry"]})
    if s_open:
        bfo = list(csv.DictReader(io.StringIO(await rest.instruments_csv("BFO"))))
        so = [r for r in bfo if r["name"] == "SENSEX" and r["instrument_type"] in ("CE", "PE") and r["expiry"] >= day]
        sexp = sorted({r["expiry"] for r in so})[:1]
        for r in so:
            if r["expiry"] in sexp and abs(float(r["strike"]) - s_open) <= 3 * a.width:
                await get(f"BFO:{r['tradingsymbol']}", int(r["instrument_token"]), oi=1)
                meta["fetched"].append({"sym": f"BFO:{r['tradingsymbol']}", "strike": float(r["strike"]),
                                        "opt": r["instrument_type"], "expiry": r["expiry"]})
    meta["nifty_expiries"] = exps
    out = ROOT / "data" / "backfill"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{day}.json").write_text(json.dumps({"meta": meta, "series": series}))
    print(f"{day}: {len(series)} series, {sum(len(v) for v in series.values()):,} candles, "
          f"NIFTY expiries {exps}, errors {len(meta.get('errors', []))}")
    await rest.close()


if __name__ == "__main__":
    asyncio.run(main())
