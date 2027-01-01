#!/usr/bin/env python3
"""NIFTY option open interest by strike, every trading day from Feb 2019, from NSE's F&O bhavcopies (for the
gamma-flip study, gamma_flip_test.py).

Keeps expiries within 40 days of the day (as atlas_lite/gamma_regime.py does). Writes data/nifty_opt_oi_long.pkl:
  {"days": {"YYYY-MM-DD": [(expiry, strike, "CE"|"PE", open_interest, close), ...]}, "missing": [...]}
Resumable; 3 downloads at a time.

Usage (from atlas_lite/): data/nubra/venv/bin/python research/scripts/gamma_oi_history.py [--start 2019-02-11]
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import pickle
import sys
from datetime import date, timedelta
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from atlas_lite.nse_fo_bhav import _f, _parse_expiry, _s, fetch_fo_bhav_csv  # noqa: E402

OUT = ROOT / "data" / "nifty_opt_oi_long.pkl"
MAX_DAYS = 40
PAR = 3


def parse_day(text: str, day: date) -> list[tuple]:
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        if _s(row, "TckrSymb", "SYMBOL") != "NIFTY":
            continue
        opt = _s(row, "OptnTp", "OPTION_TYP").upper()
        inst = _s(row, "FinInstrmTp", "INSTRUMENT").upper()
        if opt not in ("CE", "PE") or (inst and inst not in ("IDO", "OPTIDX")):
            continue
        exp = _parse_expiry(_s(row, "XpryDt", "EXPIRY_DT"))
        strike = _f(row, "StrkPric", "STRIKE_PR")
        oi = _f(row, "OpnIntrst", "OPEN_INT")
        if exp is None or strike is None or not oi or exp < day or (exp - day).days > MAX_DAYS:
            continue
        rows.append((exp.isoformat(), int(round(strike)), opt, float(oi), _f(row, "ClsPric", "CLOSE")))
    return rows


def load() -> dict:
    return pickle.loads(OUT.read_bytes()) if OUT.is_file() else {"days": {}, "missing": []}


def save(store: dict) -> None:
    tmp = OUT.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(store))
    tmp.replace(OUT)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-02-11")
    ap.add_argument("--end", default=date.today().isoformat())
    a = ap.parse_args()
    store = load()
    done = set(store["days"]) | set(store["missing"])
    d, end, todo = date.fromisoformat(a.start), date.fromisoformat(a.end), []
    while d <= end:
        if d.weekday() < 5 and d.isoformat() not in done:
            todo.append(d)
        d += timedelta(days=1)
    print(f"{len(store['days'])} cached, {len(todo)} to fetch", flush=True)
    sem = asyncio.Semaphore(PAR)

    async def one(client, day):
        async with sem:
            for attempt in range(3):
                try:
                    text = await fetch_fo_bhav_csv(client, day, None, persist=False)
                    break
                except Exception:  # noqa: BLE001
                    await asyncio.sleep(3 * (attempt + 1))
            else:
                text = None
            await asyncio.sleep(0.3)
            return day, (parse_day(text, day) if text else None)

    async with httpx.AsyncClient(timeout=40) as client:
        for i in range(0, len(todo), 30):
            for day, rows in await asyncio.gather(*(one(client, x) for x in todo[i:i + 30])):
                if rows:
                    store["days"][day.isoformat()] = rows
                else:
                    store["missing"].append(day.isoformat())
            save(store)
            print(f"  {min(i + 30, len(todo))}/{len(todo)} · days {len(store['days'])} · missing {len(store['missing'])}",
                  flush=True)
    print("done", len(store["days"]), "days,", len(store["missing"]), "missing")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
