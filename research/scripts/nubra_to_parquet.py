#!/usr/bin/env python3
"""Convert the raw Nubra downloads (nubra_history_download.py, .npz per chunk) into one Parquet file per day per group:

  data/nubra/parquet/<1s|1m>/<group>/<YYYY-MM-DD>.parquet      (zstd; pandas / polars / DuckDB read it directly)

One row per instrument per timestamp at which any field changed. Columns:
  ts (timestamp, Asia/Kolkata), symbol, exchange, kind (IDX / FUT / CE / PE / EQ), underlying, expiry (date),
  strike (rupees), last, bid, ask (rupees, carried forward within the day), volume (cumulative), oi,
  iv_mid, iv_bid, iv_ask, delta, gamma, theta, vega (as Nubra sends them), traded (a trade printed at ts).
Raw files stay the source of truth (lossless, resumable); rerun this after each download (it skips days already
converted unless the raw folder is newer).

For backtests:
  from nubra_to_parquet import load_day, load_grid
  df = load_day("1s", "nifty_opt", "2026-12-22")                       # long table
  g  = load_grid("1s", "2026-12-22", ["nifty_opt", "nifty_fut"], fields=("bid", "ask"))
       # wide: one row per second 09:15:00-15:29:59, columns (field, symbol), carried forward

Usage:  data/nubra/venv/bin/python research/scripts/nubra_to_parquet.py [--interval 1s|1m|all]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nubra_common as nc  # noqa: E402

RAW = {"1s": nc.NUBRA_DIR / "history", "1m": nc.NUBRA_DIR / "history_1m"}
PQ = nc.NUBRA_DIR / "parquet"
PRICE = {"close": "last", "value": "last", "l1bid": "bid", "l1ask": "ask"}
OTHER = {"cumulative_volume": "volume", "cumulative_oi": "oi", "iv_mid": "iv_mid", "iv_bid": "iv_bid",
         "iv_ask": "iv_ask", "delta": "delta", "gamma": "gamma", "theta": "theta", "vega": "vega"}
GROUP_ASSET = {"nifty": "NIFTY", "sensex": "SENSEX", "banknifty": "BANKNIFTY", "finnifty": "FINNIFTY",
               "midcpnifty": "MIDCPNIFTY", "niftynxt50": "NIFTYNXT50", "bankex": "BANKEX", "sensex50": "SENSEX50"}
EXCH = {"sensex": "BSE", "bankex": "BSE", "sensex50": "BSE"}
MONTHS = {m: i + 1 for i, m in enumerate(nc.MONTHS)}


def parse_symbol(sym: str, asset: str, plan_expiry: str | None):
    """-> (kind, expiry, strike) from exchange-style names; expiry of month-end names comes from plan.json."""
    if sym.endswith("FUT"):
        return "FUT", None, np.nan
    if not sym.startswith(asset) or sym[-2:] not in ("CE", "PE"):
        return "IDX" if sym == asset else "EQ", None, np.nan
    rest = sym[len(asset):-2]
    yy = 2000 + int(rest[:2])
    if rest[2:5].isalpha():  # month-end: YY MON strike
        exp = date.fromisoformat(plan_expiry) if plan_expiry else None
        strike = float(rest[5:])
    else:  # weekly: YY M DD strike
        m = nc.WEEKLY_MONTH.index(rest[2]) + 1
        exp = date(yy, m, int(rest[3:5]))
        strike = float(rest[5:])
    return sym[-2:], exp, strike


def convert_day(interval: str, group: str, ddir: Path) -> pd.DataFrame | None:
    files = sorted(ddir.glob("*.npz"))
    if not files:
        return None
    key = group.split("_")[0]
    asset = GROUP_ASSET.get(key, "")
    plan = json.loads((ddir / "plan.json").read_text()) if (ddir / "plan.json").exists() else {}
    frames = []
    for f in files:
        z = np.load(f)
        series: dict[str, dict[str, tuple]] = {}
        for k in z.files:
            sym, field, part = k.split("|")
            series.setdefault(sym, {}).setdefault(field, {})[part] = z[k]
        exch = f.name.split("_")[0] if group == "stocks" else EXCH.get(key, "NSE")
        for sym, fields in series.items():
            cols = {}
            for field, d in fields.items():
                if "ts" not in d or "v" not in d or not len(d["ts"]):
                    continue
                name = PRICE.get(field) or OTHER.get(field)
                if not name:
                    continue
                s = pd.Series(d["v"], index=pd.to_datetime(d["ts"], unit="ns", utc=True))
                s = s[~s.index.duplicated(keep="last")]
                if field in PRICE:
                    s = s / 100.0
                if name in cols:  # 'close' and 'value' both map to last (index): keep the first present
                    continue
                cols[name] = s
            if not cols:
                continue
            df = pd.DataFrame(cols).sort_index()
            df["traded"] = df.index.isin(cols["last"].index) if "last" in cols else False
            ff = [c for c in ("last", "bid", "ask", "volume", "oi") if c in df]
            df[ff] = df[ff].ffill()
            kind, exp, strike = parse_symbol(sym, asset, plan.get("expiry")) if group != "stocks" else ("EQ", None, np.nan)
            if group.endswith("_idx"):
                kind = "IDX"
            # stocks: the same name trades on both exchanges, so the symbol carries the exchange
            df["symbol"] = f"{exch}:{sym}" if group == "stocks" else sym
            df["exchange"], df["kind"] = exch, kind
            df["underlying"] = asset or sym
            df["expiry"] = pd.Timestamp(exp) if exp else pd.NaT
            df["strike"] = strike
            frames.append(df)
    if not frames:
        return None
    out = pd.concat(frames)
    out.index.name = "ts"
    out = out.reset_index()
    out["ts"] = out["ts"].dt.tz_convert("Asia/Kolkata")
    for c in ("last", "bid", "ask", "strike"):  # rupees with paise: float64 keeps them exact to print
        if c in out:
            out[c] = out[c].astype("float64").round(2)
    for c in ("iv_mid", "iv_bid", "iv_ask", "delta", "gamma", "theta", "vega"):
        if c in out:
            out[c] = out[c].astype("float32")
    for c in ("symbol", "exchange", "kind", "underlying"):
        out[c] = out[c].astype("category")
    order = ["ts", "symbol", "exchange", "kind", "underlying", "expiry", "strike", "last", "bid", "ask", "volume", "oi",
             "iv_mid", "iv_bid", "iv_ask", "delta", "gamma", "theta", "vega", "traded"]
    return out[[c for c in order if c in out]].sort_values(["symbol", "ts"], kind="stable")


def run(intervals):
    n = 0
    for iv in intervals:
        if not RAW[iv].exists():
            continue
        for gdir in sorted(p for p in RAW[iv].iterdir() if p.is_dir()):
            for ddir in sorted(p for p in gdir.iterdir() if p.is_dir()):
                if gdir.name.endswith(("_opt", "_opt2", "_mon")) and not (ddir / "done").exists():
                    continue  # options day still downloading
                dst = PQ / iv / gdir.name / f"{ddir.name}.parquet"
                newest = max((f.stat().st_mtime for f in ddir.iterdir()), default=0)
                if dst.exists() and dst.stat().st_mtime >= newest:
                    continue
                df = convert_day(iv, gdir.name, ddir)
                if df is None:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(dst, compression="zstd", index=False)
                n += 1
                print(f"{iv} {gdir.name} {ddir.name}: {len(df):,} rows, {df['symbol'].nunique()} symbols", flush=True)
    print(f"converted {n} day files")


def load_day(interval: str, group: str, day: str) -> pd.DataFrame:
    return pd.read_parquet(PQ / interval / group / f"{day}.parquet")


def load_grid(interval: str, day: str, groups, fields=("bid", "ask", "last"), symbols=None) -> pd.DataFrame:
    """Wide table on a full grid (every second or minute 09:15-15:29), columns (field, symbol), carried forward."""
    parts = []
    for g in groups:
        p = PQ / interval / g / f"{day}.parquet"
        if p.exists():
            t = pd.read_parquet(p)
            parts.append(t[["ts", "symbol", *[f for f in fields if f in t.columns]]])
    df = pd.concat(parts)
    if symbols is not None:
        df = df[df["symbol"].isin(symbols)]
    df["symbol"] = df["symbol"].astype(str)
    df = df.drop_duplicates(["ts", "symbol"], keep="last")
    wide = df.pivot(index="ts", columns="symbol", values=[f for f in fields if f in df.columns])
    start = pd.Timestamp(f"{day} 09:15:00", tz="Asia/Kolkata")
    grid = pd.date_range(start, pd.Timestamp(f"{day} 15:29:59", tz="Asia/Kolkata"), freq="1s" if interval == "1s" else "1min")
    return wide.reindex(wide.index.union(grid)).ffill().reindex(grid)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", default="all", choices=["1s", "1m", "all"])
    a = ap.parse_args()
    run(["1s", "1m"] if a.interval == "all" else [a.interval])
