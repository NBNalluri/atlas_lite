"""Shared Nubra helpers for the research scripts (latency probe, history downloader).

Written against nubra-sdk 0.5.7 (read from its source). Install it in its own venv so the app's
.venv is untouched:

    /Users/babunalluri/MyWork/atlas_lite/.venv/bin/python -m venv data/nubra/venv
    data/nubra/venv/bin/pip install nubra-sdk==0.5.7 numpy

Credentials: a file `nubra_credentials` in the repo root (gitignored), KEY=VALUE lines, never printed:
    NUBRA_API_KEY=...          # preferred: unattended login (POST /api-keys/login), no OTP
  or
    PHONE_NO=...               # phone + OTP (typed at the prompt) + MPIN
    MPIN=...
Without either, the SDK prompts for everything on the terminal.

The SDK reads `.env` from, and writes its token store `auth_data.db*` to, the current directory, so
login() moves into data/nubra/ (gitignored) first.

Units (SDK docs): prices are integer paise (divide by 100); websocket orderbook timestamps are epoch
nanoseconds; other timestamps "as sent", so to_ns() infers the unit from the magnitude.
"""
from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root (laptop or server)
NUBRA_DIR = ROOT / "data" / "nubra"
CRED_FILE = ROOT / "nubra_credentials"

MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
WEEKLY_MONTH = "123456789OND"  # NSE / BSE weekly symbol month code


def _load_credentials() -> None:
    if not CRED_FILE.exists():
        return
    for line in CRED_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def login(env: str = "PROD"):
    """Log in and load refdata. Returns the InitNubraSdk client (refdata in InitNubraSdk.DF_REF_DATA)."""
    NUBRA_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(NUBRA_DIR)
    _load_credentials()
    from nubra_python_sdk.start_sdk import InitNubraSdk, NubraEnv

    use_key = bool(os.environ.get("NUBRA_API_KEY"))
    return InitNubraSdk(NubraEnv[env], api_key_login=use_key, env_creds=not use_key)


def refdata():
    from nubra_python_sdk.start_sdk import InitNubraSdk

    return InitNubraSdk.DF_REF_DATA


def to_ns(ts: int | None) -> int | None:
    """Epoch timestamp of unknown unit -> nanoseconds (by magnitude)."""
    if ts is None or ts <= 0:
        return None
    if ts > 10**17:
        return int(ts)
    if ts > 10**14:
        return int(ts) * 1_000
    if ts > 10**11:
        return int(ts) * 1_000_000
    return int(ts) * 1_000_000_000


def strike_rupees(df_opts) -> float:
    """Divisor for refdata strike_price: 100 if strikes are in paise (compared with the underlying)."""
    upc = df_opts["underlying_prev_close"].dropna()
    k = df_opts["strike_price"].dropna()
    if upc.empty or k.empty:
        return 1.0
    return 100.0 if float(k.median()) / (float(upc.median()) / 100.0) > 20 else 1.0


def live_options(asset: str, exchange: str, n_strikes: int, step: int, expiry: int | None = None):
    """Refdata rows of the nearest live expiry (or `expiry`), ATM +- n_strikes, both CE and PE.
    ATM comes from the underlying's previous close. Returns (rows DataFrame, atm, expiry)."""
    df = refdata()
    d = df[(df["asset"] == asset) & (df["exchange"] == exchange) & (df["derivative_type"] == "OPT")].copy()
    if d.empty:
        raise SystemExit(f"no {exchange} {asset} options in refdata; run with --inspect to see the names")
    div = strike_rupees(d)
    d["K"] = d["strike_price"].astype(float) / div
    if expiry is None:
        expiry = int(d["expiry"].dropna().min())
    d = d[d["expiry"] == expiry]
    spot = float(d["underlying_prev_close"].dropna().median()) / 100.0
    atm = round(spot / step) * step
    lo, hi = atm - n_strikes * step, atm + n_strikes * step
    d = d[(d["K"] >= lo) & (d["K"] <= hi) & (d["K"] % step == 0)]
    return d.sort_values(["K", "option_type"]), atm, expiry


def front_future(asset: str, exchange: str):
    df = refdata()
    d = df[(df["asset"] == asset) & (df["exchange"] == exchange) & (df["derivative_type"] == "FUT")]
    if d.empty:
        return None
    return d.sort_values("expiry").iloc[0]


def nse_bse_pairs(symbols: list[str]):
    """NSE stock symbol -> (NSE row, BSE row), matched on ISIN in refdata."""
    df = refdata()
    eq = df[df["derivative_type"] == "STOCK"]
    nse = eq[eq["exchange"] == "NSE"]
    bse = eq[eq["exchange"] == "BSE"]
    bse_by_isin = {r["isin"]: r for _, r in bse.iterrows() if r.get("isin")}
    out = {}
    for s in symbols:
        rows = nse[nse["stock_name"] == s]
        if rows.empty:
            continue
        r = rows.iloc[0]
        b = bse_by_isin.get(r.get("isin"))
        if b is not None:
            out[s] = (r, b)
    return out


# ---- contract names (learned from live refdata, then used for expired contracts) ----

def weekly_name(asset: str, exp: date, strike: int, opt: str) -> str:
    return f"{asset}{exp:%y}{WEEKLY_MONTH[exp.month - 1]}{exp:%d}{strike}{opt}"


def monthly_name(asset: str, exp: date, strike: int, opt: str) -> str:
    return f"{asset}{exp:%y}{MONTHS[exp.month - 1]}{strike}{opt}"


def future_name(asset: str, exp: date) -> str:
    return f"{asset}{exp:%y}{MONTHS[exp.month - 1]}FUT"


def check_name_formats(asset: str, exchange: str) -> dict:
    """Compare live refdata stock_names with our formatters. Returns counts so the caller can stop
    (and show examples) when Nubra's names differ from the exchange style we assume."""
    df = refdata()
    d = df[(df["asset"] == asset) & (df["exchange"] == exchange) & (df["derivative_type"] == "OPT")]
    div = strike_rupees(d) if not d.empty else 1.0
    res = {"weekly": 0, "monthly": 0, "neither": 0, "examples": []}
    for _, r in d.head(400).iterrows():
        e = str(int(r["expiry"]))
        exp = date(int(e[:4]), int(e[4:6]), int(e[6:]))
        k = int(round(float(r["strike_price"]) / div))
        for kind, fn in (("weekly", weekly_name), ("monthly", monthly_name)):
            if r["stock_name"] == fn(asset, exp, k, r["option_type"]):
                res[kind] += 1
                break
        else:
            res["neither"] += 1
            if len(res["examples"]) < 5:
                res["examples"].append((r["stock_name"], e, k, r["option_type"]))
    f = df[(df["asset"] == asset) & (df["exchange"] == exchange) & (df["derivative_type"] == "FUT")]
    res["fut_examples"] = list(f["stock_name"].head(3))
    return res


def last_weekday_of_month(y: int, m: int, weekday: int) -> date:
    d = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    while d.weekday() != weekday:
        d -= timedelta(days=1)
    return d


def inspect() -> None:
    """Print what the refdata looks like for the instruments we use (run this first)."""
    df = refdata()
    print(f"refdata rows: {len(df)}; by exchange / type:")
    print(df.groupby(["exchange", "derivative_type"]).size().to_string())
    cols = ["ref_id", "stock_name", "nubra_name", "asset", "exchange", "derivative_type", "expiry",
            "strike_price", "option_type", "lot_size", "underlying_prev_close", "isin"]
    for asset, ex in (("NIFTY", "NSE"), ("SENSEX", "BSE")):
        for t in ("OPT", "FUT"):
            d = df[(df["asset"] == asset) & (df["exchange"] == ex) & (df["derivative_type"] == t)]
            print(f"\n{ex} {asset} {t}: {len(d)} rows")
            print(d.sort_values("expiry")[[c for c in cols if c in d.columns]].head(4).to_string())
        print(f"name check {asset}: {check_name_formats(asset, ex)}")
    eq = df[(df["derivative_type"] == "STOCK") & (df["stock_name"] == "RELIANCE")]
    print("\nRELIANCE rows (NSE / BSE pairing by ISIN):")
    print(eq[[c for c in cols if c in eq.columns]].to_string())
    idx = df[df["asset_type"].astype(str).str.contains("INDEX", na=False) & (df["derivative_type"] != "OPT")
             & (df["derivative_type"] != "FUT")]
    print(f"\nindex-like rows: {len(idx)}")
    print(idx[[c for c in cols if c in idx.columns]].head(10).to_string())
