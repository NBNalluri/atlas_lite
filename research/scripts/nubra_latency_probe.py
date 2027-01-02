#!/usr/bin/env python3
"""Nubra feed latency probe: how old and how frequent are Nubra's live quotes?

Decides whether Nubra changes the arbitrage / mispricing verdicts. On the first broker option quotes
reach us ~0.8 s after their whole-second exchange stamp (true median probably ~0.3 s; quote_age_tape.py,
2 Jan 2027), and every edge died within ~1 s.

What it records (v2 livefeed socket, nubra-sdk 0.5.7):
  fast      : last traded price (instruments) and index value; push throttle 100 ms (fastest allowed)
  orderbook : bid / ask depth; push throttle 1 s (fastest the SDK allows; --try-fast-orderbook asks
              the server for 100 ms anyway and logs whether it refuses)
Each update is logged with three clocks:
  ts   exchange / feed timestamp of the update
  bts  Nubra server send time of the frame (batch_timestamp)
  recv our receive time (time.time_ns())
so  recv - ts = total age, bts - ts = Nubra-side delay, recv - bts = network.
The laptop clock must be NTP-synced (macOS: `sntp time.apple.com` shows the offset); a constant
offset shifts every age by the same amount, so also look at negative ages in the report.

Instruments (default): NIFTY nearest expiry ATM +-5 (22 options), NIFTY front future, the NIFTY index;
--sensex adds SENSEX ATM +-5 and the index; --stocks RELIANCE,SBIN adds NSE + BSE pairs (ISIN-matched).

Usage (Nubra venv, see nubra_common.py):
  data/nubra/venv/bin/python research/scripts/nubra_latency_probe.py --inspect
  data/nubra/venv/bin/python research/scripts/nubra_latency_probe.py --minutes 30 --sensex --stocks RELIANCE,SBIN,ITC
  data/nubra/venv/bin/python research/scripts/nubra_latency_probe.py --report data/nubra/probe/<file>.jsonl.gz
Output: data/nubra/probe/probe-<YYYY-MM-DD>-<HHMM>.jsonl.gz and a .report.txt next to it.
"""
from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nubra_common as nc  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
OUT_DIR = nc.NUBRA_DIR / "probe"


class Recorder:
    def __init__(self, path: Path):
        self.path = path
        self.buf: list[dict] = []
        self.lock = threading.Lock()
        self.count = defaultdict(int)
        self.errors: list[str] = []

    def add(self, row: dict) -> None:
        row["recv"] = time.time_ns()
        with self.lock:
            self.buf.append(row)
            self.count[row["ch"]] += 1

    def flush(self) -> None:
        with self.lock:
            rows, self.buf = self.buf, []
        if rows:
            with gzip.open(self.path, "at") as f:
                for r in rows:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")


def _lvl(levels):
    if not levels:
        return None, None
    lv = levels[0]
    return getattr(lv, "price", None), getattr(lv, "quantity", None)


def run_probe(args) -> Path:
    client = nc.login(args.env)
    from nubra_python_sdk.ticker.websocketdata import NubraDataSocket
    from nubra_python_sdk.validation import MarketDataVersion

    names: dict[int, str] = {}
    opts, atm, exp = nc.live_options("NIFTY", "NSE", args.strikes, 50)
    names.update({int(r["ref_id"]): r["stock_name"] for _, r in opts.iterrows()})
    fut = nc.front_future("NIFTY", "NSE")
    if fut is not None:
        names[int(fut["ref_id"])] = fut["stock_name"]
    indexes = ["NIFTY"]
    if args.sensex:
        so, satm, sexp = nc.live_options("SENSEX", "BSE", args.strikes, 100)
        names.update({int(r["ref_id"]): r["stock_name"] for _, r in so.iterrows()})
        indexes.append("SENSEX")
    if args.stocks:
        for s, (n, b) in nc.nse_bse_pairs([x.strip() for x in args.stocks.split(",") if x.strip()]).items():
            names[int(n["ref_id"])] = f"NSE:{s}"
            names[int(b["ref_id"])] = f"BSE:{s}"
    ref_ids = sorted(names)
    print(f"NIFTY ATM {atm} expiry {exp}; {len(ref_ids)} instruments + indexes {indexes}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(IST).strftime("%Y-%m-%d-%H%M")
    path = OUT_DIR / f"probe-{stamp}.jsonl.gz"
    (OUT_DIR / f"probe-{stamp}.names.json").write_text(json.dumps({str(k): v for k, v in names.items()}))
    rec = Recorder(path)

    def on_fast(m):
        rid = getattr(m, "ref_id", None)
        rec.add({"ch": "fast", "id": rid if rid is not None else getattr(m, "index_symbol", None),
                 "ts": m.timestamp, "bts": m.batch_timestamp,
                 "px": getattr(m, "last_traded_price", None) if rid is not None else getattr(m, "price", None)})

    def on_book(m):
        bid, bq = _lvl(m.bids)
        ask, aq = _lvl(m.asks)
        rec.add({"ch": "book", "id": m.ref_id, "ts": m.timestamp, "bts": m.batch_timestamp,
                 "bid": bid, "ask": ask, "bq": bq, "aq": aq})

    def on_error(msg):
        rec.errors.append(f"{datetime.now(IST):%H:%M:%S} {msg}")
        print("socket error:", msg)

    sock = NubraDataSocket(client, on_fast_data=on_fast, on_orderbook_data=on_book, on_error=on_error,
                           on_connect=lambda m: print("connected:", m))
    sock.connect(version=MarketDataVersion.V2)
    sock.change_interval("fast", "100ms")
    sock.change_interval("orderbook", "100ms" if args.try_fast_orderbook else "1s")
    sock.change_orderbook_depth(5)
    sock.subscribe("fast", ref_ids=ref_ids, indexes=indexes)
    sock.subscribe("orderbook", ref_ids=ref_ids)

    end = time.time() + args.minutes * 60
    try:
        while time.time() < end:
            time.sleep(5)
            rec.flush()
            print(f"{datetime.now(IST):%H:%M:%S} fast {rec.count['fast']}  book {rec.count['book']}", flush=True)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        rec.flush()
        try:
            sock.close()
        except Exception:
            pass
    if rec.errors:
        (OUT_DIR / f"probe-{stamp}.errors.txt").write_text("\n".join(rec.errors))
    return path


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def fmt(xs):
    if not xs:
        return "n/a"
    return (f"n {len(xs):>7}  min {min(xs):8.0f}  p10 {pct(xs, 10):8.0f}  median {statistics.median(xs):8.0f}"
            f"  p90 {pct(xs, 90):8.0f}  p99 {pct(xs, 99):8.0f}")


def report(path: Path) -> str:
    names_file = Path(str(path).replace(".jsonl.gz", ".names.json"))
    names = json.loads(names_file.read_text()) if names_file.exists() else {}
    rows = [json.loads(l) for l in gzip.open(path, "rt")]
    out = [f"Nubra latency probe: {path.name}, {len(rows)} updates"]
    by = defaultdict(list)
    for r in rows:
        by[(r["ch"], r["id"])].append(r)

    def group(key):
        ch, rid = key
        n = names.get(str(rid), str(rid))
        if ch == "fast" and isinstance(rid, str):
            return "index"
        if n.startswith(("NSE:", "BSE:")):
            return "stock " + n[:3]
        if n.startswith("SENSEX"):
            return "SENSEX opt/fut"
        return "NIFTY opt/fut"

    for ch in ("fast", "book"):
        groups = defaultdict(lambda: defaultdict(list))
        for key, rs in by.items():
            if key[0] != ch:
                continue
            g = groups[group(key)]
            prev_ts, prev_q = None, None
            for r in sorted(rs, key=lambda r: r["recv"]):
                ts, bts = nc.to_ns(r.get("ts")), nc.to_ns(r.get("bts"))
                if ts:
                    g["age_ms"].append((r["recv"] - ts) / 1e6)
                if ts and bts:
                    g["nubra_ms"].append((bts - ts) / 1e6)
                if bts:
                    g["net_ms"].append((r["recv"] - bts) / 1e6)
                if ts and prev_ts and ts > prev_ts:
                    g["gap_ms"].append((ts - prev_ts) / 1e6)
                q = (r.get("bid"), r.get("ask")) if ch == "book" else r.get("px")
                if prev_q is not None:
                    g["changed"].append(1.0 if q != prev_q else 0.0)
                prev_ts, prev_q = ts or prev_ts, q
        for gname, g in sorted(groups.items()):
            out.append(f"\n[{ch}] {gname}")
            out.append(f"  age recv - exchange ts (ms) : {fmt(g['age_ms'])}")
            out.append(f"  Nubra side bts - ts (ms)    : {fmt(g['nubra_ms'])}")
            out.append(f"  network recv - bts (ms)     : {fmt(g['net_ms'])}")
            out.append(f"  gap between updates (ms)    : {fmt(g['gap_ms'])}")
            if g["changed"]:
                out.append(f"  updates with a new {'bid/ask' if ch == 'book' else 'price'}: "
                           f"{100 * sum(g['changed']) / len(g['changed']):.0f}%")
    errs = Path(str(path).replace(".jsonl.gz", ".errors.txt"))
    if errs.exists():
        out.append("\nsocket errors:\n" + errs.read_text())
    out.append("\nFirst-broker reference (quote_age_tape.py, 23 Dec tape): raw age median ~0.8 s against a whole-second "
               "exchange stamp, true median probably ~0.3 s.")
    out.append("Negative ages mean the laptop clock is behind; check `sntp time.apple.com`.")
    text = "\n".join(out)
    Path(str(path).replace(".jsonl.gz", ".report.txt")).write_text(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="PROD", choices=["PROD", "UAT"])
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--strikes", type=int, default=5, help="ATM +- this many strikes")
    ap.add_argument("--sensex", action="store_true")
    ap.add_argument("--stocks", default="", help="comma list of NSE symbols for NSE/BSE pairs")
    ap.add_argument("--try-fast-orderbook", action="store_true", help="ask for 100 ms order book pushes")
    ap.add_argument("--inspect", action="store_true", help="log in, print refdata samples, exit")
    ap.add_argument("--report", type=Path, help="only print the report of an earlier probe file")
    a = ap.parse_args()
    if a.report:
        print(report(a.report))
        return
    if a.inspect:
        nc.login(a.env)
        nc.inspect()
        return
    print(report(run_probe(a)))


if __name__ == "__main__":
    main()
