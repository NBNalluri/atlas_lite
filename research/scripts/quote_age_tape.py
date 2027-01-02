#!/usr/bin/env python3
"""How old are the first broker's option quotes when they reach us? (2 Jan 2027, re-check of the old "~0.8 s" note.)

Reads one day of the app's depth recording (data/recordings/depth-YYYY-MM-DD.jsonl.gz; written on the OCI server,
clock NTP-synced) for NIFTY option legs with a bid, 09:17-09:47 by default. Age = our receive time (ts_ms) minus the
exchange time the quote carries (exch_ts). exch_ts is in WHOLE SECONDS, so the raw age includes up to 1 s of rounding;
if it is truncated, the true age is ~0.5 s less on average. The recorder writes about once a second, so the gap between
new quotes here shows the recorder's pace, not the feed's.

Result for 23 Dec 2026 09:17-09:47 (same window as the second broker's probe): raw age p10 334 / median 834 /
p90 1,156 / p99 2,693 ms -> true median probably ~0.3 s. Second broker's probe, same window: 39 ms (last price),
~80 ms (order book), by its own timestamp field.
Usage: data/nubra/venv/bin/python research/scripts/quote_age_tape.py 2026-12-23 [09:17:00 09:47:00]
"""
import gzip
import json
import sys

day = sys.argv[1] if len(sys.argv) > 1 else "2026-12-23"
t0, t1 = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("09:17:00", "09:47:00")
ages = []
with gzip.open(f"/Users/babunalluri/MyWork/atlas_lite/data/recordings/depth-{day}.jsonl.gz", "rt") as f:
    for line in f:
        if '"index":"nifty"' not in line:
            continue
        d = json.loads(line)
        if d["leg"] in ("fut", "held") or not d.get("exch_ts") or not d.get("bid"):
            continue
        if t0 <= d["ts"][11:19] <= t1:
            ages.append(d["ts_ms"] - d["exch_ts"] * 1000)
ages.sort()
n = len(ages)
print(f"{day} {t0}-{t1}: {n} quotes; raw age ms p10 {ages[n // 10]} median {ages[n // 2]} "
      f"p90 {ages[9 * n // 10]} p99 {ages[99 * n // 100]} (includes up to 1 s of whole-second rounding)")
