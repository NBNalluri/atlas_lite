#!/usr/bin/env python3
"""Re-run the scalper tests with the SECOND broker's option brokerage (operator 2 Jan 2027: "rerun the scalper tests
with nubra brokerage").

Brokerage per executed options order = the lower of Rs 5 a lot or Rs 20 (the broker's published API pricing page,
read 2 Jan 2027). Statutory charges unchanged (STT 0.15% on the sell, NSE 0.03553%, SEBI, stamp, 18% GST on brokerage
+ fees). At 1 lot a round trip falls from ~Rs 70 to ~Rs 40 (1.08 -> ~0.62 pts a unit).
Nothing else changes: the same scripts, data, signals and pass bars, with the charge function swapped.
Usage: data/nubra/venv/bin/python research/scripts/scalp_second_broker_costs.py {ticks|grid|minute|indicator}
"""
from __future__ import annotations

import multiprocessing as mp
import sys

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from atlas_lite.kite_charges import (KITE_NSE_TXN, KITE_STAMP_BUY, KITE_STT_SELL, _CHARGE_KEYS,  # noqa: E402
                                     order_charges)

LOT_SIZE = 65


def second_broker_nfo_charges(legs):
    totals = {k: 0.0 for k in _CHARGE_KEYS}
    turnover = 0.0
    for pts, qty, side in legs:
        lots = max(1, round(int(qty) / LOT_SIZE))
        one = order_charges(float(pts) * int(qty), side=side, brokerage=min(5.0 * lots, 20.0),
                            txn_rate=KITE_NSE_TXN, stt_sell_rate=KITE_STT_SELL, stamp_buy_rate=KITE_STAMP_BUY)
        for k in _CHARGE_KEYS:
            totals[k] += one[k]
        turnover += one["turnover"]
    body = {k: round(v, 2) for k, v in totals.items()}
    body["turnover"] = round(turnover, 2)
    body["orders"] = len(legs)
    return body


def main():
    mp.set_start_method("fork", force=True)  # worker processes inherit the swapped charge function
    which = sys.argv[1] if len(sys.argv) > 1 else "ticks"
    import buy_research_kit
    buy_research_kit.kite_nfo_charges = second_broker_nfo_charges
    print(f"[second-broker brokerage] 1-lot round trip at 150: Rs "
          f"{second_broker_nfo_charges([(150, 65, 'buy'), (150, 65, 'sell')])['total']:.1f}\n", flush=True)
    if which == "ticks":
        import momentum_scalp_ticks as m
    elif which == "grid":
        import momentum_scalp_ticks as t
        t.kite_nfo_charges = second_broker_nfo_charges
        import momentum_scalp_grid as m
    elif which == "minute":
        import momentum_scalp_10_5 as m
    else:
        import indicator_trail_buy as m
    m.kite_nfo_charges = second_broker_nfo_charges
    m.main()


if __name__ == "__main__":
    main()
