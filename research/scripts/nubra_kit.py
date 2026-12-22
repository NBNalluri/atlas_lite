"""Costs and helpers for the Nubra arbitrage / mispricing studies (data from nubra_to_parquet.py).

Charges (per executed order; statutory rates as in atlas_lite/kite_charges.py, Apr 2026):
  Nubra brokerage: Rs 5 a lot, capped at Rs 20 an order, for F&O (its published plan); equity intraday 0.03% capped
  at Rs 20 (same assumption as the Nov NSE-BSE study, so results compare).
  Options: STT 0.15% of sell premium; exchange 0.03553% (NSE) / 0.0325% (BSE, assumed); SEBI Rs 10 / crore;
  stamp 0.003% on buys; GST 18% on brokerage + exchange + SEBI.
  Options exercised in the money at expiry: STT 0.125% of the intrinsic value (held-to-expiry trades).
  Futures: STT 0.05% of sell value (assumed 2026 rate), exchange 0.00173%, stamp 0.002% on buys.
  Equity intraday: STT 0.025% on sells, exchange 0.00297% (NSE) / 0.00375% (BSE), stamp 0.003% on buys.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas_lite.kite_charges import order_charges  # noqa: E402

OPT_TXN = {"NSE": 0.0003553, "BSE": 0.000325}
EQ_TXN = {"NSE": 0.0000297, "BSE": 0.0000375}
LOT = {"NIFTY": 65, "SENSEX": 20, "BANKNIFTY": 30, "FINNIFTY": 60, "MIDCPNIFTY": 120, "NIFTYNXT50": 25,
       "BANKEX": 30, "SENSEX50": 75}


def brokerage_fo(lots: int) -> float:
    return min(5.0 * max(1, lots), 20.0)


def opt_order(pts: float, qty: int, side: str, lot: int, exch: str = "NSE") -> float:
    return order_charges(pts * qty, side=side, brokerage=brokerage_fo(qty // lot), txn_rate=OPT_TXN[exch],
                         stt_sell_rate=0.0015, stamp_buy_rate=0.00003)["total"]


def fut_order(px: float, qty: int, side: str, lot: int) -> float:
    return order_charges(px * qty, side=side, brokerage=brokerage_fo(qty // lot), txn_rate=0.0000173,
                         stt_sell_rate=0.0005, stamp_buy_rate=0.00002)["total"]


def exercise_stt(intrinsic_pts: float, qty: int) -> float:
    return 0.00125 * max(0.0, intrinsic_pts) * qty


def eq_order(px: float, qty: int, side: str, exch: str) -> float:
    v = px * qty
    return order_charges(v, side=side, brokerage=round(min(20.0, 0.0003 * v), 2), txn_rate=EQ_TXN[exch],
                         stt_sell_rate=0.00025, stamp_buy_rate=0.00003)["total"]


def days(interval: str, group: str) -> list[str]:
    root = Path(__file__).resolve().parents[2] / "data" / "nubra" / "parquet" / interval / group
    return sorted(p.stem for p in root.glob("*.parquet"))
