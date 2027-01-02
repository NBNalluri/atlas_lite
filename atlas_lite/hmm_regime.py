"""HMM calm / normal / wild regime of NIFTY, known BEFORE a day (shadow only: recorded, never acts).

Operator's call, 2 Jan 2027 ("yes add it"): the eve-close strangle books record this on every trade so the research
lead (research/scripts/hmm_sell_filter.py: gaps > 1% after a 'calm' eve 1-3% vs 16-17% after a 'normal' one; worst
weeks on 'normal' eves; failed as a profit filter) can be checked out of sample.

Model: 3-state Gaussian HMM (diagonal) on daily [log return %, log day range %, VIX close change], fitted on
20 May 2019 - 31 Jul 2023 and frozen in hmm_regime.json. The state for day D: the forward filter over the daily rows
before D (vol_buy_daily.json: o / h / l / c / vix_close, the last 30 sessions), moved one step by the transition
matrix. Pure Python.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

PARAMS_FILE = Path(__file__).with_name("hmm_regime.json")
_PARAMS: dict[str, Any] | None = None


def params() -> dict[str, Any]:
    global _PARAMS
    if _PARAMS is None:
        _PARAMS = json.loads(PARAMS_FILE.read_text(encoding="utf-8"))
    return _PARAMS


def _features(daily: dict[str, dict[str, Any]], before: str) -> list[list[float]]:
    days = sorted(d for d in daily if d < before)
    out = []
    for a, b in zip(days, days[1:]):
        x, y = daily[a], daily[b]
        try:
            rng = (float(y["h"]) - float(y["l"])) / float(y["o"]) * 100
            out.append([math.log(float(y["c"]) / float(x["c"])) * 100, math.log(max(rng, 1e-3)),
                        float(y["vix_close"]) - float(x["vix_close"])])
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
    return out


def state_before(day: str, daily: dict[str, dict[str, Any]], min_rows: int = 10) -> dict[str, Any] | None:
    """{'state': 'calm' | 'normal' | 'wild', 'p': {calm, normal, wild}, 'rows': n} for `day`, from rows before it."""
    p = params()
    rows = _features(daily, day)
    if len(rows) < min_rows:
        return None
    mu, var, A, pi = p["mu"], p["var"], p["A"], p["pi"]
    mean, std = p["mean"], p["std"]
    n = len(pi)
    f: list[float] | None = None
    for r in rows:
        z = [(r[i] - mean[i]) / std[i] for i in range(3)]
        prior = pi if f is None else [sum(f[i] * A[i][j] for i in range(n)) for j in range(n)]
        em = []
        for k in range(n):
            s = sum((z[i] - mu[k][i]) ** 2 / var[k][i] for i in range(3))
            em.append(math.exp(-0.5 * s) / math.sqrt((2 * math.pi) ** 3 * var[k][0] * var[k][1] * var[k][2]) + 1e-300)
        f = [prior[k] * em[k] for k in range(n)]
        tot = sum(f)
        f = [x / tot for x in f]
    assert f is not None
    nxt = [sum(f[i] * A[i][j] for i in range(n)) for j in range(n)]
    names = p["states"]
    best = max(range(n), key=lambda k: nxt[k])
    return {"state": names[best], "p": {names[k]: round(nxt[k], 3) for k in range(n)}, "rows": len(rows)}


def state_from_file(day: str, path: Path) -> dict[str, Any] | None:
    try:
        daily = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return state_before(day, daily) if isinstance(daily, dict) else None
