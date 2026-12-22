"""Engine for the outside option-BUYING strategy sweep (mind map study 28, 22 Dec 2026).

Real 1-min NIFTY option minutes (HF data, Jul 2023 - Jul 2026, nearest weekly expiry, 712 days) + NIFTY index minutes.
Earlier scans computed signals on the INDEX chart; many outside strategies compute them on the OPTION PREMIUM chart, so
this kit builds forward-filled 1-min bars for any (strike, side) and N-min resamples with VWAP / EMA / RSI.

Fills (same as buy_research_kit): market entries at the entry minute's OPEN + 0.5; stop-order entries at
max(level, that minute's open) + 0.5 in the minute the level trades; exits checked from the next minute on 1-min
highs / lows (stops first), stop fills at min(level, open) - 0.5 - 5% of the loss; chart / time exits at the close - 0.5;
square-off 15:14 (close - 0.5). Kite charges, 1 lot (65). Lot scaling, multi-lot partial bookings are modelled as
weighted parts of 1 lot (charges per part scaled).
Index VWAP = time-weighted typical price (the index has no volume; same proxy as earlier studies).
Periods: 2023-24 (search) / 2025-26 (test, already used ~45 times -> a FAIL stands, a PASS is only a candidate).
"""
from __future__ import annotations

import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist, mean, median, pstdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
from buy_research_kit import HALF, HM, LOT, kite_nfo_charges, load, mins  # noqa: E402,F401

OPEN, SQ, LAST = mins("09:15"), mins("15:14"), mins("15:29")
NM = LAST - OPEN + 1


# ---------------------------------------------------------------- indicators
def ema(xs, n):
    k, out, e = 2 / (n + 1), [], None
    for x in xs:
        e = x if e is None else e + k * (x - e)
        out.append(e)
    return out


def rsi(xs, n=14):
    out, ag, al = [None] * len(xs), 0.0, 0.0
    for i in range(1, len(xs)):
        d = xs[i] - xs[i - 1]
        g, l_ = max(d, 0.0), max(-d, 0.0)
        if i <= n:
            ag += g / n
            al += l_ / n
        else:
            ag = (ag * (n - 1) + g) / n
            al = (al * (n - 1) + l_) / n
        if i >= n:
            out[i] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    return out


def vwap(bars, weighted=True):
    pv = vv = 0.0
    out = []
    for b in bars:
        tp = (b[2] + b[3] + b[4]) / 3
        w = b[5] if weighted else 1.0
        pv += tp * w
        vv += w
        out.append(pv / vv if vv else tp)
    return out


def resample(b1, n):
    """b1: list over minutes 09:15.. of (m,o,h,l,c,v) or None. N-min bars aligned to 09:15, m = the bar's LAST minute
    (known at the end of that minute). Partial last bar dropped."""
    out = []
    for s in range(0, len(b1) - n + 1, n):
        ch = [x for x in b1[s:s + n] if x]
        if not ch:
            continue
        out.append((ch[-1][0] if b1[s + n - 1] is None else b1[s + n - 1][0], ch[0][1], max(x[2] for x in ch),
                    min(x[3] for x in ch), ch[-1][4], sum(x[5] for x in ch)))
    return out


def ffill(get, mlist=None):
    out, prev = [], None
    for m in range(OPEN, LAST + 1):
        x = get(HM[m])
        if x:
            prev = (m, float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]) if len(x) > 4 else 0.0)
            out.append(prev)
        elif prev:
            c = prev[4]
            out.append((m, c, c, c, c, 0.0))
        else:
            out.append(None)
    return out


# ---------------------------------------------------------------- day context
class Day:
    def __init__(self, d, raw, prev_raw):
        self.d, self.raw = d, raw
        self.expiry = raw["expiry_day"]
        self.prev = prev_raw if (prev_raw is not None and not prev_raw["expiry_day"]) else None  # same contract?
        self.idx = ffill(lambda hm: raw["idx"].get(hm))
        self._legs = {}
        self.cache = {}

    def bars(self, K, side):
        key = (K, side)
        if key not in self._legs:
            leg = self.raw["opt"].get(key)
            self._legs[key] = ffill(leg.get) if leg else None
        return self._legs[key]

    def ib(self, m):
        return self.idx[m - OPEN]

    def spot(self, m):
        x = self.idx[m - OPEN]
        return x[4] if x else None

    def atm(self, m, fld=4):
        x = self.idx[m - OPEN]
        return round(x[fld] / 50) * 50 if x else None

    def strikes(self, side):
        return sorted(k for k, s in self.raw["opt"] if s == side)

    def px(self, K, side, m, fld=4):
        b = self.bars(K, side)
        x = b[m - OPEN] if b else None
        return x[fld] if x else None

    def pick(self, side, m, test, prefer):
        """Strike whose price at minute m's close passes test(px); prefer = 'low' (cheapest) / 'high' / 'near:<v>'."""
        c = []
        for K in self.strikes(side):
            p = self.px(K, side, m)
            if p is not None and test(p):
                c.append((p, K))
        if not c:
            return None
        if prefer == "low":
            return min(c)[1]
        if prefer == "high":
            return max(c)[1]
        v = float(prefer.split(":")[1])
        return min(c, key=lambda t: abs(t[0] - v))[1]


# ---------------------------------------------------------------- exits (check(st, m, ob, ib) -> fill or None)
def stop_fill(st, ob, lvl):
    f = min(ob[1], lvl)
    return f - 0.05 * max(0.0, st["buy"] - f)


def x_pct(sl=None, tgt=None, trail=None, step=None, be_at=None):
    """Option-% exits. trail=(arm, lock_frac_of_peak_gain); step=(pts_per_step) stop moves up step pts per step pts;
    be_at=(arm_frac, trail_frac_of_buy): at +arm move stop to cost, then trail peak - trail_frac*buy."""
    def f(st, m, ob, ib):
        buy, pk = st["buy"], st["peak"]
        lvl = buy * (1 - sl) if sl is not None else -1e9
        if trail and pk >= buy * (1 + trail[0]):
            lvl = max(lvl, buy + (pk - buy) * trail[1])
        if step:
            lvl = max(lvl, buy * (1 - sl) + math.floor((pk - buy) / step) * step)
        if be_at and pk >= buy * (1 + be_at[0]):
            lvl = max(lvl, buy, pk - be_at[1] * buy)
        if ob[3] <= lvl:
            return stop_fill(st, ob, lvl)
        if tgt is not None and ob[2] >= buy * (1 + tgt):
            return max(ob[1], buy * (1 + tgt))
        return None
    return f


def x_pts(sl=None, tgt=None):
    def f(st, m, ob, ib):
        buy = st["buy"]
        if sl is not None and ob[3] <= buy - sl:
            return stop_fill(st, ob, buy - sl)
        if tgt is not None and ob[2] >= buy + tgt:
            return max(ob[1], buy + tgt)
        return None
    return f


def x_levels():
    """Absolute option-price stop / target carried in st['sl_px'] / st['tgt_px'] (if present)."""
    def f(st, m, ob, ib):
        if st.get("sl_px") is not None and ob[3] <= st["sl_px"]:
            return stop_fill(st, ob, st["sl_px"])
        if st.get("tgt_px") is not None and ob[2] >= st["tgt_px"]:
            return max(ob[1], st["tgt_px"])
        return None
    return f


def x_index_levels():
    """Index stop / target levels in st['isl'] / st['itgt'] (CE: stop below, PE: stop above); exit at option close."""
    def f(st, m, ob, ib):
        if ib is None:
            return None
        up = st["side"] == "CE"
        isl, itgt = st.get("isl"), st.get("itgt")
        if isl is not None and ((up and ib[3] <= isl) or (not up and ib[2] >= isl)):
            return ob[4]
        if itgt is not None and ((up and ib[2] >= itgt) or (not up and ib[3] <= itgt)):
            return ob[4]
        return None
    return f


def x_hold(n):
    def f(st, m, ob, ib):
        return ob[4] if m >= st["em"] + n else None
    return f


def x_any(*fs):
    def f(st, m, ob, ib):
        for g in fs:
            r = g(st, m, ob, ib)
            if r is not None:
                return r
        return None
    return f


# ---------------------------------------------------------------- executor
def execute(day: Day, t: dict, check, sq=SQ):
    """t: side, K, em (entry minute), optional px (stop-order fill level in minute em), levels. -> (net, exit m)."""
    b = day.bars(t["K"], t["side"])
    if not b or t["em"] > sq:
        return None
    x = b[t["em"] - OPEN]
    if not x:
        return None
    if t.get("px") is None:
        fill = x[1]
    elif t.get("limit"):
        fill = min(t["px"], x[1])
    else:
        fill = max(t["px"], x[1])
    if fill < t.get("min_px", 5.0):
        return None
    st = dict(t)
    st.update(buy=fill + HALF, peak=fill + HALF)
    out, xm = None, sq
    for m in range(t["em"] + 1, sq + 1):
        ob = b[m - OPEN]
        if not ob:
            continue
        r = check(st, m, ob, day.ib(m))
        if r is not None:
            out, xm = r - HALF, m
            break
        st["peak"] = max(st["peak"], ob[2])
    if out is None:
        ob = b[sq - OPEN]
        if not ob:
            return None
        out = ob[4] - HALF
    out = max(0.05, out)
    w = t.get("w", 1.0)
    q = LOT * w
    net = (out - st["buy"]) * q - kite_nfo_charges([(st["buy"], LOT, "buy"), (out, LOT, "sell")])["total"] * w
    return net, xm


class Spec:
    """A strategy: signals(day) -> list of candidate trades (dict with m = minute the signal is known, side, K,
    optional px (stop entry in minute m itself) / levels); check builder; scheduling limits."""
    def __init__(self, name, signals, check, win=("09:20", "14:30"), maxn=3, wait=0, day_cap=None, sq=SQ,
                 parts=None, indep_sides=False, expiry_only=False, src="", rnd_check=None, straddle=False):
        self.name, self.signals, self.check = name, signals, check
        self.win, self.maxn, self.wait, self.day_cap, self.sq = win, maxn, wait, day_cap, sq
        self.parts = parts            # list of (weight, check) -> one trade split into weighted parts
        self.indep_sides = indep_sides
        self.expiry_only = expiry_only
        self.src = src
        self.rnd_check = rnd_check or check
        self.straddle = straddle


def run_trade(day, t, spec, check=None, parts=None):
    parts = parts or ([(1.0, check)] if check else spec.parts or [(1.0, spec.check)])
    legs = [(t["side"], t["K"])] if not spec.straddle else [("CE", t["K"]), ("PE", t["K"])]
    tot, xm = 0.0, 0
    for side, K in legs:
        for w, ch in parts:
            r = execute(day, {**t, "side": side, "K": K, "w": w}, ch, spec.sq)
            if r is None:
                return None
            tot += r[0]
            xm = max(xm, r[1])
    return tot, xm


def schedule(day, cands, spec, check=None, parts=None):
    res = []
    groups = [[c for c in cands if c["side"] == s] for s in ("CE", "PE")] if spec.indep_sides else [cands]
    w0, w1 = mins(spec.win[0]), mins(spec.win[1])
    for g in groups:
        free, pnl, n = 0, 0.0, 0
        for c in sorted(g, key=lambda c: c["m"]):
            em = c["m"] if c.get("px") is not None else c["m"] + 1
            if n >= spec.maxn or em < free or not (w0 <= em <= w1):
                continue
            if spec.day_cap and (pnl >= spec.day_cap[0] or pnl <= -spec.day_cap[1]):
                break
            r = run_trade(day, {**c, "em": em}, spec, check, parts)
            if r:
                res.append((c["side"], r[0], em))
                pnl += r[0]
                n += 1
                free = r[1] + spec.wait + 1
    return res


def period(d):
    return "2023-24" if d < "2025-01-01" else "2025-26"


def run(spec, days, seed=7):
    rng = random.Random(seed)
    tr, perday, rnd, by_side, daily = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), []
    for day in days:
        if spec.expiry_only and not day.expiry:
            continue
        try:
            cands = spec.signals(day)
        except Exception as e:  # pragma: no cover
            raise RuntimeError(f"{spec.name} {day.d}: {e}") from e
        res = schedule(day, cands, spec) if cands else []
        p = period(day.d)
        if not res:
            continue
        tr[p] += [x[1] for x in res]
        perday[p].append(sum(x[1] for x in res))
        daily.append((day.d, sum(x[1] for x in res)))
        for s, v, _ in res:
            by_side[(p, s)].append(v)
        # random baseline: same number of trades, random minute in window, random side, ATM, same exits
        w0, w1 = mins(spec.win[0]), mins(spec.win[1])
        rc = []
        for m in sorted(rng.sample(range(w0 - 1, w1), min(w1 - w0, 4 * len(res)))):
            K = day.atm(m)
            side = rng.choice(("CE", "PE"))
            if K and day.bars(K, side):
                rc.append({"m": m, "side": side, "K": K})
        rspec = Spec(spec.name, None, spec.rnd_check, spec.win, len(res), spec.wait, None, spec.sq,
                     None if spec.rnd_check is not spec.check else spec.parts, False, False, straddle=spec.straddle)
        rnd[p] += [x[1] for x in schedule(day, rc, rspec)]
    return dict(tr=tr, perday=perday, rnd=rnd, side=by_side, daily=daily)


def tstat(xs):
    if len(xs) < 2:
        return 0.0
    sd = pstdev(xs)
    return mean(xs) / (sd / math.sqrt(len(xs))) if sd else 0.0


# Deflated Sharpe (Bailey & Lopez de Prado 2014), as in vol_buy_dsr.py
N01, GAMMA = NormalDist(), 0.5772156649


def dsr(x, n_trials, var_sr):
    m, s = mean(x), pstdev(x)
    if not s or len(x) < 3:
        return float("nan")
    sr = m / s
    sk = mean(((v - m) / s) ** 3 for v in x)
    ku = mean(((v - m) / s) ** 4 for v in x)
    sr0 = math.sqrt(var_sr) * ((1 - GAMMA) * N01.inv_cdf(1 - 1 / n_trials) +
                               GAMMA * N01.inv_cdf(1 - 1 / (n_trials * math.e)))
    return N01.cdf((sr - sr0) * math.sqrt(len(x) - 1) / math.sqrt(max(1e-9, 1 - sk * sr + (ku - 1) / 4 * sr ** 2)))


def line(name, o):
    out = [f"== {name}"]
    for p in ("2023-24", "2025-26"):
        xs, ds, rs = o["tr"][p], o["perday"][p], o["rnd"][p]
        if not xs:
            out.append(f"  {p}: no trades")
            continue
        won = sum(1 for x in xs if x > 0) / len(xs)
        ce, pe = o["side"][(p, "CE")], o["side"][(p, "PE")]
        out.append(f"  {p}: n {len(xs):4d} ({len(ds)} days) avg ₹{mean(xs):+6,.0f} t {tstat(xs):+4.1f} day-t "
                   f"{tstat(ds):+4.1f} won {won:3.0%} med ₹{median(xs):+5,.0f} total ₹{sum(xs):+9,.0f} | random "
                   f"₹{(mean(rs) if rs else 0):+5,.0f} (n {len(rs)}) | CE ₹{(mean(ce) if ce else 0):+5,.0f} n{len(ce)}"
                   f" PE ₹{(mean(pe) if pe else 0):+5,.0f} n{len(pe)}")
    return "\n".join(out)


def build_days():
    D = load()
    ks = sorted(D)
    return [Day(d, D[d], D[ks[i - 1]] if i else None) for i, d in enumerate(ks)]
