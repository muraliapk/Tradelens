"""
Market Lens - the state of the DAY.

Three jobs, all pure functions (no Streamlit, no network):

  session_regime : is today a zig-zag ("choppy") day? A plain trend-strength test (ADX) misses days that go up and down
                   inside a small area, so this looks at how the day has actually moved.
  vsa            : volume-spread analysis. Compares each candle's SIZE (spread) with its VOLUME and where it closed, to
                   spot a move that is not backed by real buying / selling (a "weak" rally) or hidden absorption.
  day_levels     : two strong supports and two strong resistances worked out from the day's OPEN price. They stay until
                   the market closes. If price breaks through them, a new set is drawn from the current price, the old
                   set fades, and every change is recorded. Rebuilt by replaying the day's candles, so it is the same
                   every time the page loads (nothing to save, nothing to drift).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import engine as E
import levels as LV

NAN = float("nan")
LEVELS = ("balanced", "strict", "off")
LEVEL = "balanced"        # how readily a day is called choppy: strict = 2 signs + a zig-zag window is enough, balanced = 3 signs, off = never


def set_level(level) -> None:
    global LEVEL
    LEVEL = level if level in LEVELS else "balanced"
INTRADAY = ("5m", "15m", "1h")
BAR_MIN = {"5m": 5, "15m": 15, "1h": 60}
MIN_TODAY = {"5m": 12, "15m": 4, "1h": 2}        # candles needed today before the day can be judged
WINDOW = {"5m": 24, "15m": 8, "1h": 4}           # "recent" = about 2 hours
OR_BARS = {"5m": 6, "15m": 2, "1h": 1}           # opening range = first 30 minutes (1h: first candle)
SESSION_END = (15, 30)


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return NAN
    return v if math.isfinite(v) else NAN


def _ok(x) -> bool:
    return isinstance(x, (int, float, np.floating)) and math.isfinite(float(x))


# --------------------------------------------------------------------------
# 1. is today a zig-zag day?
# --------------------------------------------------------------------------
def session_regime(df: Optional[pd.DataFrame], tf: str, now=None, daily: Optional[pd.DataFrame] = None) -> dict:
    """
    Judge TODAY's candles (completed ones only). States:
      CHOPPY    price is going up and down without getting anywhere - breakouts keep failing, stops get hit both ways
      TRENDING  price is moving in one direction with little give-back
      NORMAL    neither
      EARLY     too few candles today to say
      UNKNOWN   not enough data / not an intraday timeframe
    """
    out = {"state": "UNKNOWN", "hits": 0, "checks": [], "er": NAN, "er_day": NAN, "crosses": 0, "inside": NAN,
           "range_ratio": NAN, "direction": 0, "bars_today": 0, "note": "Only intraday candles can be judged."}
    if df is None or tf not in INTRADAY or len(df) < 30:
        return out
    day = (pd.Timestamp(now) if now is not None else df.index[-1]).normalize()
    today = df[df.index.normalize() == day]
    n = len(today)
    out["bars_today"] = n
    if n < MIN_TODAY[tf]:
        out.update(state="EARLY", note=f"Only {n} candle(s) so far today - too early to judge the day.")
        return out
    atr = _f(E.atr(df, 14).iloc[-1])
    if not (atr > 0):
        return out

    o0 = float(today["Open"].iloc[0])
    closes = today["Close"].to_numpy(dtype=float)
    path_day = float(np.abs(np.diff(np.r_[o0, closes])).sum())
    er_day = abs(closes[-1] - o0) / path_day if path_day > 0 else 0.0

    w = min(WINDOW[tf], n)
    base = closes[-w - 1] if n > w else o0
    wc = closes[-w:]
    path_w = float(np.abs(np.diff(np.r_[base, wc])).sum())
    net_w = float(wc[-1] - base)
    er_w = abs(net_w) / path_w if path_w > 0 else 0.0

    tp = (today["High"] + today["Low"] + today["Close"]) / 3.0
    vol = today["Volume"]
    if float(vol.sum()) > 0 and float((vol > 0).mean()) > 0.8:
        avg_px = (tp * vol).cumsum() / vol.cumsum()
    else:
        avg_px = tp.expanding().mean()
    diff = (today["Close"] - avg_px).to_numpy(dtype=float)
    side = np.where(diff > 0.15 * atr, 1, np.where(diff < -0.15 * atr, -1, 0))
    side = side[side != 0]
    crosses = int(np.sum(side[1:] * side[:-1] < 0)) if len(side) > 1 else 0

    k = OR_BARS[tf]
    ohi, olo = float(today["High"].iloc[:k].max()), float(today["Low"].iloc[:k].min())
    after = closes[k:]
    inside = float(np.mean((after >= olo - 0.5 * atr) & (after <= ohi + 0.5 * atr))) if len(after) >= 4 else NAN

    rng = float(today["High"].max() - today["Low"].min())
    atr_d = NAN
    if daily is not None and len(daily) > 16:
        dd = daily[daily.index.normalize() < day]
        if len(dd) > 16:
            atr_d = _f(E.atr(dd, 14).iloc[-1])
    ratio = rng / atr_d if _ok(atr_d) and atr_d > 0 else NAN
    late = today.index[-1] >= day + pd.Timedelta(hours=12)

    checks = [
        (f"Price is zig-zagging: in the last {w} candles it travelled {path_w:,.0f} points but ended only "
         f"{abs(net_w):,.0f} points from where it began", er_w < 0.30),
        (f"Price has crossed the day's average price {crosses} times", crosses >= 3),
        ("Price keeps falling back into the opening range" + (f" ({inside * 100:.0f}% of the candles since)" if _ok(inside) else ""),
         _ok(inside) and inside >= 0.65),
        (f"Today's range is only {ratio * 100:.0f}% of a normal day's" if _ok(ratio) and late else
         "Today's range compared with a normal day", bool(_ok(ratio) and late and ratio < 0.6)),
        (f"The whole day has gone nowhere: {abs(closes[-1] - o0):,.0f} points net after {path_day:,.0f} points of travel",
         bool(n >= 8 and er_day < 0.20)),
    ]
    hits = sum(1 for _, ok in checks if ok)
    direction = 1 if net_w > 0 else -1 if net_w < 0 else 0
    if LEVEL != "off" and (hits >= 3 or (LEVEL == "strict" and hits == 2 and er_w < 0.30)):
        state = "CHOPPY"
        note = (f"{hits} of 5 signs say today is a zig-zag day - price goes up and down without getting anywhere, "
                "so breakouts fail and stop-losses get hit.")
    elif er_w >= 0.55 and crosses <= 1:
        state = "TRENDING"
        note = f"Price is moving {'up' if direction > 0 else 'down'} in a fairly straight line ({er_w * 100:.0f}% of the travel was real progress)."
    else:
        state = "NORMAL"
        note = f"Not a clean trend and not a zig-zag ({hits} of 5 choppy signs)."
    out.update(state=state, hits=hits, checks=checks, er=er_w, er_day=er_day, crosses=crosses, inside=inside,
               range_ratio=ratio, direction=direction, note=note)
    return out


def day_bias(df: Optional[pd.DataFrame], tf: str, now=None, daily: Optional[pd.DataFrame] = None) -> dict:
    """
    Which way is TODAY moving? -100 (clearly falling) .. +100 (clearly rising), from today's own candles only:
    the move since the open and since yesterday's close, price against the day's average price, the last ~2 hours,
    and where price sits in today's range. The slow trend tests (EMAs over many days) lag a falling or rising day by
    hours, so a sell-side idea on a falling day used to be blocked by "the bigger trend is up". This is the check that
    lets the advisor follow the day.
    """
    out = {"available": False, "score": 0.0, "direction": 0, "label": "Unknown", "chg_pct": NAN, "chg_open_pct": NAN,
           "note": "Only intraday candles can be judged."}
    if df is None or tf not in INTRADAY or len(df) < 30:
        return out
    day = (pd.Timestamp(now) if now is not None else df.index[-1]).normalize()
    today = df[df.index.normalize() == day]
    n = len(today)
    if n < MIN_TODAY[tf]:
        out["note"] = f"Only {n} candle(s) so far today - too early to say which way the day is moving."
        return out
    atr = _f(E.atr(df, 14).iloc[-1])
    if not (atr > 0):
        return out
    atr_d = _daily_atr(daily, day, atr, tf)
    o0 = float(today["Open"].iloc[0])
    closes = today["Close"].to_numpy(dtype=float)
    px = float(closes[-1])
    prev = NAN
    if daily is not None and len(daily):
        dd = daily[daily.index.normalize() < day]
        if len(dd):
            prev = float(dd["Close"].iloc[-1])
    ref_prev = prev if _ok(prev) and prev > 0 else o0
    a_open = max(-1.0, min(1.0, (px - o0) / (0.6 * atr_d)))
    a_prev = max(-1.0, min(1.0, (px - ref_prev) / (1.0 * atr_d)))
    part_move = 45.0 * (0.6 * a_open + 0.4 * a_prev)
    tp = (today["High"] + today["Low"] + today["Close"]) / 3.0
    vol = today["Volume"]
    if float(vol.sum()) > 0 and float((vol > 0).mean()) > 0.8:
        avg_px = float(((tp * vol).cumsum() / vol.cumsum()).iloc[-1])
    else:
        avg_px = float(tp.expanding().mean().iloc[-1])
    gap = px - avg_px
    part_avg = 20.0 * (1.0 if gap > 0.1 * atr else -1.0 if gap < -0.1 * atr else 0.0)
    w = min(WINDOW[tf], n)
    base = closes[-w - 1] if n > w else o0
    part_mom = 25.0 * max(-1.0, min(1.0, (px - float(base)) / (0.5 * atr_d)))
    hi, lo = float(today["High"].max()), float(today["Low"].min())
    pos = (px - lo) / (hi - lo) if hi > lo else 0.5
    part_pos = 10.0 * (pos - 0.5) * 2.0
    score = float(max(-100.0, min(100.0, part_move + part_avg + part_mom + part_pos)))
    direction = 1 if score >= 35.0 else -1 if score <= -35.0 else 0
    label = "Rising" if direction > 0 else "Falling" if direction < 0 else "Flat / mixed"
    chg = (px / ref_prev - 1.0) * 100.0
    chg_open = (px / o0 - 1.0) * 100.0
    note = (f"{label}: {chg:+.2f}% from yesterday's close, {chg_open:+.2f}% from today's open, "
            f"price is {'above' if gap > 0 else 'below'} the day's average price.")
    out.update(available=True, score=score, direction=direction, label=label, chg_pct=float(chg),
               chg_open_pct=float(chg_open), note=note)
    return out


def market_state(reg: Optional[dict], sess: Optional[dict]) -> dict:
    """One verdict for the Nifty from the trend test (advisor.regime) and the day test (session_regime)."""
    reg = reg or {}
    sess = sess or {}
    reasons: List[str] = []
    side = reg.get("state") == "SIDEWAYS"
    chop = sess.get("state") == "CHOPPY"
    if side:
        reasons.append(reg.get("note", "The trend is weak."))
        reasons += [t for t, ok in reg.get("checks", []) if ok][:3]
    if chop:
        reasons.append(sess.get("note", ""))
        reasons += [t for t, ok in sess.get("checks", []) if ok][:3]
    if chop:
        state, label = "CHOPPY", "Choppy (zig-zag)"
    elif side:
        state, label = "SIDEWAYS", "Sideways"
    elif sess.get("state") == "TRENDING" or reg.get("state") in ("TRENDING_UP", "TRENDING_DOWN"):
        up = (sess.get("direction", 0) > 0) if sess.get("state") == "TRENDING" else reg.get("state") == "TRENDING_UP"
        state, label = ("TRENDING_UP", "Trending up") if up else ("TRENDING_DOWN", "Trending down")
    elif sess.get("state") == "EARLY":
        state, label = "EARLY", "Too early to judge"
    elif not reg and not sess:
        state, label = "UNKNOWN", "Unknown"
    else:
        state, label = "NORMAL", "Normal / mixed"
    return {"state": state, "label": label, "bad": state in ("CHOPPY", "SIDEWAYS"), "reasons": [r for r in reasons if r]}


# --------------------------------------------------------------------------
# 2. volume-spread analysis
# --------------------------------------------------------------------------
def vsa(df: Optional[pd.DataFrame], lookback: int = 20, recent: int = 3) -> dict:
    """
    Reads the last few COMPLETED candles as spread (high-low), volume and where the candle closed in its own range.
      wide spread + big volume + close near the high  -> real buying        (bullish)
      wide spread + big volume + close near the low   -> real selling       (bearish)
      big volume but a small spread                   -> effort, no result: the other side is absorbing it
      up candle on thin volume                        -> no real demand: the rise is not trusted  (bearish)
      down candle on thin volume                      -> no real supply: the fall is not trusted  (bullish)
    score is -100 (all bearish) .. +100 (all bullish), newest candle counting most.
    """
    out = {"available": False, "score": 0.0, "signals": [], "last": None, "summary": "No volume data (normal for an index)."}
    if df is None or len(df) < lookback + recent + 2 or "Volume" not in df.columns:
        return out
    d = df.tail(lookback + recent + 1)
    if float((d["Volume"] > 0).mean()) < 0.8:
        return out
    hi, lo = d["High"].to_numpy(dtype=float), d["Low"].to_numpy(dtype=float)
    cl, vo = d["Close"].to_numpy(dtype=float), d["Volume"].to_numpy(dtype=float)
    spread = hi - lo
    n = len(d)
    sigs: List[dict] = []
    for k in range(recent):
        i = n - 1 - k
        win = slice(max(0, i - lookback), i)
        avg_sp, avg_v = float(np.mean(spread[win])), float(np.mean(vo[win]))
        if not (avg_sp > 0 and avg_v > 0) or i < 1:
            continue
        rs, rv = spread[i] / avg_sp, vo[i] / avg_v
        pos = (cl[i] - lo[i]) / spread[i] if spread[i] > 0 else 0.5
        up = cl[i] > cl[i - 1]
        name, bias, q = None, 0, 0.0
        if rs >= 1.3 and rv >= 1.5:
            if up and pos >= 0.65:
                name, bias, q = "Strong buying: wide candle, big volume, closed near the high", 1, 70.0 + min(15.0, 8.0 * (rv - 1.5))
            elif up and pos <= 0.35:
                name, bias, q = "Upthrust: price spiked up on big volume but closed near the low (sellers took over)", -1, 75.0
            elif (not up) and pos <= 0.35:
                name, bias, q = "Strong selling: wide candle, big volume, closed near the low", -1, 70.0 + min(15.0, 8.0 * (rv - 1.5))
            elif (not up) and pos >= 0.65:
                name, bias, q = "Stopping volume: price fell on big volume but closed near the high (buyers stepped in)", 1, 70.0
        elif rv >= 1.5 and rs <= 0.8:
            if up:
                name, bias, q = "Effort, no result: big volume but a small up move - sellers are absorbing the buying", -1, 55.0
            else:
                name, bias, q = "Effort, no result: big volume but a small down move - buyers are absorbing the selling", 1, 55.0
        elif rv <= 0.7:
            if up and rs <= 1.0:
                name, bias, q = "No demand: the candle went up on thin volume - the rise is not trusted", -1, 45.0
            elif up and rs >= 1.2:
                name, bias, q = "Wide up candle on thin volume - weak, looks like a trap", -1, 45.0
            elif (not up) and rs <= 1.0:
                name, bias, q = "No supply: the candle went down on thin volume - the fall is not trusted", 1, 45.0
            elif (not up) and rs >= 1.2:
                name, bias, q = "Wide down candle on thin volume - weak selling", 1, 35.0
        if name:
            sigs.append({"time": d.index[i], "bars_ago": k, "name": name, "bias": bias, "quality": float(min(100.0, q)),
                         "spread_x": float(rs), "volume_x": float(rv), "close_pos": float(pos)})
    weights = {0: 0.5, 1: 0.3, 2: 0.2}
    score = float(sum(weights[s["bars_ago"]] * s["bias"] * s["quality"] for s in sigs))
    last = next((s for s in sigs if s["bars_ago"] == 0), None)
    if sigs:
        top = max(sigs, key=lambda s: (-s["bars_ago"], s["quality"]))
        summary = f"{top['name']} ({'latest candle' if top['bars_ago'] == 0 else str(top['bars_ago']) + ' candle(s) ago'})."
    else:
        summary = "Candle size and volume are in line with each other - nothing unusual."
    return {"available": True, "score": float(max(-100.0, min(100.0, score))), "signals": sigs, "last": last,
            "summary": summary}


# --------------------------------------------------------------------------
# 3. day levels: 2 supports + 2 resistances from the open, re-drawn only when price breaks them
# --------------------------------------------------------------------------
def _grade(s: float) -> str:
    return "Strong" if s >= 70 else "Moderate" if s >= 50 else "Weak"


def _round_step(price: float, index: bool) -> float:
    if index:
        return 100.0 if price >= 10000 else 50.0
    for limit, step in ((100, 5.0), (300, 10.0), (700, 25.0), (1500, 50.0), (4000, 100.0), (10000, 250.0)):
        if price < limit:
            return step
    return 500.0


def _bar_end(ts, tf: str) -> pd.Timestamp:
    return pd.Timestamp(ts) + pd.Timedelta(minutes=BAR_MIN.get(tf, 15))


def _daily_atr(daily: Optional[pd.DataFrame], day: pd.Timestamp, atr_tf: float, tf: str) -> float:
    if daily is not None and len(daily) > 16:
        dd = daily[daily.index.normalize() < day]
        if len(dd) > 16:
            a = _f(E.atr(dd, 14).iloc[-1])
            if a > 0:
                return a
    bars_per_day = 375.0 / BAR_MIN.get(tf, 15)
    return atr_tf * math.sqrt(bars_per_day)


def _candidates(hist: pd.DataFrame, tf: str, daily: Optional[pd.DataFrame], day: pd.Timestamp, price: float,
                index: bool) -> List[dict]:
    cands: List[dict] = []
    if len(hist) >= LV.MIN_BARS:
        try:
            _d, _atr_s, _atr_arr, _rv, _va, zones = LV._context(hist, tf, LV._prep(daily), False, None)
            for z in zones:
                if z["strength"] >= 40.0:
                    cands.append({"price": float(z["mid"]), "strength": float(z["strength"]),
                                  "why": "; ".join(z["why"][:2]) or "swing level"})
        except Exception:
            pass
    if daily is not None and len(daily):
        dd = daily[daily.index.normalize() < day]
        if len(dd):
            last = dd.iloc[-1]
            h, l, c = float(last["High"]), float(last["Low"]), float(last["Close"])
            p = (h + l + c) / 3.0
            for name, val in (("R2", p + (h - l)), ("R1", 2 * p - l), ("pivot", p), ("S1", 2 * p - h), ("S2", p - (h - l))):
                cands.append({"price": float(val), "strength": 46.0, "why": f"yesterday's {name} pivot"})
    step = _round_step(price, index)
    base = round(price / step) * step
    for k in range(-6, 7):
        lvl = base + k * step
        if lvl > 0:
            cands.append({"price": float(lvl), "strength": 38.0, "why": f"round number {lvl:,.0f}"})
    # merge candidates that sit almost on top of each other (keep the strongest; a close pair adds weight)
    cands.sort(key=lambda c: c["price"])
    return cands


def anchor_levels(hist: pd.DataFrame, tf: str, daily: Optional[pd.DataFrame], day: pd.Timestamp, price: float,
                  atr_d: float, index: bool) -> dict:
    """Two supports below and two resistances above `price`, picked for strength and nearness."""
    cands = _candidates(hist, tf, daily, day, price, index)
    gap_min = max(0.12 * atr_d, 0.0005 * price)           # a level has to be this far from price to count
    sep_min = max(0.22 * atr_d, 0.0008 * price)           # and the two on one side this far apart
    reach = 1.7 * atr_d

    def pick(side: int) -> List[dict]:
        pool = [c for c in cands if side * (c["price"] - price) >= gap_min and side * (c["price"] - price) <= reach]
        for c in pool:
            c["score"] = c["strength"] - 14.0 * (abs(c["price"] - price) / atr_d)
        pool.sort(key=lambda c: c["score"], reverse=True)
        chosen: List[dict] = []
        for c in pool:
            if all(abs(c["price"] - x["price"]) >= sep_min for x in chosen):
                chosen.append(c)
            if len(chosen) == 2:
                break
        k = 1
        while len(chosen) < 2 and k < 8:                    # nothing strong close by: fall back to ATR steps
            proj = price + side * 0.5 * k * atr_d
            if all(abs(proj - x["price"]) >= sep_min for x in chosen):
                chosen.append({"price": float(proj), "strength": 25.0, "why": "distance projection (no strong level nearby)"})
            k += 1
        chosen.sort(key=lambda c: abs(c["price"] - price))
        return chosen

    ups, dns = pick(+1), pick(-1)
    res = [{"label": f"R{i + 1}", "price": float(c["price"]), "strength": float(c["strength"]), "grade": _grade(c["strength"]),
            "why": c["why"]} for i, c in enumerate(ups)]
    sup = [{"label": f"S{i + 1}", "price": float(c["price"]), "strength": float(c["strength"]), "grade": _grade(c["strength"]),
            "why": c["why"]} for i, c in enumerate(dns)]
    return {"anchor": float(price), "R": res, "S": sup}


def day_levels(df_all: Optional[pd.DataFrame], daily: Optional[pd.DataFrame], tf: str, now=None, trigger: str = "outer",
               is_index: bool = False, max_sets: int = 8) -> dict:
    """
    trigger "outer": a new set is drawn when a candle CLOSES beyond the outer line (R2 or S2) - both lines on that side are gone.
    trigger "first": a new set is drawn as soon as a candle closes beyond the nearest line (R1 or S1).
    """
    bad = {"ok": False, "why": "Day levels are drawn on intraday charts (5m / 15m / 1h).", "sets": [], "events": []}
    if df_all is None or tf not in INTRADAY:
        return bad
    df = LV._prep(df_all)
    if df is None or len(df) < 20:
        bad["why"] = "Not enough candles."
        return bad
    now_ts = pd.Timestamp(now) if now is not None else None
    day = (now_ts if now_ts is not None else df.index[-1]).normalize()
    today = df[df.index.normalize() == day]
    if len(today) == 0:
        bad["why"] = "No candles from today yet - the lines are drawn from the open price once trading starts."
        return bad
    atr_tf = _f(E.atr(df, 14).iloc[-1])
    if not (atr_tf > 0):
        bad["why"] = "Price data is flat."
        return bad
    atr_d = _daily_atr(daily, day, atr_tf, tf)
    first_ts = today.index[0]
    open_px = float(today["Open"].iloc[0])
    session_end = day + pd.Timedelta(hours=SESSION_END[0], minutes=SESSION_END[1])

    def make(hist_end, price):
        hist = df[df.index <= hist_end]
        return anchor_levels(hist, tf, daily, day, price, atr_d, is_index)

    first = make(first_ts, open_px)
    sets = [{"start": first_ts, "end": None, "reason": "Day open", "broken": None, **first}]
    events = [{"time": first_ts, "kind": "open", "set": 0,
               "text": f"Day open {open_px:,.2f}: levels drawn from the open price."}]
    buf = max(0.1 * atr_tf, 0.0003 * open_px)
    idx = 1 if trigger == "first" else -1
    for ts, row in today.iterrows():
        end = _bar_end(ts, tf)
        if now_ts is not None and end > now_ts:
            break                                           # still forming - only closed candles move the levels
        cur = sets[-1]
        if ts < cur["start"] or (len(sets) > 1 and end <= cur["start"]):
            continue
        close = float(row["Close"])
        up_line, dn_line = cur["R"][idx], cur["S"][idx]
        hit = None
        if close > up_line["price"] + buf:
            hit = up_line
        elif close < dn_line["price"] - buf:
            hit = dn_line
        if hit is not None and len(sets) < max_sets:
            cur["end"] = end
            cur["broken"] = f"{hit['label']} {hit['price']:,.2f}"
            new = make(ts, close)
            sets.append({"start": end, "end": None, "reason": f"{hit['label']} broken", "broken": None, **new})
            events.append({"time": end, "kind": "break", "set": len(sets) - 1,
                           "text": f"{hit['label']} {hit['price']:,.2f} broken (candle closed {close:,.2f}) - "
                                   f"new levels drawn from {close:,.2f}; the old lines are faded."})
    last_px = float(df_all["Close"].iloc[-1]) if len(df_all) else open_px
    return {"ok": True, "why": "", "day": day, "sets": sets, "active": sets[-1], "events": events, "price": last_px,
            "open": open_px, "atr_day": atr_d, "trigger": trigger, "session_end": session_end}


def position_text(active: dict, price: float) -> str:
    """Where price sits relative to the active lines, in words."""
    r, s = active["R"], active["S"]
    if not r or not s:
        return ""
    if price > r[-1]["price"]:
        return f"Price is above {r[-1]['label']} ({r[-1]['price']:,.2f}) - a break is under way."
    if price > r[0]["price"]:
        return f"Price is between {r[0]['label']} ({r[0]['price']:,.2f}) and {r[-1]['label']} ({r[-1]['price']:,.2f})."
    if price < s[-1]["price"]:
        return f"Price is below {s[-1]['label']} ({s[-1]['price']:,.2f}) - a break is under way."
    if price < s[0]["price"]:
        return f"Price is between {s[0]['label']} ({s[0]['price']:,.2f}) and {s[-1]['label']} ({s[-1]['price']:,.2f})."
    return f"Price is between {s[0]['label']} ({s[0]['price']:,.2f}) and {r[0]['label']} ({r[0]['price']:,.2f})."
