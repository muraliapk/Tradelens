"""
Market Lens - the advisor.

One job: look at EVERY aspect before a trade idea is allowed to exist, and say plainly
BUY side / SELL side / wait / avoid. It builds on engine.py (trend, momentum, volatility ...)
and levels.py (support / resistance zones, volume, price action, entry + stop planner).

Rules of the road
  * Decisions use COMPLETED candles only, so the answer can only change when a candle closes.
  * Every idea must pass hard gates (data, timing, sideways market, higher-timeframe trend, Nifty,
    zone strength, reward:risk, stop size, volatility, not chasing) AND a weighted scorecard.
  * Only ideas that pass everything are "issued". journal.py then freezes and tracks them.
  * The rules are NOT back-tested on real data. Nothing here is advice.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import daystate as DS
import engine as E
import levels as LV

NAN = float("nan")
INTERVAL_MIN = {"5m": 5, "15m": 15, "1h": 60}
INTRADAY = ("5m", "15m", "1h")
TRADE_TFS = ("5m", "15m", "1h", "1d")
OPEN_T = (9, 15)
CLOSE_T = (15, 30)
FIRST_ENTRY = (9, 30)
DEFAULT_FIRST_ENTRY = "10:15"        # the app / job apply this unless Settings says otherwise: the first hour is used to judge the day
LAST_ENTRY = {"5m": (14, 45), "15m": (14, 45), "1h": (14, 15)}
SQUARE_OFF = (15, 15)
PENDING_BARS = {"5m": 12, "15m": 8, "1h": 4}          # how long a limit order stays valid
HTF = {"5m": ["1h", "1d"], "15m": ["1h", "1d"], "1h": ["1d"], "1d": ["1wk"]}
MARKET_TF = {"5m": "15m", "15m": "15m", "1h": "1h", "1d": "1d"}
TF_NAME = {"5m": "5-minute", "15m": "15-minute", "1h": "1-hour", "1d": "daily", "1wk": "weekly"}

MIN_SCORE = 70.0
LIMITS = {"htf_block": -25.0, "mkt_block": -30.0, "tf_block": -25.0, "zone_min": 50.0, "rr_min": 1.5,
          "stop_min_atr": 0.25, "stop_max_atr": 2.0, "chase_atr": 3.0, "live_tol_atr": 0.35,
          "limit_max_atr": 1.0, "stale_extra_min": 30}
WEIGHTS = {"HTF trend": 20, "Nifty / market": 10, "This timeframe trend": 10, "Level quality": 15,
           "Price-action confirmation": 15, "Volume": 15, "Reward : risk": 10, "Volatility & stop size": 5}

NOT_COVERED = ("Not checked by this tool: news, results / dividend dates, global cues, circuit-limit or F&O ban "
               "lists, bulk deals. Check those yourself before you place any order.")
AVOID_TEXT = "Please avoid trading, Market is unpredictable"


# --------------------------------------------------------------------------
# clock helpers (all times are naive IST wall-clock, like the candles)
# --------------------------------------------------------------------------
def set_first_entry(text) -> None:
    """'HH:MM' - no new intraday call before this time (between 9:30 and 11:00)."""
    global FIRST_ENTRY
    try:
        h, m = [int(x) for x in str(text).split(":")[:2]]
        if (9, 30) <= (h, m) <= (11, 0):
            FIRST_ENTRY = (h, m)
    except (ValueError, TypeError):
        pass


def _at(ts: pd.Timestamp, hm) -> pd.Timestamp:
    return ts.normalize() + pd.Timedelta(hours=hm[0], minutes=hm[1])


def bar_end(ts, tf: str) -> pd.Timestamp:
    """When the candle that STARTS at ts finishes."""
    ts = pd.Timestamp(ts)
    if tf in INTERVAL_MIN:
        end = ts + pd.Timedelta(minutes=INTERVAL_MIN[tf])
        close = _at(ts, CLOSE_T)
        return min(end, close) if ts < close else end
    if tf == "1d":
        return _at(ts, CLOSE_T)
    if tf == "1wk":
        monday = ts.normalize() - pd.Timedelta(days=ts.weekday())
        return _at(monday + pd.Timedelta(days=4), CLOSE_T)
    return ts + pd.Timedelta(days=1)


def drop_forming(df: Optional[pd.DataFrame], tf: str, now: pd.Timestamp) -> Optional[pd.DataFrame]:
    if df is None or len(df) == 0:
        return df
    if bar_end(df.index[-1], tf) > now:
        return df.iloc[:-1]
    return df


def completed(frames: Optional[Dict[str, pd.DataFrame]], now) -> Dict[str, pd.DataFrame]:
    now = pd.Timestamp(now)
    out = {}
    for tf, df in (frames or {}).items():
        if df is None or len(df) == 0:
            continue
        d = drop_forming(df, tf, now)
        if d is not None and len(d):
            out[tf] = d
    return out


def session_open(now) -> bool:
    now = pd.Timestamp(now)
    return now.weekday() < 5 and _at(now, OPEN_T) <= now < _at(now, CLOSE_T)


def next_open_text(now) -> str:
    now = pd.Timestamp(now)
    day = now.normalize()
    if now.weekday() < 5 and now < _at(now, OPEN_T):
        return "today 9:15 AM"
    day += pd.Timedelta(days=1)
    while day.weekday() >= 5:
        day += pd.Timedelta(days=1)
    return f"{day:%a %d %b} 9:15 AM"


def _tick(x: float, mode: str = "nearest", t: float = 0.05) -> float:
    if not math.isfinite(x):
        return x
    if mode == "down":
        return round(math.floor(x / t + 1e-9) * t, 2)
    if mode == "up":
        return round(math.ceil(x / t - 1e-9) * t, 2)
    return round(round(x / t) * t, 2)


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def _f(x) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else NAN
    except Exception:
        return NAN


def _hm(ts) -> str:
    return pd.Timestamp(ts).strftime("%I:%M %p").lstrip("0")


# --------------------------------------------------------------------------
# market regime (sideways detector)
# --------------------------------------------------------------------------
def regime(df: Optional[pd.DataFrame]) -> dict:
    """SIDEWAYS needs 3 of 6 'nothing is happening' signs and a weak ADX; strong ADX is never sideways."""
    out = {"state": "UNKNOWN", "adx": NAN, "plus_di": NAN, "minus_di": NAN, "checks": [], "hits": 0,
           "note": "Not enough candles to judge."}
    if df is None or len(df) < 60:
        return out
    ax, pdi, mdi = E.adx(df)
    an = _f(E.atr(df, 14).iloc[-1])
    adx_now = _f(ax.iloc[-1])
    if not (an > 0) or not math.isfinite(adx_now):
        return out
    c = df["Close"]
    e20 = E.ema(c, 20)
    slope = abs(float(e20.iloc[-1] - e20.iloc[-11])) / an
    disp = abs(float(c.iloc[-1] - c.iloc[-21])) / an
    rng = float(df["High"].tail(30).max() - df["Low"].tail(30).min()) / an
    sgn = np.sign((c - e20).tail(21).to_numpy(dtype=float))
    crosses = int(np.sum(sgn[1:] * sgn[:-1] < 0))
    path20 = float(np.abs(np.diff(c.tail(21).to_numpy(dtype=float))).sum())
    eff20 = abs(float(c.iloc[-1] - c.iloc[-21])) / path20 if path20 > 0 else 0.0
    checks = [
        (f"Trend strength (ADX {adx_now:.0f}) is weak", adx_now < 20),
        ("The 20-EMA is almost flat", slope < 0.6),
        ("Price has barely moved over the last 20 candles", disp < 1.5),
        (f"Price keeps crossing its 20-EMA ({crosses} times)", crosses >= 4),
        ("Price is stuck in a tight 30-candle range", rng < 5.0),
        (f"Price zig-zags: only {eff20 * 100:.0f}% of its travel over 20 candles was real progress", eff20 < 0.25),
    ]
    hits = sum(1 for _, ok in checks if ok)
    p_, m_ = _f(pdi.iloc[-1]), _f(mdi.iloc[-1])
    if hits >= 3 and adx_now < 25:
        state, note = "SIDEWAYS", f"{hits} of 6 signs say the market is going nowhere."
    elif adx_now >= 22:
        state = "TRENDING_UP" if p_ > m_ else "TRENDING_DOWN"
        note = f"ADX {adx_now:.0f}: a {'rising' if p_ > m_ else 'falling'} trend is in force."
    else:
        state, note = "MIXED", f"ADX {adx_now:.0f}: no clear trend yet ({hits} of 6 sideways signs)."
    return {"state": state, "adx": adx_now, "plus_di": p_, "minus_di": m_, "checks": checks, "hits": hits, "note": note}


def market_context(bdone: Optional[Dict[str, pd.DataFrame]], tf: str, now=None) -> dict:
    out = {"available": False, "bias": NAN, "label": "n/a", "regime": None, "key": None, "session": None, "state": None,
           "day": None}
    if not bdone:
        return out
    key = MARKET_TF.get(tf, "1d")
    if key not in bdone:
        key = "1d" if "1d" in bdone else None
    if key is None:
        return out
    s1 = E.tf_snapshot(bdone.get(key))
    s2 = E.tf_snapshot(bdone.get("1d")) if key != "1d" else None
    if not s1 and not s2:
        return out
    if s1 and s2:
        bias = 0.6 * s1["bias"] + 0.4 * s2["bias"]
    else:
        bias = (s1 or s2)["bias"]
    reg = regime(bdone.get(key))
    sess = DS.session_regime(bdone.get(key), key, now, bdone.get("1d")) if key in INTRADAY else None
    day = DS.day_bias(bdone.get(key), key, now, bdone.get("1d")) if key in INTRADAY else None
    return {"available": True, "bias": float(bias), "label": E.dir_label(bias), "key": key,
            "regime": reg, "session": sess, "state": DS.market_state(reg, sess), "day": day}


def stance(symbol: str, tf: str, done: Dict[str, pd.DataFrame], now, eng: Optional[dict] = None) -> dict:
    """
    ONE plain-language reading of an instrument, used by the Trade tab banner AND the Analyze tab headline, so the two can never
    disagree. It reconciles three things that look at the same chart differently:
      * the trend reading (moving averages + structure: slow, looks back 20-50 candles),
      * the regime (is price actually going anywhere? sideways / zig-zag days are never tradable),
      * how today is moving (up or down from the open and from yesterday's close).
    {"ok", "word", "cls" ("buy" | "sell" | "avoid" | ""), "line", "bad", "state", "reasons", "trend", "day"}
    """
    out = {"ok": False, "word": "NO READING", "cls": "", "line": "Not enough candles to read this instrument.",
           "bad": False, "state": None, "reasons": [], "trend": NAN, "day": None, "regime": None, "session": None}
    df = (done or {}).get(tf)
    if df is None or len(df) < 60:
        return out
    daily = done.get("1d")
    reg = regime(df)
    sess = DS.session_regime(df, tf, now, daily) if tf in INTRADAY else None
    day = DS.day_bias(df, tf, now, daily) if tf in INTRADAY else None
    ms = DS.market_state(reg, sess)
    trend = float(eng["bias"]["score"]) if eng and eng.get("ok") else NAN
    tlabel = E.dir_label(trend).lower() if math.isfinite(trend) else "unknown"
    out.update(ok=True, state=ms, bad=ms["bad"], reasons=list(ms["reasons"]), trend=trend, day=day, regime=reg, session=sess)
    day_ok = bool(day and day.get("available"))
    if ms["bad"]:
        word = "SIDEWAYS" if ms["state"] == "SIDEWAYS" else "CHOPPY"
        line = (f"{AVOID_TEXT}. Price is going nowhere, so both buying and selling keep hitting stop-losses.")
        if math.isfinite(trend) and abs(trend) >= 25:
            line += (f" The trend indicators still read {tlabel} ({trend:+.0f}), but they look back 20-50 candles and price has made "
                     "no real progress, so that reading is not a reason to trade now.")
        out.update(word=f"{word} - AVOID", cls="avoid", line=line)
        return out
    day_s = float(day["score"]) if day_ok else 0.0
    blend = (0.5 * trend + 0.5 * day_s) if (math.isfinite(trend) and day_ok) else (trend if math.isfinite(trend) else day_s)
    word = "BULLISH" if blend >= 35 else "BEARISH" if blend <= -35 else "NEUTRAL"
    cls = "buy" if word == "BULLISH" else "sell" if word == "BEARISH" else ""
    parts = []
    if math.isfinite(trend):
        parts.append(f"Trend reading {tlabel} ({trend:+.0f})")
    if day_ok:
        parts.append(f"today {day['label'].lower()} ({day['chg_pct']:+.2f}%)")
    detail = "; ".join(parts) + "."
    if day_ok and math.isfinite(trend) and abs(trend) >= 25 and abs(day_s) >= 35 and trend * day_s < 0:
        word = "FALLING DAY" if day_s < 0 else "RISING DAY"
        cls = "sell" if day_s < 0 else "buy"
        line = (f"{detail} Today moves against the bigger trend. "
                + ("Sell-side (PUT) ideas are allowed with a smaller quantity; buying waits until the fall stops."
                   if day_s < 0 else "Buy-side (CALL) ideas are allowed with a smaller quantity; selling waits until the rise stops."))
    elif word == "BULLISH":
        line = f"{detail} Buy-side (CALL) ideas are preferred; sell-side ideas are blocked unless the day turns."
    elif word == "BEARISH":
        line = f"{detail} Sell-side (PUT) ideas are preferred; buy-side ideas are blocked unless the day turns."
    else:
        line = f"{detail} No clear direction - only a clean setup at a strong level will pass."
    out.update(word=word, cls=cls, line=line)
    return out


_MK_CACHE: dict = {}


def _market_cached(bdone: Optional[Dict[str, pd.DataFrame]], tf: str, now=None) -> dict:
    """market_context() depends only on the Nifty candles, which are the same for every symbol in one scan."""
    try:
        day = pd.Timestamp(now).normalize() if now is not None else None
        key = (tf, day) + tuple((k, len(v), v.index[-1]) for k, v in sorted((bdone or {}).items()))
    except Exception:
        return market_context(bdone, tf, now)
    hit = _MK_CACHE.get(key)
    if hit is None:
        hit = market_context(bdone, tf, now)
        if len(_MK_CACHE) > 64:
            _MK_CACHE.clear()
        _MK_CACHE[key] = hit
    return hit


# --------------------------------------------------------------------------
# F&O guidance (option BUYING only - this tool never suggests writing options)
# --------------------------------------------------------------------------
def _nominal_step(symbol: str, price: float) -> float:
    s = symbol.upper()
    if s in ("NIFTY 50", "^NSEI", "NIFTY"):
        return 50.0
    if s in ("BANK NIFTY", "BANKNIFTY", "^NSEBANK"):
        return 100.0
    for limit, step in ((100, 2.5), (250, 5.0), (500, 10.0), (1000, 20.0), (2500, 50.0), (5000, 100.0)):
        if price < limit:
            return step
    return 200.0


def fno_name(symbol: str) -> str:
    s = symbol.upper().strip()
    if s in ("NIFTY 50", "^NSEI", "NIFTY"):
        return "NIFTY"
    if s in ("BANK NIFTY", "BANKNIFTY", "^NSEBANK"):
        return "BANKNIFTY"
    return s


def fno_plan(symbol: str, side: str, entry: float, stop: float, t1: float, t2: float, tf: str,
             capital: float, risk_pct: float) -> dict:
    """Which option to buy: Call for the BUY side, Put for the SELL side; which strike; what to watch."""
    is_call = side == "long"
    kind = "CALL (CE)" if is_call else "PUT (PE)"
    step = _nominal_step(symbol, entry)
    atm = round(entry / step) * step
    itm_one = atm - step if is_call else atm + step
    swing = tf in ("1h", "1d")
    pick = itm_one if swing else atm
    why = ("1 strike in-the-money: it keeps more of the move and loses less to time decay on a slower trade."
           if swing else
           "At-the-money: it reacts fastest to a quick intraday move.")
    budget = capital * risk_pct / 100.0
    pretty = f"{pick:,.2f}".rstrip("0").rstrip(".")
    plain = f"{pick:.2f}".rstrip("0").rstrip(".")
    contract = f"{fno_name(symbol)} {plain} {'CE' if is_call else 'PE'}"
    return {
        "type": kind, "short": "CE" if is_call else "PE", "contract": contract,
        "headline": f"BUY {contract}",
        "strike": float(pick), "strike_text": f"about {pretty}", "strike_kind": "1 strike ITM" if swing else "ATM",
        "why": why, "budget": float(budget),
        "lines": [
            f"Buy the {kind} - not the other side. Never sell / write options from these ideas.",
            f"Strike: pick the listed strike closest to {pretty} ({'1 strike in-the-money' if swing else 'at-the-money'}). "
            "Strike gaps differ per stock and NSE revises them - use the nearest strike in your broker's option chain.",
            f"{why}",
            "Expiry: take one with at least 3-4 trading days left and avoid expiry day itself (premium melts fast).",
            f"Exit by the STOCK price, not the premium: stop-loss if the stock trades at {stop:,.2f}, "
            f"book profit at {t1:,.2f} (T1) and {t2:,.2f} (T2).",
            f"Money rule: keep the total premium you pay at or below Rs {budget:,.0f} (your risk per trade), so even a "
            "full loss of the premium stays inside your limit. Lot size and premium: check your broker.",
        ],
    }


def option_exits(side: str, entry: float, stop: float, t1: float, t2: float, lot_size: int, premium: float,
                 strike_kind: str = "ATM", capital: float = 0.0, risk_pct: float = 1.0, delta: Optional[float] = None) -> dict:
    """
    A rough guide for the option you BUY, from the premium you see in your broker. The levels themselves are on the
    index / stock; the premium only follows them roughly (delta ~0.5 at-the-money, ~0.6 one strike in-the-money).
    Real premiums also move with time decay and volatility, so treat every number here as an estimate.
    """
    d = delta if delta else (0.5 if strike_kind.upper().startswith("ATM") else 0.6)
    lot_size, premium = max(1, int(lot_size)), float(premium)
    p_sl = max(0.05, premium - d * abs(entry - stop))
    p_t1 = premium + d * abs(t1 - entry)
    p_t2 = premium + d * abs(t2 - entry)
    cost = premium * lot_size
    loss_lot = (premium - p_sl) * lot_size
    gain_t1 = (p_t1 - premium) * lot_size
    gain_t2 = (p_t2 - premium) * lot_size
    budget = capital * risk_pct / 100.0
    lots_risk = int(budget // loss_lot) if loss_lot > 0 else 0
    lots_cash = int(capital // cost) if cost > 0 and capital > 0 else 0
    lots = max(0, min(lots_risk, lots_cash)) if capital > 0 else lots_risk
    return {"delta": d, "premium": premium, "p_sl": p_sl, "p_t1": p_t1, "p_t2": p_t2, "cost_lot": cost,
            "loss_lot": loss_lot, "gain_t1_lot": gain_t1, "gain_t2_lot": gain_t2, "budget": budget,
            "lots_risk": lots_risk, "lots_cash": lots_cash, "lots": lots, "lot_size": lot_size,
            "kind": "CALL (CE)" if side == "long" else "PUT (PE)"}


# --------------------------------------------------------------------------
# the decision
# --------------------------------------------------------------------------
def _row(aspect, status, note, pts=None, mx=None, gate=False):
    return {"aspect": aspect, "status": status, "note": note, "pts": pts, "max": mx, "gate": gate}


def _status(good: bool, mid: bool = False) -> str:
    return "pass" if good else "warn" if mid else "fail"


def _side_words(side: str) -> dict:
    if side == "long":
        return {"side": "BUY", "word": "BUY SIDE", "verb": "buy", "dir": "up", "opt": "CALL"}
    return {"side": "SELL", "word": "SELL SIDE", "verb": "sell", "dir": "down", "opt": "PUT"}


def _base(symbol: str, tf: str, now: pd.Timestamp) -> dict:
    return {"ok": True, "symbol": symbol, "tf": tf, "now": now, "action": "NO_TRADE", "headline": "NO TRADE",
            "side": None, "side_text": None, "when": "", "next_check": None, "plan": None, "score": NAN,
            "grade": "-", "min_score": MIN_SCORE, "scorecard": [], "blockers": [], "warnings": [],
            "positives": [], "regime": None, "market": None, "fno": None, "lv": None, "price": NAN, "atr": NAN,
            "asof": None, "not_covered": NOT_COVERED, "watch": ""}


def _next_check(tf: str, df_done: pd.DataFrame, now: pd.Timestamp) -> Optional[pd.Timestamp]:
    if tf == "1d":
        return None
    last_end = bar_end(df_done.index[-1], tf)
    nxt = last_end + pd.Timedelta(minutes=INTERVAL_MIN[tf])
    while nxt <= now:
        nxt += pd.Timedelta(minutes=INTERVAL_MIN[tf])
    cap = _at(now, CLOSE_T)
    return nxt if nxt <= cap else None


def _grade(score: float) -> str:
    return "A" if score >= 82 else "B" if score >= 70 else "C" if score >= 60 else "D"


def _pending_expiry(tf: str, now: pd.Timestamp) -> pd.Timestamp:
    if tf == "1d":
        d = now.normalize()
        for _ in range(3):
            d += pd.Timedelta(days=1)
            while d.weekday() >= 5:
                d += pd.Timedelta(days=1)
        return _at(d, CLOSE_T)
    exp = now + pd.Timedelta(minutes=PENDING_BARS[tf] * INTERVAL_MIN[tf])
    return min(exp, _at(now, (15, 0)))


def _assess(s: dict, ctx: dict) -> dict:
    """Run one candidate setup through every gate and the scorecard."""
    lv, live, atr, tf = ctx["lv"], ctx["live"], ctx["atr"], ctx["tf"]
    sign = 1 if s["side"] == "long" else -1
    kind = s["kind"]
    price_done = lv["price"]
    # which way is TODAY moving (this instrument, and the Nifty)? The slow trend tests lag a falling or rising day by hours.
    od, md = ctx.get("own_day"), ctx.get("mkt_day")
    own_ok = bool(od and od.get("available"))
    mkt_ok = bool(md and md.get("available"))
    day_al = sign * od["score"] / 100.0 if own_ok else 0.0
    mkt_al = sign * md["score"] / 100.0 if mkt_ok else None
    follow = bool(own_ok and day_al >= 0.35 and (ctx["is_index"] or mkt_al is None or mkt_al >= 0.2))
    counter = False
    mode, entry, wait_note = None, s["entry"], ""

    if kind == "breakout_now" or (s["ready"] and kind in ("pullback", "rejection")):
        mode = "market"
        entry = live
    elif kind in ("pullback", "rejection"):
        inside = s["zone_low"] <= live <= s["zone_high"]
        beyond = (live < s["zone_low"]) if sign > 0 else (live > s["zone_high"])
        gap = sign * (live - s["entry"]) / atr          # >0 means price is still on the near side of the limit
        if inside:
            wait_note = ("Price is inside the zone - wait for a candle to CLOSE with a confirming signal "
                         f"({'bullish' if sign > 0 else 'bearish'}) before acting.")
        elif beyond:
            wait_note = "Price has already gone through the zone - this idea is failing, not waiting."
        elif 0 < gap <= LIMITS["limit_max_atr"]:
            mode, entry = "limit", s["entry"]
        else:
            wait_note = (f"Zone is {abs(live - s['entry']) / atr:.1f} ATR away - too far to place an order yet.")
    else:
        wait_note = f"Needs a candle to CLOSE {'above' if sign > 0 else 'below'} {s['entry']:.2f} first."

    stop, t1, t2 = s["stop"], s["t1"], s["t2"]
    entry_r = _tick(entry, "nearest")
    if sign > 0:
        stop_r, t1_r, t2_r = _tick(stop, "down"), _tick(t1, "down"), _tick(t2, "down")
    else:
        stop_r, t1_r, t2_r = _tick(stop, "up"), _tick(t1, "up"), _tick(t2, "up")
    ordered = (stop_r < entry_r < t1_r < t2_r) if sign > 0 else (stop_r > entry_r > t1_r > t2_r)
    risk = abs(entry_r - stop_r)
    rr1 = abs(t1_r - entry_r) / risk if risk > 0 else 0.0
    rr2 = abs(t2_r - entry_r) / risk if risk > 0 else 0.0
    risk_atr = risk / atr if atr > 0 else NAN

    rows, blockers, warns, goods = [], [], [], []

    gate_note: Dict[str, List[str]] = {}          # scored aspect -> reasons a hard gate failed for it

    def gate(aspect, ok, good_note, bad_note, soft=False, into=None):
        """A hard safety check. `into` folds its row into a scored aspect so each aspect shows once."""
        if into is None:
            rows.append(_row(aspect, "pass" if ok else ("warn" if soft else "fail"), good_note if ok else bad_note, gate=True))
        elif not ok:
            gate_note.setdefault(into, []).append(bad_note)
        if ok:
            goods.append(good_note)
        elif soft:
            warns.append(bad_note)
        else:
            blockers.append(bad_note)

    pts_total, pts_max = 0.0, 0.0

    def scored(aspect, pts, mx, status, note):
        nonlocal pts_total, pts_max
        pts_total += pts
        pts_max += mx
        if aspect in gate_note:
            status, note = "fail", " ".join(gate_note[aspect]) + " (this blocks the trade)"
        rows.append(_row(aspect, status, note, pts=round(pts, 1), mx=mx))
        if status == "fail" and aspect not in gate_note:
            warns.append(note)

    # ---- gates ------------------------------------------------------------
    if ordered and risk > 0:
        bad_order = "Entry, stop-loss and targets do not line up."
    elif sign * (live - stop) <= 0:
        bad_order = "Price has already gone through the stop-loss level - the idea is dead."
    elif sign * (t1_r - entry_r) <= 0:
        bad_order = "Price is already at or beyond Target 1 - the move has happened, do not chase."
    else:
        bad_order = "Entry, stop-loss and targets do not line up."
    gate("Entry is workable", ordered and risk > 0,
         "Entry, stop-loss and targets are in a sensible order.", bad_order)
    gate("Zone strength", s["zone_strength"] >= LIMITS["zone_min"],
         f"The {'support' if sign > 0 else 'resistance'} zone is strong ({s['zone_strength']:.0f}/100).",
         f"The zone is too weak ({s['zone_strength']:.0f}/100, need {LIMITS['zone_min']:.0f}+).", into="Level quality")
    gate("Reward : risk", rr1 >= LIMITS["rr_min"],
         f"Target 1 pays {rr1:.1f}x the risk.", f"Target 1 pays only {rr1:.1f}x the risk (need {LIMITS['rr_min']:.1f}x+).",
         into="Reward : risk")
    gate("Stop size", LIMITS["stop_min_atr"] <= risk_atr <= LIMITS["stop_max_atr"],
         f"Stop is {risk_atr:.1f} ATR away - neither too tight nor too wide.",
         f"Stop is {risk_atr:.1f} ATR away (want {LIMITS['stop_min_atr']:.2f}-{LIMITS['stop_max_atr']:.1f}): "
         + ("it would be hit by normal noise." if risk_atr < LIMITS["stop_min_atr"] else "too much to lose for this setup."),
         into="Volatility & stop size")
    ema20 = ctx["ema20"]
    stretch = sign * (live - ema20) / atr if atr > 0 else 0.0
    gate("Not chasing", stretch <= LIMITS["chase_atr"],
         "Price is not stretched away from its average.",
         f"Price is {stretch:.1f} ATR beyond its 20-EMA - chasing an extended move.")

    # higher timeframe
    htf = ctx["htf"]
    if htf:
        worst = min(sign * v["bias"] for v in htf.values())
        al = float(np.mean([sign * v["bias"] for v in htf.values()])) / 100.0
        names = ", ".join(f"{TF_NAME.get(k, k)} {E.dir_label(v['bias']).lower()} ({v['bias']:+.0f})" for k, v in htf.items())
        thr = (-101.0 if day_al >= 0.5 else -60.0) if follow else LIMITS["htf_block"]   # a clear move today outranks a lagging bigger-trend reading
        day_note, al_eff = "", al
        if follow and al < 0.3:
            al_eff = max(al, 0.6 * day_al + 0.4 * al)
            counter = al < 0.0
            day_note = (f" Today's move agrees with this trade ({od['note']})"
                        + (" - so it is allowed against the bigger trend, with a smaller quantity." if counter else "."))
        gate("Higher-timeframe direction", worst > thr,
             f"Bigger picture agrees or is neutral: {names}.{day_note}", f"Bigger picture is against this trade: {names}.",
             into="HTF trend")
        pts = 20.0 * _clip(al_eff / 0.5, 0.0, 1.0)
        scored("HTF trend", pts, 20, _status(al_eff >= 0.3, al_eff >= 0.0), f"{names}.{day_note}")
    else:
        pts_max += 0.0
        rows.append(_row("HTF trend", "warn", "Higher-timeframe data not available - not scored.", gate=False))
        warns.append("Higher-timeframe data not available.")

    vscale = ctx["vol_scale"] * (0.75 if counter else 1.0)

    # Nifty / market
    mk = ctx["market"]
    if ctx["is_index"]:
        scored("Nifty / market", 10.0, 10, "pass", "This instrument IS the market.")
    elif mk["available"]:
        bias_eff, today_txt = mk["bias"], ""
        if mkt_ok:
            bias_eff = 0.5 * mk["bias"] + 0.5 * md["score"]
            today_txt = f"; today it is {md['label'].lower()} ({md['chg_pct']:+.1f}%)"
        m = sign * bias_eff / 100.0
        gate("Nifty direction", m > LIMITS["mkt_block"] / 100.0,
             f"Nifty is {mk['label'].lower()} ({mk['bias']:+.0f}){today_txt} - not against you.",
             f"Nifty is {mk['label'].lower()} ({mk['bias']:+.0f}){today_txt} - against a {_side_words(s['side'])['verb']} trade.",
             into="Nifty / market")
        scored("Nifty / market", 10.0 * _clip((m + 0.25) / 0.75, 0.0, 1.0), 10, _status(m >= 0.25, m > -0.1),
               f"Nifty ({TF_NAME.get(mk['key'], mk['key'])} + daily) reads {mk['label'].lower()} ({mk['bias']:+.0f}){today_txt}.")
    else:
        rows.append(_row("Nifty / market", "warn", "Nifty data not available - not scored.", gate=False))
        warns.append("Nifty data not available.")

    # this timeframe trend
    tb = ctx["eng_bias"]
    if math.isfinite(tb):
        tb_eff = 0.5 * tb + 0.5 * od["score"] if own_ok else tb
        x = sign * tb_eff / 100.0
        tday = f" Today: {od['label'].lower()} ({od['chg_pct']:+.1f}%)." if own_ok else ""
        gate("This-timeframe trend", x > LIMITS["tf_block"] / 100.0,
             f"The {TF_NAME.get(tf, tf)} trend ({ctx['eng_label'].lower()}) is not against you.{tday}",
             f"The {TF_NAME.get(tf, tf)} trend is {ctx['eng_label'].lower()} - against this trade.{tday}",
             into="This timeframe trend")
        scored("This timeframe trend", 10.0 * _clip((x + 0.1) / 0.6, 0.0, 1.0), 10, _status(x >= 0.3, x > -0.1),
               f"Trend, momentum and structure: {ctx['eng_label'].lower()} ({tb:+.0f}).{tday}")

    # level quality
    strong_h = [h for h in s["hurdles"] if h["strength"] >= 50]
    lq = 15.0 * _clip((s["zone_strength"] - 40.0) / 50.0, 0.0, 1.0) - (3.0 if strong_h else 0.0)
    lq = max(0.0, lq)
    scored("Level quality", lq, 15, _status(lq >= 10, lq >= 6),
           f"Zone {s['zone_low']:.2f}-{s['zone_high']:.2f}, strength {s['zone_strength']:.0f}/100"
           + (f"; a strong level at {strong_h[0]['mid']:.2f} sits in the way of T1." if strong_h else "."))

    # price action
    pa = lv["price_action"]
    want = "bull" if sign > 0 else "bear"
    conf = None
    for e in pa["events"]:
        if e["final"] and e["bars_ago"] <= 2 and e["bias"] == want and e["quality"] >= 50:
            if kind == "breakout_now" and e["name"].startswith(("Breakout", "Breakdown")):
                conf = e
                break
            if kind in ("pullback", "rejection") and not e["name"].startswith(("Breakout", "Breakdown")) \
                    and e["zone_id"] == s["zone_id"]:
                conf = e
                break
    if conf is not None:
        scored("Price-action confirmation", max(9.0, 15.0 * min(1.0, conf["quality"] / 85.0)), 15, "pass",
               f"{conf['name']} ({conf['quality']:.0f}/100) closed {conf['bars_ago']} candle(s) ago.")
    else:
        al_pa = sign * pa["score"] / 100.0
        scored("Price-action confirmation", 6.0 * _clip((al_pa + 0.25) / 0.75, 0.0, 1.0), 15, "warn",
               "No confirming candle has closed at the level yet - the order is a pre-placed limit order.")

    # volume (pressure) and volume-spread analysis (does the candle size agree with the volume?)
    vol = lv["volume"]
    va = ctx.get("vsa") or {"available": False}
    vsa_pts, vsa_note = 0.0, ""
    if va.get("available"):
        vsc = sign * va["score"]
        gate("Volume vs spread", vsc > -35.0, f"Candle size and volume agree with this idea. {va['summary']}",
             f"Volume and candle size do not back this {_side_words(s['side'])['verb']} idea: {va['summary']}", into="Volume")
        vsa_pts = 3.0 * _clip(vsc / 50.0, -1.0, 1.0)
        vsa_note = f" Spread check: {va['summary']}"
    if vol["available"]:
        vs = sign * vol["score"] / 100.0
        rv = vol.get("rvol", NAN)
        pts = _clip(15.0 * _clip((vs + 0.2) / 0.8, 0.0, 1.0) + vsa_pts, 0.0, 15.0)
        note = f"{vol['label'].split(' (')[0]} (pressure {vol['score']:+.0f})"
        if math.isfinite(rv):
            note += f", last candle volume {rv:.1f}x its average"
            if rv < 0.6:
                pts = max(0.0, pts - 3.0)
                note += " - thin"
        scored("Volume", pts, 15, _status(vs >= 0.25 and vsa_pts >= -1.0, vs > -0.1), note + "." + vsa_note)
    else:
        rows.append(_row("Volume", "warn", "No volume data for this instrument (normal for an index) - not scored.", gate=False))

    # reward : risk score
    scored("Reward : risk", 10.0 * _clip((rr1 - 1.0) / 1.5, 0.0, 1.0), 10, _status(rr1 >= 2.0, rr1 >= LIMITS["rr_min"]),
           f"T1 {rr1:.1f}x, T2 {rr2:.1f}x of the risk. {s['t1_reason']}.")

    # volatility & stop size
    vr = ctx["vol_regime"]
    ok_vol = vr != "Extreme"
    gate("Volatility", ok_vol, f"Volatility is {vr.lower()}.",
         "Volatility is extreme - moves are too violent to size safely.", into="Volatility & stop size")
    vpts = 5.0 if (vr in ("Low", "Normal") and 0.4 <= risk_atr <= 1.6) else 3.0 if ok_vol else 0.0
    scored("Volatility & stop size", vpts, 5, _status(vpts >= 5, vpts >= 3),
           f"{vr} volatility, stop {risk_atr:.1f} ATR." + (" Quantity is cut to " + f"{vscale * 100:.0f}% of normal."
                                                          if vscale < 1.0 else ""))

    # sizing
    size = E.position_size(ctx["capital"], ctx["risk_pct"], entry_r, stop_r, vscale)
    if ctx["is_index"] and risk > 0:                  # an index has no shares: size it by risk, not by cash (it is traded as F&O)
        units = int((ctx["capital"] * ctx["risk_pct"] / 100.0 * vscale) // risk)
        size = {"qty": units, "risk_amount": units * risk, "value": units * entry_r, "capped": False}
    gate("Position size", size["qty"] >= 1,
         f"Quantity {size['qty']} keeps the loss near Rs {size['risk_amount']:,.0f}.",
         "Capital / risk settings are too small for even 1 share at this stop distance.")

    score = 100.0 * pts_total / pts_max if pts_max > 0 else 0.0
    return {"s": s, "mode": mode, "entry": entry_r, "stop": stop_r, "t1": t1_r, "t2": t2_r, "risk": risk, "rr1": rr1,
            "rr2": rr2, "risk_atr": risk_atr, "rows": rows, "blockers": blockers, "warns": warns, "goods": goods,
            "score": score, "wait_note": wait_note, "size": size, "conf": conf}


def evaluate(symbol: str, tf: str, raw: Dict[str, pd.DataFrame], bench_raw: Optional[Dict[str, pd.DataFrame]],
             now, capital: float = 100000.0, risk_pct: float = 1.0, block_reason: Optional[str] = None,
             min_score: float = MIN_SCORE, fast: bool = False) -> dict:
    """The one entry point. `raw` frames may end with a still-forming candle; completed-only maths happens inside.
    `fast=True` (used by the back-test) skips the heavy maths for a sideways instrument, which can never produce a call."""
    now = pd.Timestamp(now)
    res = _base(symbol, tf, now)
    sym_u = symbol.upper().strip()
    is_index = sym_u in ("NIFTY 50", "BANK NIFTY", "NIFTY", "BANKNIFTY") or sym_u.startswith("^")
    raw = {k: v for k, v in (raw or {}).items() if v is not None and len(v)}
    if tf not in raw or len(raw[tf]) < LV.MIN_BARS + 1:
        res.update(action="NO_TRADE", headline="NO TRADE",
                   when=f"Not enough {TF_NAME.get(tf, tf)} candles for {symbol} (need {LV.MIN_BARS + 1}+). "
                        "Check the symbol, or Yahoo may be busy - try again in a minute.")
        res["blockers"].append("Not enough price history.")
        return res
    done = completed(raw, now)
    bdone = completed(bench_raw, now) if bench_raw else {}
    df = done.get(tf)
    if df is None or len(df) < LV.MIN_BARS:
        res.update(when="Not enough completed candles yet.", blockers=["Not enough completed candles."])
        return res
    live = float(raw[tf]["Close"].iloc[-1])
    asof = df.index[-1]
    res.update(price=live, asof=asof)
    if fast:
        quick = regime(df)
        if quick["state"] == "SIDEWAYS":
            res.update(action="AVOID", headline="AVOID TRADING", when=AVOID_TEXT + ".", regime=quick)
            res["blockers"] = [quick["note"]]
            return res
        if tf in INTRADAY:
            qs = DS.session_regime(df, tf, now, done.get("1d"))
            if qs["state"] == "CHOPPY":
                res.update(action="AVOID", headline="AVOID TRADING", when=AVOID_TEXT + ".", regime=quick, session=qs)
                res["blockers"] = [qs["note"]]
                return res

    # ---- engine + levels (completed candles only) ---------------------------
    try:
        eng = E.analyze(done, tf, None if is_index else bdone.get("1d"))
    except Exception:
        eng = {"ok": False}
    eng_bias = eng["bias"]["score"] if eng.get("ok") else NAN
    eng_label = eng["bias"]["label"] if eng.get("ok") else "unknown"
    vol_regime = eng["volatility"]["regime"] if eng.get("ok") else "Normal"
    vol_scale = eng["volatility"]["risk_scale"] if eng.get("ok") else 1.0
    lv = LV.analyze_levels(df, tf, daily=done.get("1d"), bias_score=(eng_bias if math.isfinite(eng_bias) else None),
                           forming=False)
    if not lv["ok"]:
        res.update(when=lv["error"], blockers=[lv["error"]])
        return res
    atr = lv["atr"]
    res.update(atr=atr, lv=lv)

    htf = {}
    for k in HTF.get(tf, []):
        snap = E.tf_snapshot(done.get(k)) if k in done else None
        if snap:
            htf[k] = snap
    mk = _market_cached(bdone, tf, now)
    own_reg = regime(df)
    own_sess = DS.session_regime(df, tf, now, done.get("1d")) if tf in INTRADAY else None
    own_day = DS.day_bias(df, tf, now, done.get("1d")) if tf in INTRADAY else None
    mkt_reg = mk["regime"] if mk.get("available") else None
    res.update(regime=own_reg, market=mk, session=own_sess, market_state=mk.get("state"), day=own_day)

    # ---- hard gates that apply before any setup is looked at ----------------
    pre_rows, pre_block = [], []
    now_open = session_open(now)
    intraday = tf in INTRADAY
    pre_state = None            # "CLOSED" / "EARLY" / "LATE" / "STALE"

    if not now_open:
        pre_state = "CLOSED"
        msg = f"Market is closed. New ideas start again {next_open_text(now)}."
        pre_rows.append(_row("Market hours", "fail", msg, gate=True))
    elif intraday and now < _at(now, FIRST_ENTRY):
        pre_state = "EARLY"
        msg = (f"The first minutes are noisy and the day cannot be judged yet - new ideas start at "
               f"{_hm(_at(now, FIRST_ENTRY))}.")
        pre_rows.append(_row("Market hours", "fail", msg, gate=True))
    elif intraday and now > _at(now, LAST_ENTRY[tf]):
        pre_state = "LATE"
        msg = f"Too late for a fresh {TF_NAME[tf]} trade (last entry {_hm(_at(now, LAST_ENTRY[tf]))}) - no time left to work."
        pre_rows.append(_row("Market hours", "fail", msg, gate=True))
    else:
        pre_rows.append(_row("Market hours", "pass", "Inside the safe entry window.", gate=True))
    if now_open:
        last_end = bar_end(df.index[-1], tf)
        lag = (now - last_end).total_seconds() / 60.0
        allowed = (INTERVAL_MIN.get(tf, 24 * 60) + LIMITS["stale_extra_min"]) if intraday else 24 * 60 * 4
        if intraday and last_end.normalize() < now.normalize() and now > _at(now, FIRST_ENTRY) + pd.Timedelta(minutes=15):
            pre_state = pre_state or "STALE"
            pre_rows.append(_row("Data freshness", "fail", "No candles from today yet - holiday, or Yahoo is lagging.", gate=True))
        elif intraday and lag > allowed:
            pre_state = pre_state or "STALE"
            pre_rows.append(_row("Data freshness", "fail",
                                 f"Latest completed candle ended {lag:.0f} min ago - the data feed is stale.", gate=True))
        else:
            pre_rows.append(_row("Data freshness", "pass",
                                 "Candles are current. Yahoo can lag up to ~15 min - confirm the live price in your broker.",
                                 gate=True))

    # market regime (the "unpredictable market" caution): a weak trend OR a zig-zag day, on the stock or on the Nifty
    sideways_own = own_reg["state"] == "SIDEWAYS"
    choppy_own = bool(own_sess and own_sess["state"] == "CHOPPY")
    mkt_state = mk.get("state") if mk.get("available") else None
    mkt_bad = bool(mkt_state and mkt_state["bad"] and not is_index)
    choppy_mkt = bool(mkt_bad and mkt_state["state"] == "CHOPPY")
    strong_own = own_reg["state"] in ("TRENDING_UP", "TRENDING_DOWN") and own_reg["adx"] >= 25
    if choppy_mkt:                                   # on a zig-zag Nifty day only an exceptionally clean stock gets through
        strong_own = bool(strong_own and own_reg["adx"] >= 30 and own_sess and own_sess["state"] == "TRENDING")
    avoid = sideways_own or choppy_own or (mkt_bad and not strong_own)
    if avoid:
        why = []
        if sideways_own:
            why.append(f"This instrument is moving sideways - {own_reg['note']}")
        if choppy_own:
            why.append(f"This instrument is zig-zagging today - {own_sess['note']}")
        if mkt_bad and not (sideways_own or choppy_own):
            why.append(f"The Nifty is {mkt_state['label'].lower()} today - " + (mkt_state["reasons"][0] if mkt_state["reasons"] else ""))
            why.append("Stock calls are paused while the Nifty is like this, unless the stock itself is in a strong, clean trend.")
        pre_rows.append(_row("Market regime", "fail", " ".join(why) + " Breakouts keep failing in this kind of market.", gate=True))
    else:
        pre_rows.append(_row("Market regime", "pass",
                             f"Not sideways: {own_reg['note']}"
                             + (f" Today: {own_sess['note']}" if own_sess and own_sess["state"] not in ("EARLY", "UNKNOWN") else "")
                             + (f" Nifty: {mkt_state['label']}." if mkt_state else ""), gate=True))
    if block_reason:
        pre_rows.append(_row("Existing calls", "fail", block_reason, gate=True))

    res["next_check"] = _next_check(tf, df, now)
    nxt = res["next_check"]
    nxt_txt = f" Next check: {_hm(nxt)} (when the next candle closes)." if nxt is not None else ""

    # ---- early exits -------------------------------------------------------
    if pre_state == "CLOSED":
        res.update(action="CLOSED", headline="MARKET CLOSED", when=pre_rows[0]["note"], scorecard=pre_rows)
        res["blockers"].append(pre_rows[0]["note"])
        return res
    if pre_state in ("EARLY", "LATE", "STALE"):
        label = {"EARLY": "WAIT", "LATE": "NO NEW TRADES", "STALE": "DATA NOT FRESH"}[pre_state]
        res.update(action="WAIT" if pre_state == "EARLY" else "NO_TRADE", headline=label,
                   when=next(r["note"] for r in pre_rows if r["status"] == "fail") + (nxt_txt if pre_state == "EARLY" else ""),
                   scorecard=pre_rows)
        res["blockers"].append(res["when"])
        return res
    if avoid:
        res.update(action="AVOID", headline="AVOID TRADING", when=AVOID_TEXT + ".", scorecard=pre_rows)
        res["blockers"] = [r["note"] for r in pre_rows if r["status"] == "fail"]
        res["warnings"].append(nxt_txt.strip())
        return res

    # ---- candidates ---------------------------------------------------------
    ema20 = float(E.ema(df["Close"], 20).iloc[-1])
    ctx = {"lv": lv, "live": live, "atr": atr, "tf": tf, "ema20": ema20, "htf": htf, "market": mk,
           "is_index": is_index, "eng_bias": eng_bias, "eng_label": eng_label, "vol_regime": vol_regime,
           "vol_scale": vol_scale, "capital": capital, "risk_pct": risk_pct, "vsa": DS.vsa(df),
           "own_day": own_day, "mkt_day": (mk.get("day") if mk.get("available") else None)}
    assessed = []
    for s in lv["setups"]:
        if s["kind"] in ("breakout", "breakdown"):          # unconfirmed: only worth a "wait for the close" note
            continue
        try:
            assessed.append(_assess(s, ctx))
        except Exception as exc:                            # one bad candidate must never break the page
            res["warnings"].append(f"Skipped a candidate ({exc}).")
    issuable = [a for a in assessed if a["mode"] and not a["blockers"] and a["score"] >= min_score]
    issuable.sort(key=lambda a: (a["mode"] == "market", a["score"]), reverse=True)

    if issuable and not block_reason:
        a = issuable[0]
        return _issue(res, a, ctx, pre_rows, nxt_txt)

    # ---- nothing issuable: explain the best near-miss -----------------------
    res["scorecard"] = pre_rows
    near = [a for a in assessed if a["mode"]] or assessed
    near.sort(key=lambda a: (a["mode"] is not None, a["score"]), reverse=True)
    pending_break = [s for s in lv["setups"] if s["kind"] in ("breakout", "breakdown")]
    if block_reason:
        res.update(action="NO_TRADE", headline="ON HOLD", when=block_reason)
        res["blockers"].append(block_reason)
        return res
    if near:
        best = near[0]
        res["scorecard"] = pre_rows + best["rows"]
        res["score"] = best["score"]
        res["grade"] = _grade(best["score"])
        sw = _side_words(best["s"]["side"])
        res["blockers"] = list(best["blockers"])
        res["warnings"] += best["warns"]
        res["positives"] = best["goods"]
        if best["blockers"]:
            res.update(action="NO_TRADE", headline="NO TRADE",
                       when=f"Best idea ({sw['word'].lower()}, {best['s']['label'].lower()}) fails a safety check: "
                            + best["blockers"][0] + nxt_txt)
        elif best["mode"] is None:
            res.update(action="WAIT", headline="WAIT",
                       when=f"Watching the {sw['word'].lower()}: {best['wait_note'] or best['s']['status']}" + nxt_txt,
                       watch=best["wait_note"])
        else:
            res.update(action="NO_TRADE", headline="NO TRADE",
                       when=f"Setup found but the overall score is {best['score']:.0f}/100 - need {min_score:.0f}+." + nxt_txt)
        return res
    txt = "No strong level is close enough to price for a good trade."
    if pending_break:
        b = pending_break[0]
        txt = (f"No trade yet. A {'breakout above' if b['side'] == 'long' else 'breakdown below'} {b['entry']:.2f} "
               "would need a candle to CLOSE beyond it, on volume.")
    res.update(action="WAIT", headline="WAIT", when=txt + nxt_txt)
    res["blockers"].append(txt)
    return res


def _issue(res: dict, a: dict, ctx: dict, pre_rows: List[dict], nxt_txt: str) -> dict:
    """Turn the winning candidate into a plan (the thing journal.py freezes)."""
    s, tf, now, live, atr = a["s"], ctx["tf"], res["now"], ctx["live"], ctx["atr"]
    sw = _side_words(s["side"])
    score = a["score"]
    grade = _grade(score)
    size = a["size"]
    entry, stop, t1, t2 = a["entry"], a["stop"], a["t1"], a["t2"]
    market = a["mode"] == "market"
    skip_px = _tick(entry + (1 if s["side"] == "long" else -1) * LIMITS["live_tol_atr"] * atr,
                    "up" if s["side"] == "long" else "down")
    if market:
        window_end = min(now + pd.Timedelta(minutes=2 * INTERVAL_MIN.get(tf, 1440)), _at(now, (15, 0))) \
            if tf in INTRADAY else _at(now, CLOSE_T)
        expires = window_end
        action = "ENTER_NOW"
        headline = f"{sw['word']} - ENTER NOW"
        when = (f"{sw['side']} now near {entry:,.2f}. Skip it if your broker already shows {skip_px:,.2f} or worse "
                f"(price has run away). Enter within the next {2 * INTERVAL_MIN[tf]} minutes." if tf in INTRADAY else
                f"{sw['side']} today near {entry:,.2f}. Skip it if price is already beyond {skip_px:,.2f}.")
        entry_mode = "market"
    else:
        expires = _pending_expiry(tf, now)
        action = "PLACE_LIMIT"
        headline = f"{sw['word']} - PLACE A LIMIT ORDER"
        when = (f"Do not buy at the current price. Place a {sw['verb']} LIMIT order at {entry:,.2f}; it is valid until "
                f"{_hm(expires)}. If price reaches {t1:,.2f} without touching {entry:,.2f}, cancel it."
                if s["side"] == "long" else
                f"Do not sell at the current price. Place a {sw['verb']} LIMIT order at {entry:,.2f}; it is valid until "
                f"{_hm(expires)}. If price falls to {t1:,.2f} without touching {entry:,.2f}, cancel it.")
        entry_mode = "limit"
    when += nxt_txt
    fno = fno_plan(res["symbol"], s["side"], entry, stop, t1, t2, tf, ctx["capital"], ctx["risk_pct"])
    plan = {
        "symbol": res["symbol"], "tf": tf, "side": s["side"], "side_text": sw["side"], "kind": s["kind"],
        "label": s["label"], "entry_mode": entry_mode, "entry": entry, "stop": stop, "t1": t1, "t2": t2,
        "rr_t1": round(a["rr1"], 2), "rr_t2": round(a["rr2"], 2), "risk_per_share": round(a["risk"], 2),
        "qty": int(size["qty"]), "risk_amount": round(float(size["risk_amount"]), 2),
        "capital_used": round(float(size["value"]), 2), "atr": round(float(atr), 4), "score": round(score, 1),
        "grade": grade, "issued_price": live, "anchor_time": res["asof"], "expires_at": expires,
        "trigger_text": when, "stop_reason": s["stop_reason"], "t1_reason": s["t1_reason"], "t2_reason": s["t2_reason"],
        "skip_beyond": skip_px, "zone_low": s["zone_low"], "zone_high": s["zone_high"],
        "scorecard": [{k: r[k] for k in ("aspect", "status", "note", "pts", "max")} for r in pre_rows + a["rows"]],
        "fno": fno,
    }
    res.update(action=action, headline=headline, side=s["side"], side_text=sw["side"], when=when, plan=plan,
               score=score, grade=grade, scorecard=pre_rows + a["rows"], blockers=[], warnings=a["warns"],
               positives=a["goods"], fno=fno)
    return res
