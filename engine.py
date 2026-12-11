"""
engine.py - TrendLens analysis engine (Upgraded with S/R, Volume Price Action & Smart Plan).

Pure pandas / numpy. No network, no Streamlit. Everything here can be tested
on any OHLCV DataFrame (columns: Open, High, Low, Close, Volume).

It covers 12 analysis modules + S/R + Volume Price Action + Smart Trade Plan + BTST scorer:

  1  Market Bias                    -> market_bias()
  2  Confidence (confluence) score  -> confidence_module()
  3  Market Verdict (bottom line)   -> verdict_module()
  4  Trend Strength Matrix          -> mtf_module()["matrix"]
  5  Momentum Expansion Tracker     -> momentum_module()
  6  Market Phase                   -> phase_module()
  7  Volatility & Risk Regime       -> volatility_module()
  8  Market Structure Integrity     -> structure_module()
  9  Supply / Demand Zones          -> zone_module()
 10  Multi-Timeframe Alignment      -> mtf_module()
 11  Liquidity Participation        -> liquidity_module()
 12  Strategic Market Context       -> context_module()
  +  Clustered Support/Resistance   -> sr_levels_module()
  +  Volume + Price Action Signals  -> price_action_volume_module()
  +  S/R-based Smart Trade Plan     -> smart_trade_plan()

IMPORTANT: every score here is a rule-based heuristic. "Confidence" is a
confluence score (how many signals agree), NOT a statistical probability.
Use btst_backtest() to see how the BTST rule actually behaved historically.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

OHLCV = ["Open", "High", "Low", "Close", "Volume"]
TF_ORDER = ["15m", "1h", "1d", "1wk"]
TF_WEIGHT = {"15m": 1.0, "1h": 2.0, "1d": 3.0, "1wk": 4.0}
MIN_BARS = 90
BTST_WARMUP = 60


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def sgn(x: float, dead: float = 0.0) -> int:
    if x > dead:
        return 1
    if x < -dead:
        return -1
    return 0


def fnum(x) -> float:
    """Safe float (NaN on failure)."""
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def isnum(x) -> bool:
    return isinstance(x, (int, float, np.floating)) and math.isfinite(float(x))


def dir_label(score: float) -> str:
    if score >= 60:
        return "Strong Bullish"
    if score >= 25:
        return "Bullish"
    if score > -25:
        return "Neutral"
    if score > -60:
        return "Bearish"
    return "Strong Bearish"


def adx_strength(a: float) -> str:
    if not isnum(a):
        return "n/a"
    if a < 15:
        return "No trend"
    if a < 20:
        return "Weak"
    if a < 25:
        return "Developing"
    if a < 40:
        return "Strong"
    return "Very strong"


# --------------------------------------------------------------------------
# data cleaning
# --------------------------------------------------------------------------
def clean_ohlcv(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Return a tidy OHLCV frame: float columns, sorted, no dupes, tz-naive."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=OHLCV, dtype=float)
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        lv0 = set(out.columns.get_level_values(0))
        level = 0 if (set(OHLCV) & lv0) else -1
        out.columns = out.columns.get_level_values(level)
    keep = [c for c in OHLCV if c in out.columns]
    out = out[keep].copy()
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    for c in OHLCV:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out["Volume"] = out["Volume"].fillna(0.0)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    return out[OHLCV]


def has_volume(df: pd.DataFrame) -> bool:
    return len(df) > 0 and float((df["Volume"] > 0).mean()) > 0.8


# --------------------------------------------------------------------------
# indicators
# --------------------------------------------------------------------------
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    """Wilder smoothing."""
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0.0)
    dn = (-d).clip(lower=0.0)
    ru, rd = rma(up, n), rma(dn, n)
    rs = ru / rd.where(rd != 0)
    out = 100.0 - 100.0 / (1.0 + rs)
    out = out.where(rd != 0, 100.0)
    out = out.where(~((rd == 0) & (ru == 0)), 50.0)
    return out


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["Close"].shift(1)
    return pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()],
        axis=1,
    ).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return rma(true_range(df), n)


def adx(df: pd.DataFrame, n: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    trs = rma(true_range(df), n)
    pdi = 100.0 * rma(plus_dm, n) / trs.where(trs != 0)
    mdi = 100.0 * rma(minus_dm, n) / trs.where(trs != 0)
    denom = (pdi + mdi).where((pdi + mdi) != 0)
    dx = 100.0 * (pdi - mdi).abs() / denom
    return rma(dx, n), pdi, mdi


def macd(close: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9):
    line = ema(close, fast) - ema(close, slow)
    signal = ema(line, sig)
    return line, signal, line - signal


def bb_width(close: pd.Series, n: int = 20) -> pd.Series:
    m = close.rolling(n).mean()
    sd = close.rolling(n).std(ddof=0)
    return 4.0 * sd / m


def pct_rank(s: pd.Series, window: int = 250) -> float:
    """Percentile (0-100) of the latest value inside the last `window` values."""
    s = s.dropna()
    if len(s) < 20:
        return float("nan")
    w = s.iloc[-window:]
    return float((w <= w.iloc[-1]).mean() * 100.0)


def _ema_lengths(n_bars: int) -> Optional[Tuple[int, int, int]]:
    if n_bars >= 250:
        return (20, 50, 200)
    if n_bars >= MIN_BARS:
        return (10, 21, 50)
    return None


# --------------------------------------------------------------------------
# swings
# --------------------------------------------------------------------------
def swing_points(df: pd.DataFrame, k: int = 3):
    """
    Confirmed pivot highs / lows (a pivot needs k bars on each side, so the
    newest k bars can never be a pivot - no look-ahead).
    Returns (highs, lows): lists of (timestamp, price), oldest first.
    """
    n = len(df)
    highs: List[Tuple[pd.Timestamp, float]] = []
    lows: List[Tuple[pd.Timestamp, float]] = []
    if n < 2 * k + 1:
        return highs, lows
    hi = df["High"].to_numpy(dtype=float)
    lo = df["Low"].to_numpy(dtype=float)
    for i in range(k, n - k):
        if hi[i] > hi[i - k:i].max() and hi[i] >= hi[i + 1:i + k + 1].max():
            highs.append((df.index[i], float(hi[i])))
        if lo[i] < lo[i - k:i].min() and lo[i] <= lo[i + 1:i + k + 1].min():
            lows.append((df.index[i], float(lo[i])))
    return highs, lows


# --------------------------------------------------------------------------
# module: trend + momentum (building blocks)
# --------------------------------------------------------------------------
def trend_component(df: pd.DataFrame) -> dict:
    """Trend direction, -100..100, from the EMA stack and slope."""
    L = _ema_lengths(len(df))
    if L is None:
        return {"score": 0.0, "label": "Insufficient data", "stack": "n/a", "lengths": None}
    c = df["Close"]
    ef, em, es = ema(c, L[0]), ema(c, L[1]), ema(c, L[2])
    px, vf, vm, vs = float(c.iloc[-1]), float(ef.iloc[-1]), float(em.iloc[-1]), float(es.iloc[-1])
    checks = [
        (px > vf, 1.0),
        (px > vm, 1.5),
        (px > vs, 1.5),
        (vf > vm, 1.0),
        (vm > vs, 1.5),
        (vm > float(em.iloc[-6]), 1.0),
    ]
    pts = sum(w if cond else -w for cond, w in checks)
    tot = sum(w for _, w in checks)
    score = 100.0 * pts / tot
    if px > vf > vm > vs:
        stack = f"Price > EMA{L[0]} > EMA{L[1]} > EMA{L[2]}"
    elif px < vf < vm < vs:
        stack = f"Price < EMA{L[0]} < EMA{L[1]} < EMA{L[2]}"
    else:
        stack = "Mixed EMA stack"
    return {
        "score": score,
        "label": dir_label(score),
        "stack": stack,
        "lengths": L,
        "ema_fast": vf,
        "ema_mid": vm,
        "ema_slow": vs,
    }


def momentum_module(df: pd.DataFrame, swings=None) -> dict:
    """Module 5 - Momentum Expansion Tracker (market pulse)."""
    c = df["Close"]
    r = rsi(c, 14)
    _, _, hist = macd(c)
    a = atr(df, 14)
    atr_now = fnum(a.iloc[-1])
    r_now = fnum(r.iloc[-1])
    if not isnum(atr_now) or atr_now <= 0 or not isnum(r_now):
        return {"score": 0.0, "label": "Insufficient data", "rsi": r_now, "summary": "Not enough data.",
                "macd_hist": float("nan"), "accel": 0.0, "range_expansion": float("nan"), "divergence": None}
    h_now, h_prev = float(hist.iloc[-1]), float(hist.iloc[-4])
    unit = 0.25 * atr_now
    rsi_part = clip((r_now - 50.0) / 25.0, -1.0, 1.0)
    macd_part = clip(h_now / unit, -1.0, 1.0)
    accel = clip((h_now - h_prev) / unit, -1.0, 1.0)
    score = 100.0 * (0.40 * rsi_part + 0.35 * macd_part + 0.25 * accel)

    tr = true_range(df)
    t5, t20 = fnum(tr.rolling(5).mean().iloc[-1]), fnum(tr.rolling(20).mean().iloc[-1])
    rng_exp = t5 / t20 if isnum(t5) and isnum(t20) and t20 > 0 else float("nan")
    if isnum(rng_exp) and rng_exp > 1.2 and sgn(score, 10) != 0:
        score *= 1.15
    score = clip(score, -100.0, 100.0)

    if score >= 40:
        label = "Expanding bullish" if accel > 0 else "Bullish but fading"
    elif score <= -40:
        label = "Expanding bearish" if accel < 0 else "Bearish but fading"
    elif score >= 15:
        label = "Mild bullish pulse"
    elif score <= -15:
        label = "Mild bearish pulse"
    else:
        label = "Flat / building"

    divergence = None
    if swings is not None:
        highs, lows = swings
        lookback = df.index[-min(40, len(df))]
        if len(highs) >= 2 and highs[-1][0] >= lookback:
            (t1, p1), (t2, p2) = highs[-2], highs[-1]
            if p2 > p1 and fnum(r.get(t2)) < fnum(r.get(t1)) - 2:
                divergence = "Bearish RSI divergence (higher high, weaker RSI)"
        if divergence is None and len(lows) >= 2 and lows[-1][0] >= lookback:
            (t1, p1), (t2, p2) = lows[-2], lows[-1]
            if p2 < p1 and fnum(r.get(t2)) > fnum(r.get(t1)) + 2:
                divergence = "Bullish RSI divergence (lower low, stronger RSI)"

    parts = [f"RSI {r_now:.0f}", f"MACD hist {'rising' if accel > 0 else 'falling'}"]
    if isnum(rng_exp):
        parts.append("range expanding" if rng_exp > 1.2 else "range contracting" if rng_exp < 0.8 else "range normal")
    summary = f"{label}. " + ", ".join(parts) + "." + (f" {divergence}." if divergence else "")
    return {
        "score": score,
        "label": label,
        "rsi": r_now,
        "macd_hist": h_now,
        "accel": accel,
        "range_expansion": rng_exp,
        "divergence": divergence,
        "summary": summary,
    }


# --------------------------------------------------------------------------
# module 8 - structure
# --------------------------------------------------------------------------
def structure_module(df: pd.DataFrame, swings) -> dict:
    highs, lows = swings
    px = float(df["Close"].iloc[-1])
    if len(highs) < 2 or len(lows) < 2:
        return {"score": 0.0, "label": "Not enough swings", "status": "Unknown", "event": None,
                "last_swing_high": highs[-1][1] if highs else float("nan"),
                "last_swing_low": lows[-1][1] if lows else float("nan"),
                "summary": "Not enough swing points to judge structure."}
    (_, ph), (_, lh) = highs[-2], highs[-1]
    (_, pl), (_, ll) = lows[-2], lows[-1]
    hh, hl = lh > ph, ll > pl
    event = None
    if hh and hl:
        kind, score = "Uptrend (higher highs, higher lows)", 60.0
        if px > lh:
            event, score = "Bullish BOS - price above last swing high", 80.0
        elif px < ll:
            event, score = "Bearish CHoCH - uptrend structure broken", -50.0
    elif (not hh) and (not hl):
        kind, score = "Downtrend (lower highs, lower lows)", -60.0
        if px < ll:
            event, score = "Bearish BOS - price below last swing low", -80.0
        elif px > lh:
            event, score = "Bullish CHoCH - downtrend structure broken", 50.0
    elif hh and not hl:
        kind, score = "Expanding range (higher highs, lower lows)", 0.0
        if px > lh:
            event, score = "Breakout above range", 35.0
        elif px < ll:
            event, score = "Breakdown below range", -35.0
    else:
        kind, score = "Contracting range (lower highs, higher lows)", 0.0
        if px > lh:
            event, score = "Breakout above range", 40.0
        elif px < ll:
            event, score = "Breakdown below range", -40.0

    if event and "CHoCH" in event:
        status = "Broken"
    elif score >= 50 or score <= -50:
        status = "Intact"
    else:
        status = "Transitional"
    summary = f"{kind}. " + (event + "." if event else "No structure break.")
    return {
        "score": score, "label": kind, "status": status, "event": event,
        "last_swing_high": lh, "last_swing_low": ll,
        "prev_swing_high": ph, "prev_swing_low": pl,
        "summary": summary,
    }


# --------------------------------------------------------------------------
# module 7 - volatility
# --------------------------------------------------------------------------
def volatility_module(df: pd.DataFrame) -> dict:
    c = df["Close"]
    a = atr(df, 14)
    atr_now = fnum(a.iloc[-1])
    px = float(c.iloc[-1])
    atr_pct = atr_now / px * 100.0 if px else float("nan")
    atr_p = pct_rank(a / c * 100.0, 250)
    bwp = pct_rank(bb_width(c), 250)
    if not isnum(atr_p):
        regime = "Normal"
    elif atr_p < 20:
        regime = "Low"
    elif atr_p < 70:
        regime = "Normal"
    elif atr_p < 90:
        regime = "High"
    else:
        regime = "Extreme"
    squeeze = isnum(bwp) and bwp <= 15
    scale = {"Low": 1.0, "Normal": 1.0, "High": 0.6, "Extreme": 0.4}[regime]
    a_prev = fnum(a.iloc[-6]) if len(a) > 6 else float("nan")
    trend = "expanding" if isnum(a_prev) and atr_now > a_prev * 1.1 else "contracting" if isnum(a_prev) and atr_now < a_prev * 0.9 else "stable"
    guide = {
        "Low": "Quiet market. Breakouts can follow; stops can be tighter.",
        "Normal": "Normal conditions. Standard size and stops.",
        "High": "Choppy / fast market. Cut size to about 60% and keep stops wider.",
        "Extreme": "Very volatile. Cut size to about 40% or stay out.",
    }[regime]
    if squeeze:
        guide += " Bollinger squeeze - a big move may be loading (direction unknown)."
    return {
        "regime": regime, "atr": atr_now, "atr_pct": atr_pct, "atr_percentile": atr_p,
        "bandwidth_percentile": bwp, "squeeze": squeeze, "risk_scale": scale, "atr_trend": trend,
        "stop_distance_1_5atr": 1.5 * atr_now,
        "summary": f"{regime} volatility (ATR {atr_pct:.2f}% of price, {trend}). {guide}",
    }


# --------------------------------------------------------------------------
# module 11 - liquidity
# --------------------------------------------------------------------------
def liquidity_module(df: pd.DataFrame, tf: str = "1d") -> dict:
    if not has_volume(df):
        return {"available": False, "score": 0.0, "participation": "n/a", "rvol": float("nan"),
                "summary": "No volume data for this symbol (normal for indices)."}
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    base = fnum(v.iloc[-21:-1].mean())
    rvol = float(v.iloc[-1]) / base if isnum(base) and base > 0 else float("nan")
    rng = (h - l).where((h - l) > 0)
    clv = (((c - l) - (h - c)) / rng).fillna(0.0)
    v10 = float(v.iloc[-10:].sum())
    flow = float((clv * v).iloc[-10:].sum() / v10) if v10 > 0 else 0.0
    chg = c.diff()
    up_v = float(v.iloc[-10:][chg.iloc[-10:] > 0].sum())
    dn_v = float(v.iloc[-10:][chg.iloc[-10:] < 0].sum())
    ud = up_v / dn_v if dn_v > 0 else float("nan")
    if not isnum(rvol):
        part = "n/a"
    elif rvol >= 1.8:
        part = "Very high"
    elif rvol >= 1.3:
        part = "High"
    elif rvol >= 0.8:
        part = "Normal"
    else:
        part = "Low"
    turnover = float((c * v).iloc[-20:].mean() / 1e7) if tf == "1d" else float("nan")
    score = clip(flow * 100.0, -100.0, 100.0)
    side = "net buying" if flow > 0.1 else "net selling" if flow < -0.1 else "balanced"
    s = f"Participation {part}"
    if isnum(rvol):
        s += f" (volume {rvol:.2f}x average)"
    s += f"; 10-bar money flow shows {side}."
    if isnum(turnover):
        s += f" Avg daily turnover about Rs {turnover:,.0f} Cr" + (" - thin, expect slippage." if turnover < 5 else ".")
    return {"available": True, "score": score, "participation": part, "rvol": rvol, "money_flow": flow,
            "up_down_volume": ud, "turnover_cr": turnover, "summary": s}


# --------------------------------------------------------------------------
# module 9 - supply / demand zones
# --------------------------------------------------------------------------
def _visits(inside: np.ndarray) -> int:
    if inside.size == 0:
        return 0
    edges = np.diff(inside.astype(int), prepend=0)
    return int((edges == 1).sum())


def zone_module(df: pd.DataFrame, lookback: int = 200) -> dict:
    d = df.tail(lookback)
    a = atr(df, 14).reindex(d.index).to_numpy(dtype=float)
    o, h, l, c = (d[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
    n = len(d)
    px = float(c[-1])
    atr_now = fnum(atr(df, 14).iloc[-1])
    zones: List[dict] = []
    for i in range(1, n):
        rng = h[i] - l[i]
        if rng <= 0 or not math.isfinite(a[i - 1]):
            continue
        body = abs(c[i] - o[i])
        if body < 0.6 * rng or rng < 1.5 * a[i - 1]:
            continue
        b = i - 1
        lo_z, hi_z = l[b], h[b]
        if hi_z - lo_z > 2.0 * a[i - 1] or hi_z <= lo_z:
            continue
        if c[i] > o[i]:
            kind = "demand"
            if (c[i + 1:] < lo_z).any():
                continue
            inside = (l[i + 1:] <= hi_z) & (h[i + 1:] >= lo_z)
        else:
            kind = "supply"
            if (c[i + 1:] > hi_z).any():
                continue
            inside = (h[i + 1:] >= lo_z) & (l[i + 1:] <= hi_z)
        zones.append({
            "kind": kind, "low": float(lo_z), "high": float(hi_z),
            "visits": _visits(inside), "age_bars": int(n - 1 - b), "time": d.index[b],
        })
    dem = [z for z in zones if z["kind"] == "demand" and z["low"] <= px * 1.002]
    sup = [z for z in zones if z["kind"] == "supply" and z["high"] >= px * 0.998]
    near_d = max(dem, key=lambda z: z["high"]) if dem else None
    near_s = min(sup, key=lambda z: z["low"]) if sup else None
    if near_d:
        near_d["dist_atr"] = max(0.0, (px - near_d["high"]) / atr_now) if atr_now > 0 else float("nan")
    if near_s:
        near_s["dist_atr"] = max(0.0, (near_s["low"] - px) / atr_now) if atr_now > 0 else float("nan")

    if near_d and near_s:
        dd, ds = max(near_d["dist_atr"], 0.05), max(near_s["dist_atr"], 0.05)
        score = 100.0 * (ds - dd) / (ds + dd)
    elif near_d:
        score = 30.0
    elif near_s:
        score = -30.0
    else:
        score = 0.0

    def desc(z, word):
        fresh = "fresh" if z["visits"] == 0 else f"tested {z['visits']}x"
        return f"{word} {z['low']:.2f}-{z['high']:.2f} ({fresh}, {z['dist_atr']:.1f} ATR away)"

    bits = []
    if near_d:
        bits.append(desc(near_d, "Demand"))
    if near_s:
        bits.append(desc(near_s, "Supply"))
    summary = "; ".join(bits) if bits else "No clean unmitigated zones nearby."
    chart = sorted(zones, key=lambda z: abs((z["low"] + z["high"]) / 2 - px))[:6]
    return {"score": score, "nearest_demand": near_d, "nearest_supply": near_s, "zones": chart,
            "summary": summary}


# --------------------------------------------------------------------------
# module 6 - phase
# --------------------------------------------------------------------------
def phase_module(df: pd.DataFrame) -> dict:
    L = _ema_lengths(len(df))
    if L is None:
        return {"phase": "Unknown", "sub": "", "score": 0.0, "summary": "Not enough data."}
    c = df["Close"]
    ef, em, es = ema(c, L[0]), ema(c, L[1]), ema(c, L[2])
    ax, _, _ = adx(df)
    adx_now = fnum(ax.iloc[-1])
    a = fnum(atr(df).iloc[-1])
    px, vf, vm, vs = float(c.iloc[-1]), float(ef.iloc[-1]), float(em.iloc[-1]), float(es.iloc[-1])
    rng_hi, rng_lo = float(df["High"].tail(100).max()), float(df["Low"].tail(100).min())
    pos = (px - rng_lo) / (rng_hi - rng_lo) if rng_hi > rng_lo else 0.5
    slope = vm / float(em.iloc[-11]) - 1.0
    trending = isnum(adx_now) and adx_now >= 20

    if px > vm > vs and slope > 0 and trending:
        ext = (px - vf) / a if a > 0 else 0.0
        if px < vf:
            phase, sub, score = "Markup (uptrend)", "pullback to fast EMA", 55.0
        elif ext > 2.5:
            phase, sub, score = "Markup (uptrend)", "extended - prone to pullback", 40.0
        else:
            phase, sub, score = "Markup (uptrend)", "healthy trend", 70.0
    elif px < vm < vs and slope < 0 and trending:
        ext = (vf - px) / a if a > 0 else 0.0
        if px > vf:
            phase, sub, score = "Markdown (downtrend)", "bounce into fast EMA", -55.0
        elif ext > 2.5:
            phase, sub, score = "Markdown (downtrend)", "extended - prone to bounce", -40.0
        else:
            phase, sub, score = "Markdown (downtrend)", "healthy downtrend", -70.0
    elif not trending:
        if vm < vs and pos < 0.5:
            phase, sub, score = "Accumulation (basing)", "low ADX near the lower half of the range", 20.0
        elif vm > vs and pos > 0.5:
            phase, sub, score = "Distribution (topping)", "low ADX near the upper half of the range", -20.0
        else:
            phase, sub, score = "Consolidation (range)", "no directional trend", 0.0
    else:
        if px > vs and vm < vs:
            phase, sub, score = "Transition", "early recovery - price reclaimed the slow EMA", 25.0
        elif px < vs and vm > vs:
            phase, sub, score = "Transition", "early weakness - price lost the slow EMA", -25.0
        else:
            phase, sub, score = "Transition", "mixed signals", 10.0 * sgn(px - vm)
    return {"phase": phase, "sub": sub, "score": score, "adx": adx_now, "range_position": pos,
            "summary": f"{phase} - {sub}. ADX {adx_now:.0f}; price sits at {pos * 100:.0f}% of its 100-bar range."}


# --------------------------------------------------------------------------
# modules 4 and 10 - multi timeframe
# --------------------------------------------------------------------------
def tf_snapshot(df: pd.DataFrame) -> Optional[dict]:
    if df is None or len(df) < MIN_BARS:
        return None
    tr = trend_component(df)
    mom = momentum_module(df)
    ax, pdi, mdi = adx(df)
    adx_now, p, m = fnum(ax.iloc[-1]), fnum(pdi.iloc[-1]), fnum(mdi.iloc[-1])
    bias = 0.6 * tr["score"] + 0.4 * mom["score"]
    return {"bias": bias, "direction": dir_label(bias), "trend": tr, "momentum": mom,
            "adx": adx_now, "plus_di": p, "minus_di": m, "strength": adx_strength(adx_now),
            "rsi": mom["rsi"], "stack": tr["stack"], "bars": len(df)}


def mtf_module(frames: Dict[str, pd.DataFrame]) -> dict:
    rows, biases, weights = [], [], []
    for tf in TF_ORDER:
        snap = tf_snapshot(frames.get(tf))
        if snap is None:
            continue
        rows.append({
            "Timeframe": tf, "Direction": snap["direction"], "Bias": round(snap["bias"], 0),
            "ADX": round(snap["adx"], 1), "+DI": round(snap["plus_di"], 1), "-DI": round(snap["minus_di"], 1),
            "Strength": snap["strength"], "RSI": round(snap["rsi"], 0), "EMA stack": snap["stack"],
        })
        biases.append(snap["bias"])
        weights.append(TF_WEIGHT[tf])
    matrix = pd.DataFrame(rows)
    if not rows:
        return {"matrix": matrix, "score": 0.0, "alignment_pct": float("nan"), "label": "No data",
                "summary": "No timeframe has enough data.", "n_frames": 0}
    w = np.array(weights)
    b = np.array(biases)
    avg = float((w * b).sum() / w.sum())
    if len(rows) == 1:
        return {"matrix": matrix, "score": avg, "alignment_pct": float("nan"), "label": "Single timeframe",
                "summary": "Only one timeframe loaded, so alignment cannot be measured.", "n_frames": 1}
    d = sgn(avg, 5)
    credit = []
    for bi in b:
        if abs(bi) < 15:
            credit.append(0.5)
        elif d != 0 and sgn(bi) == d:
            credit.append(1.0)
        else:
            credit.append(0.0)
    align = float((w * np.array(credit)).sum() / w.sum() * 100.0)
    side = "bullish" if d > 0 else "bearish" if d < 0 else "neutral"
    if align >= 90 and abs(avg) >= 30:
        label = f"Fully aligned {side}"
    elif align >= 70:
        label = f"Mostly aligned {side}"
    else:
        label = "Conflicting - timeframes disagree"
    return {"matrix": matrix, "score": avg, "alignment_pct": align, "label": label, "n_frames": len(rows),
            "summary": f"{label} ({align:.0f}% of weight agrees). Weighted bias {avg:+.0f}."}


# --------------------------------------------------------------------------
# module 12 - context
# --------------------------------------------------------------------------
def context_module(daily: Optional[pd.DataFrame], bench: Optional[pd.DataFrame] = None) -> dict:
    if daily is None or len(daily) < 60:
        return {"available": False, "lines": ["Daily history too short for context."], "summary": "n/a"}
    c = daily["Close"]
    px = float(c.iloc[-1])
    hi52, lo52 = float(daily["High"].tail(252).max()), float(daily["Low"].tail(252).min())
    from_hi = (px / hi52 - 1.0) * 100.0
    from_lo = (px / lo52 - 1.0) * 100.0

    def ret(n):
        return (px / float(c.iloc[-n - 1]) - 1.0) * 100.0 if len(c) > n else float("nan")

    r1, r3, r6 = ret(21), ret(63), ret(126)
    lines = [f"{from_hi:+.1f}% from the 52-week high, {from_lo:+.1f}% above the 52-week low."]
    lines.append(f"Returns: 1M {r1:+.1f}%, 3M {r3:+.1f}%" + (f", 6M {r6:+.1f}%." if isnum(r6) else "."))
    if len(daily) >= 201:
        e200 = float(ema(c, 200).iloc[-1])
        lines.append(f"Price is {(px / e200 - 1) * 100:+.1f}% versus the 200-day EMA.")
    if len(daily) >= 2:
        lines.append(f"Previous day range: low {float(daily['Low'].iloc[-2]):.2f}, high {float(daily['High'].iloc[-2]):.2f}.")
    rs = float("nan")
    if bench is not None and len(bench) > 64:
        bc = bench["Close"]
        rs = r3 - ((float(bc.iloc[-1]) / float(bc.iloc[-64]) - 1.0) * 100.0)
        lines.append(f"Relative strength vs Nifty (3M): {rs:+.1f} percentage points "
                     + ("(outperforming)." if rs > 0 else "(underperforming)."))
    if from_hi > -3:
        tag = "Near 52-week high (strength)"
    elif from_hi < -25:
        tag = "Deep below 52-week high (weak)"
    else:
        tag = "Mid-range"
    return {"available": True, "tag": tag, "from_52w_high": from_hi, "from_52w_low": from_lo,
            "ret_1m": r1, "ret_3m": r3, "ret_6m": r6, "rel_strength_3m": rs, "lines": lines,
            "summary": tag + ". " + " ".join(lines[:2])}


# --------------------------------------------------------------------------
# modules 1-3 - bias, confidence, verdict
# --------------------------------------------------------------------------
def market_bias(trend: dict, mom: dict, struct: dict) -> dict:
    score = 0.45 * trend["score"] + 0.30 * mom["score"] + 0.25 * struct["score"]
    return {"score": score, "label": dir_label(score),
            "parts": {"Trend": trend["score"], "Momentum": mom["score"], "Structure": struct["score"]},
            "summary": f"{dir_label(score)} ({score:+.0f}/100). Trend {trend['score']:+.0f}, "
                       f"momentum {mom['score']:+.0f}, structure {struct['score']:+.0f}."}


def confidence_module(bias: dict, tr: dict, mom: dict, struct: dict, mtf: dict, phase: dict,
                      liq: dict, vol: dict, zones: dict, adx_dir: float, adx_val: float,
                      px: float, atr_now: float, ema_fast: float) -> dict:
    B = bias["score"]
    d = sgn(B, 20)
    if d == 0:
        return {"score": 30.0, "label": "No clear edge", "agree": [], "conflict": [], "penalties": [],
                "summary": "Signals do not lean either way, so there is no directional edge."}
    adx_v = sgn(adx_dir) * clip((adx_val - 15.0) / 20.0, 0.0, 1.0) if isnum(adx_val) else 0.0
    comps = {
        "Trend": (tr["score"] / 100.0, 20),
        "Momentum": (mom["score"] / 100.0, 15),
        "Structure": (struct["score"] / 100.0, 15),
        "Phase": (phase["score"] / 100.0, 10),
        "Trend strength (ADX)": (adx_v, 10),
    }
    if mtf.get("n_frames", 0) >= 2:
        comps["Multi-timeframe"] = (mtf["score"] / 100.0, 20)
    if liq.get("available"):
        comps["Money flow"] = (liq["score"] / 100.0, 10)
    tw = sum(w for _, w in comps.values())
    base = sum(w * (v * d + 1.0) / 2.0 for v, w in comps.values()) / tw * 100.0
    agree = [k for k, (v, _) in comps.items() if v * d >= 0.25]
    conflict = [k for k, (v, _) in comps.items() if v * d <= -0.25]

    mult, pens = 1.0, []
    if vol["regime"] == "High":
        mult *= 0.9
        pens.append("High volatility regime (-10%)")
    elif vol["regime"] == "Extreme":
        mult *= 0.8
        pens.append("Extreme volatility regime (-20%)")
    if liq.get("available") and isnum(liq.get("rvol")) and liq["rvol"] < 0.8:
        mult *= 0.92
        pens.append("Low participation (-8%)")
    opp = zones.get("nearest_supply") if d > 0 else zones.get("nearest_demand")
    if opp and isnum(opp.get("dist_atr")) and opp["dist_atr"] <= 1.0:
        mult *= 0.9
        pens.append("Price is within 1 ATR of an opposing zone (-10%)")
    if atr_now > 0 and d * (px - ema_fast) / atr_now > 3.0:
        mult *= 0.9
        pens.append("Price is stretched more than 3 ATR from its fast EMA (-10%)")
    score = clip(base * mult, 5.0, 95.0)
    label = "Low" if score < 40 else "Moderate" if score < 60 else "High" if score < 75 else "Very high"
    side = "bullish" if d > 0 else "bearish"
    summary = f"{label} confluence for the {side} view ({score:.0f}/100). "
    summary += f"Agreeing: {', '.join(agree) or 'none'}. Conflicting: {', '.join(conflict) or 'none'}."
    return {"score": score, "label": label, "agree": agree, "conflict": conflict, "penalties": pens,
            "summary": summary}


def trade_plan(df: pd.DataFrame, side: str, swings, zones: dict, atr_now: float, ema_fast: float) -> dict:
    px = float(df["Close"].iloc[-1])
    highs, lows = swings
    if side == "long":
        cands = [p for _, p in lows if p < px]
        sw = cands[-1] if cands else float("nan")
        stop = sw - 0.25 * atr_now if isnum(sw) and (px - sw) <= 3.5 * atr_now else px - 2.0 * atr_now
        stop = min(stop, px - 0.75 * atr_now)
        risk = px - stop
        t1, t2 = px + 1.5 * risk, px + 2.5 * risk
        sup = zones.get("nearest_supply")
        note = (f"Nearest supply zone starts at {sup['low']:.2f} ({sup['dist_atr']:.1f} ATR away) - "
                "targets beyond it are less likely.") if sup else ""
        wait = (f"Price is {(px - ema_fast) / atr_now:.1f} ATR above its fast EMA ({ema_fast:.2f}); "
                "a pullback entry gives a better risk/reward.") if atr_now > 0 and (px - ema_fast) / atr_now > 2.0 else ""
    else:
        cands = [p for _, p in highs if p > px]
        sw = cands[-1] if cands else float("nan")
        stop = sw + 0.25 * atr_now if isnum(sw) and (sw - px) <= 3.5 * atr_now else px + 2.0 * atr_now
        stop = max(stop, px + 0.75 * atr_now)
        risk = stop - px
        t1, t2 = px - 1.5 * risk, px - 2.5 * risk
        dem = zones.get("nearest_demand")
        note = (f"Nearest demand zone ends at {dem['high']:.2f} ({dem['dist_atr']:.1f} ATR away) - "
                "targets beyond it are less likely.") if dem else ""
        wait = ""
    return {"side": side, "entry": px, "stop": stop, "t1": t1, "t2": t2, "risk_per_share": risk,
            "risk_pct": risk / px * 100.0, "rr_t1": 1.5, "rr_t2": 2.5, "note": note, "wait": wait,
            "invalidation": f"A close {'below' if side == 'long' else 'above'} {stop:.2f} invalidates the setup."}


def position_size(capital: float, risk_pct: float, entry: float, stop: float, scale: float = 1.0) -> dict:
    """Quantity so that hitting the stop loses about risk_pct of capital (scaled by volatility)."""
    per_share = abs(entry - stop)
    if per_share <= 0 or entry <= 0 or capital <= 0:
        return {"qty": 0, "risk_amount": 0.0, "value": 0.0, "capped": False}
    risk_amt = capital * risk_pct / 100.0 * scale
    qty = int(risk_amt // per_share)
    max_qty = int(capital // entry)
    capped = qty > max_qty
    qty = max(0, min(qty, max_qty))
    return {"qty": qty, "risk_amount": qty * per_share, "value": qty * entry, "capped": capped}


def verdict_module(bias: dict, conf: dict) -> dict:
    B, C = bias["score"], conf["score"]
    side = "BULLISH" if B > 0 else "BEARISH"
    if abs(B) < 20:
        stance, actionable = "NEUTRAL", False
        action = "No edge. Stay out or trade very small."
    elif abs(B) < 35 or C < 45:
        stance, actionable = f"LEAN {side}", False
        action = ("Lean only. Wait for a breakout / pullback that holds before acting." if B > 0
                  else "Lean only. Avoid new longs; wait for a clear breakdown or reversal.")
    else:
        stance, actionable = side, True
        action = ("Long setups preferred. Buy pullbacks or breakouts with a defined stop." if B > 0
                  else "Avoid longs. Weakness is likely to continue (shorting only via intraday / F&O).")
    return {"stance": stance, "actionable": actionable, "action": action, "bias": B, "confidence": C,
            "summary": f"{stance} - {action}"}


# --------------------------------------------------------------------------
# Support & Resistance (clustered pivots + volume weight)
# --------------------------------------------------------------------------
def sr_levels_module(df: pd.DataFrame, swings=None, lookback: int = 200) -> dict:
    d = df.tail(lookback)
    px = float(d["Close"].iloc[-1])
    atr_now = fnum(atr(df, 14).iloc[-1])
    tol = max(0.5 * atr_now, px * 0.005) if isnum(atr_now) and atr_now > 0 else px * 0.008

    if swings is None:
        swings = swing_points(d, k=3)
    highs, lows = swings

    vol_ma = d["Volume"].rolling(20).mean()
    raw_pts = []
    for ts, price in highs + lows:
        if ts in d.index:
            v = float(d.loc[ts, "Volume"])
            vm = fnum(vol_ma.loc[ts])
            rv = v / vm if isnum(vm) and vm > 0 else 1.0
            raw_pts.append((price, rv, ts))

    clusters: List[dict] = []
    for price, rv, ts in sorted(raw_pts, key=lambda x: x[0]):
        placed = False
        for cl in clusters:
            if abs(price - cl["level"]) <= tol:
                cl["prices"].append(price)
                cl["rvols"].append(rv)
                cl["level"] = float(np.mean(cl["prices"]))
                cl["touches"] += 1
                placed = True
                break
        if not placed:
            clusters.append({"level": float(price), "prices": [price], "rvols": [rv], "touches": 1})

    levels = []
    for cl in clusters:
        avg_rv = float(np.mean(cl["rvols"]))
        strength = round(cl["touches"] * (1.0 + 0.5 * min(avg_rv, 2.5)), 2)
        levels.append({
            "level": round(cl["level"], 2),
            "touches": cl["touches"],
            "avg_rvol": round(avg_rv, 2),
            "strength": strength,
            "dist_pct": round((cl["level"] / px - 1.0) * 100.0, 2),
        })

    supports = sorted([x for x in levels if x["level"] < px * 0.998], key=lambda x: px - x["level"])
    resistances = sorted([x for x in levels if x["level"] > px * 1.002], key=lambda x: x["level"] - px)

    return {
        "supports": supports[:3],
        "resistances": resistances[:3],
        "s1": supports[0] if supports else None,
        "s2": supports[1] if len(supports) > 1 else None,
        "r1": resistances[0] if resistances else None,
        "r2": resistances[1] if len(resistances) > 1 else None,
    }


# --------------------------------------------------------------------------
# Volume + Price Action Signal Detector
# --------------------------------------------------------------------------
def price_action_volume_module(df: pd.DataFrame, sr: dict) -> dict:
    o1, h1, l1, c1 = (float(df[k].iloc[-1]) for k in ("Open", "High", "Low", "Close"))
    o2, h2, l2, c2 = (float(df[k].iloc[-2]) for k in ("Open", "High", "Low", "Close"))
    a = fnum(atr(df, 14).iloc[-1])
    if not isnum(a) or a <= 0:
        a = max(h1 - l1, c1 * 0.01)
    rng = max(h1 - l1, 1e-9)
    body = abs(c1 - o1)
    upper_wick = h1 - max(o1, c1)
    lower_wick = min(o1, c1) - l1
    clv = (c1 - l1) / rng

    rvol = float("nan")
    if has_volume(df):
        base = fnum(df["Volume"].iloc[-21:-1].mean())
        rvol = float(df["Volume"].iloc[-1]) / base if isnum(base) and base > 0 else float("nan")
    vol_strong = isnum(rvol) and rvol >= 1.3
    vol_ok = (not isnum(rvol)) or rvol >= 1.0

    patterns = []
    signal = "WAIT"

    s1 = sr["s1"]["level"] if sr["s1"] else None
    r1 = sr["r1"]["level"] if sr["r1"] else None
    near_s1 = s1 is not None and abs(l1 - s1) <= 0.6 * a
    near_r1 = r1 is not None and abs(h1 - r1) <= 0.6 * a

    # Bullish Price Action + Volume
    if c1 > o1 and body / rng >= 0.55 and r1 is not None and c2 <= r1 < c1:
        patterns.append("Resistance Breakout" + (" + High Volume" if vol_strong else " (Low Volume)"))
        if vol_strong:
            signal = "BUY (Breakout)"
    if lower_wick >= 1.5 * max(body, rng * 0.1) and clv >= 0.6 and near_s1:
        patterns.append("Support Pin Bar / Hammer" + (" + Volume" if vol_ok else ""))
        if vol_ok and signal == "WAIT":
            signal = "BUY (Support Bounce)"
    if c2 < o2 and c1 > o1 and c1 >= o2 and o1 <= c2:
        patterns.append("Bullish Engulfing" + (" + Volume" if vol_ok else ""))
        if vol_ok and signal == "WAIT":
            signal = "BUY (Engulfing)"

    # Bearish Price Action + Volume
    if c1 < o1 and body / rng >= 0.55 and s1 is not None and c2 >= s1 > c1:
        patterns.append("Support Breakdown" + (" + High Volume" if vol_strong else " (Low Volume)"))
        if vol_strong:
            signal = "SELL (Breakdown)"
    if upper_wick >= 1.5 * max(body, rng * 0.1) and clv <= 0.4 and near_r1:
        patterns.append("Resistance Rejection / Shooting Star")
        if vol_ok and signal == "WAIT":
            signal = "SELL (Resistance Rejection)"
    if c2 > o2 and c1 < o1 and c1 <= o2 and o1 >= c2:
        patterns.append("Bearish Engulfing" + (" + Volume" if vol_ok else ""))
        if vol_ok and signal == "WAIT":
            signal = "SELL (Engulfing)"

    if not patterns:
        patterns.append("No clear candle trigger yet - wait near S1/R1")

    return {
        "signal": signal,
        "patterns": patterns,
        "rvol": rvol,
        "vol_confirmed": vol_strong,
        "candle_close_pos": round(clv * 100.0, 0),
    }


# --------------------------------------------------------------------------
# S/R & Price Action based Entry / Stop Loss / Target Plan
# --------------------------------------------------------------------------
def smart_trade_plan(df: pd.DataFrame, bias: dict, sr: dict, pa: dict, atr_now: float) -> dict:
    px = float(df["Close"].iloc[-1])
    if not isnum(atr_now) or atr_now <= 0:
        atr_now = px * 0.015
    s1 = sr["s1"]["level"] if sr["s1"] else px - 1.5 * atr_now
    s2 = sr["s2"]["level"] if sr["s2"] else s1 - 1.5 * atr_now
    r1 = sr["r1"]["level"] if sr["r1"] else px + 1.5 * atr_now
    r2 = sr["r2"]["level"] if sr["r2"] else r1 + 1.5 * atr_now

    sig = pa["signal"]
    if sig.startswith("BUY") or (sig == "WAIT" and bias["score"] >= 15):
        side = "LONG"
        if sig.startswith("BUY"):
            status = "ACTIVE"
            entry = px
            entry_note = f"Active {sig} near {px:.2f}"
        elif (px - s1) <= 0.8 * atr_now:
            status = "WATCH (Near Support)"
            entry = px
            entry_note = f"Near S1 ({s1:.2f}) - enter on bullish candle close with RVOL > 1.2"
        else:
            status = "WAIT (Trigger)"
            entry = round(r1 + 0.1 * atr_now, 2)
            entry_note = f"Wait for pullback to S1 ({s1:.2f}) OR volume breakout above R1 ({r1:.2f})"

        raw_stop = s1 - 0.3 * atr_now if entry > s1 else s2 - 0.3 * atr_now
        stop = max(raw_stop, entry - 2.2 * atr_now)
        stop = min(stop, entry - 0.6 * atr_now)
        risk = max(entry - stop, 0.01)

        t1 = r1 if (r1 - entry) >= 1.2 * risk else entry + 1.5 * risk
        t2 = r2 if (r2 - entry) >= 2.0 * risk else entry + 2.5 * risk
    else:
        side = "SHORT"
        if sig.startswith("SELL"):
            status = "ACTIVE"
            entry = px
            entry_note = f"Active {sig} near {px:.2f}"
        elif (r1 - px) <= 0.8 * atr_now:
            status = "WATCH (Near Resistance)"
            entry = px
            entry_note = f"Near R1 ({r1:.2f}) - short on bearish rejection with RVOL > 1.2"
        else:
            status = "WAIT (Trigger)"
            entry = round(s1 - 0.1 * atr_now, 2)
            entry_note = f"Wait for bounce to R1 ({r1:.2f}) OR volume breakdown below S1 ({s1:.2f})"

        raw_stop = r1 + 0.3 * atr_now if entry < r1 else r2 + 0.3 * atr_now
        stop = min(raw_stop, entry + 2.2 * atr_now)
        stop = max(stop, entry + 0.6 * atr_now)
        risk = max(stop - entry, 0.01)

        t1 = s1 if (entry - s1) >= 1.2 * risk else entry - 1.5 * risk
        t2 = s2 if (entry - s2) >= 2.0 * risk else entry - 2.5 * risk

    return {
        "side": side,
        "status": status,
        "entry": round(entry, 2),
        "stop": round(stop, 2),
        "t1": round(t1, 2),
        "t2": round(t2, 2),
        "risk_pct": round(risk / entry * 100.0, 2),
        "rr_t1": round(abs(t1 - entry) / risk, 2),
        "rr_t2": round(abs(t2 - entry) / risk, 2),
        "entry_note": entry_note,
    }


# --------------------------------------------------------------------------
# full analysis
# --------------------------------------------------------------------------
def analyze(frames: Dict[str, pd.DataFrame], primary: str = "1d",
            bench: Optional[pd.DataFrame] = None) -> dict:
    df = frames.get(primary)
    n = 0 if df is None else len(df)
    if df is None or n < MIN_BARS:
        return {"ok": False, "error": f"Need at least {MIN_BARS} candles on {primary} (have {n})."}
    d = df.tail(400)
    swings = swing_points(d, k=3)
    px = float(df["Close"].iloc[-1])
    atr_now = fnum(atr(df, 14).iloc[-1])

    trend = trend_component(df)
    mom = momentum_module(df, swings)
    struct = structure_module(d, swings)
    vol = volatility_module(df)
    liq = liquidity_module(df, primary)
    zones = zone_module(df)
    phase = phase_module(df)
    mtf = mtf_module(frames)
    daily = frames.get("1d")
    ctx = context_module(daily, bench)
    bias = market_bias(trend, mom, struct)

    ax, pdi, mdi = adx(df)
    ema_fast = float(trend.get("ema_fast", px))
    conf = confidence_module(bias, trend, mom, struct, mtf, phase, liq, vol, zones,
                             fnum(pdi.iloc[-1]) - fnum(mdi.iloc[-1]), fnum(ax.iloc[-1]),
                             px, atr_now, ema_fast)
    verdict = verdict_module(bias, conf)
    plan = None
    if verdict["actionable"]:
        plan = trade_plan(df, "long" if bias["score"] > 0 else "short", swings, zones, atr_now, ema_fast)

    sr = sr_levels_module(df, swings)
    pa = price_action_volume_module(df, sr)
    smart_plan = smart_trade_plan(df, bias, sr, pa, atr_now)

    return {
        "ok": True, "primary": primary, "price": px, "asof": df.index[-1], "atr": atr_now,
        "bias": bias, "confidence": conf, "verdict": verdict, "trend": trend,
        "momentum": mom, "phase": phase, "volatility": vol, "structure": struct,
        "zones": zones, "mtf": mtf, "liquidity": liq, "context": ctx, "plan": plan,
        "swings": swings, "ema_lengths": trend.get("lengths"),
        "sr": sr, "price_action": pa, "smart_plan": smart_plan,
    }


# --------------------------------------------------------------------------
# BTST (buy today near the close, sell tomorrow)
# --------------------------------------------------------------------------
BTST_WEIGHTS = {"Close strength": 20, "Volume surge": 20, "Breakout": 20, "Trend": 15,
                "RSI zone": 10, "ADX": 10, "Not extended": 5}


def btst_components(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-bar BTST points (vectorised so the exact same rule can be back-tested).
    Max 100: close strength 20, volume surge 20, breakout 20, trend 15,
    RSI zone 10, ADX 10, not extended 5.
    """
    o, h, l, c, v = (df[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    a = atr(df, 14)
    e20, e50 = ema(c, 20), ema(c, 50)
    r = rsi(c, 14)
    ax, pdi, mdi = adx(df, 14)
    rng = (h - l).where((h - l) > 0)
    clv = ((c - l) / rng).fillna(0.5)

    out = pd.DataFrame(index=df.index)
    out["Close strength"] = ((clv - 0.6) / 0.35).clip(0, 1) * 20.0
    if has_volume(df):
        rvol = v / v.rolling(20).mean().shift(1)
        out["Volume surge"] = ((rvol - 0.8) / 0.8).clip(0, 1) * 20.0
    else:
        out["Volume surge"] = 10.0
    ph = h.rolling(20).max().shift(1)
    below = ph - c
    brk = np.where(c > ph, 20.0, np.where(below < 0.5 * a, 10.0 * (1.0 - below / (0.5 * a)), 0.0))
    out["Breakout"] = pd.Series(brk, index=df.index)
    out["Trend"] = pd.Series(np.select([(c > e20) & (e20 > e50), (c > e20)], [15.0, 8.0], default=0.0), index=df.index)
    out["RSI zone"] = pd.Series(np.interp(r.fillna(50.0), [45, 55, 72, 80], [0, 10, 10, 0]), index=df.index)
    out["ADX"] = pd.Series(np.select([(ax >= 20) & (pdi > mdi), (ax >= 15) & (pdi > mdi)], [10.0, 5.0], default=0.0),
                           index=df.index)
    z = (c - e20) / a
    out["Not extended"] = 5.0 * ((3.5 - z) / 1.5).clip(0, 1)
    return out.fillna(0.0)


def btst_rating(score: float) -> str:
    if score >= 75:
        return "Strong candidate"
    if score >= 60:
        return "Watchlist"
    return "Skip"


def btst_snapshot(df: pd.DataFrame) -> Optional[dict]:
    if df is None or len(df) < 80:
        return None
    comp = btst_components(df)
    last = comp.iloc[-1]
    score = float(last.sum())
    px = float(df["Close"].iloc[-1])
    a = fnum(atr(df).iloc[-1])
    if not isnum(a) or a <= 0 or px <= 0:
        return None
    prev = float(df["Close"].iloc[-2])
    hi, lo = float(df["High"].iloc[-1]), float(df["Low"].iloc[-1])
    r = fnum(rsi(df["Close"]).iloc[-1])
    ax, pdi, mdi = adx(df)
    e20 = float(ema(df["Close"], 20).iloc[-1])
    rvol = float("nan")
    if has_volume(df):
        base = fnum(df["Volume"].iloc[-21:-1].mean())
        rvol = float(df["Volume"].iloc[-1]) / base if isnum(base) and base > 0 else float("nan")

    sr = sr_levels_module(df)
    pa = price_action_volume_module(df, sr)
    s1 = sr["s1"]["level"] if sr["s1"] else float("nan")
    r1 = sr["r1"]["level"] if sr["r1"] else float("nan")

    day_chg = (px / prev - 1.0) * 100.0
    flags = []
    if isnum(r) and r > 78:
        flags.append("RSI overheated (>78)")
    if day_chg > 6:
        flags.append("Already up >6% today - chasing risk")
    if (px - e20) / a > 3:
        flags.append("Stretched >3 ATR above EMA20")
    if hi > lo and (hi - px) / (hi - lo) > 0.4:
        flags.append("Long upper wick - sellers near the high")
    if isnum(rvol) and rvol < 1.0:
        flags.append("Volume below average")
    if isnum(r1) and 0 < (r1 - px) < 0.6 * a and not pa["signal"].startswith("BUY (Breakout)"):
        flags.append(f"Resistance R1 close overhead ({r1:.2f})")

    if isnum(s1) and 0 < (px - s1) <= 1.8 * a:
        stop = max(s1 - 0.25 * a, px - 1.5 * a)
    else:
        stop = max(lo - 0.1 * a, px - 1.5 * a)
    stop = min(stop, px - 0.5 * a)

    risk = px - stop
    t1, t2 = px + 0.8 * a, px + 1.5 * a
    rr1 = (t1 - px) / risk if risk > 0 else float("nan")
    if isnum(rr1) and rr1 < 1.0:
        flags.append(f"Poor reward/risk to T1 ({rr1:.1f})")

    return {
        "score": score, "rating": btst_rating(score), "components": last.round(1).to_dict(),
        "price": px, "day_chg": day_chg, "rvol": rvol, "rsi": r, "adx": fnum(ax.iloc[-1]),
        "atr": a, "atr_pct": a / px * 100.0, "stop": stop, "t1": t1, "t2": t2,
        "risk_per_share": risk, "risk_pct": risk / px * 100.0, "rr_t1": rr1,
        "rr_t2": (t2 - px) / risk if risk > 0 else float("nan"), "flags": flags,
        "sr": sr, "s1": s1, "r1": r1, "pa_signal": pa["signal"],
        "pa_patterns": pa["patterns"], "vol_confirmed": pa["vol_confirmed"],
        "asof": df.index[-1],
    }


def btst_backtest(df: pd.DataFrame, threshold: float = 70.0, cost_pct: float = 0.25) -> dict:
    """
    How the same BTST rule behaved historically on this symbol:
    buy at the close of a day whose score >= threshold, sell at the next open.
    Uses only data available at that close (no look-ahead). cost_pct is an
    assumed round-trip cost (taxes, charges, slippage) in percent.
    """
    empty = {"n": 0, "win_rate": float("nan"), "win_rate_net": float("nan"), "avg": float("nan"),
             "avg_net": float("nan"), "median": float("nan"), "worst": float("nan"), "best": float("nan"),
             "avg_close": float("nan"), "base_n": 0, "base_win": float("nan"), "base_avg": float("nan")}
    if df is None or len(df) < 120:
        return empty
    score = btst_components(df).sum(axis=1)
    score.iloc[:BTST_WARMUP] = np.nan
    r_open = (df["Open"].shift(-1) / df["Close"] - 1.0) * 100.0
    r_close = (df["Close"].shift(-1) / df["Close"] - 1.0) * 100.0
    sig = (score >= threshold) & r_open.notna()
    sel = r_open[sig]
    base = r_open.iloc[BTST_WARMUP:].dropna()
    res = dict(empty)
    res["base_n"] = int(base.size)
    if base.size:
        res["base_win"] = float((base > 0).mean() * 100.0)
        res["base_avg"] = float(base.mean())
    if sel.size:
        res.update({
            "n": int(sel.size),
            "win_rate": float((sel > 0).mean() * 100.0),
            "win_rate_net": float(((sel - cost_pct) > 0).mean() * 100.0),
            "avg": float(sel.mean()), "avg_net": float(sel.mean() - cost_pct),
            "median": float(sel.median()), "worst": float(sel.min()), "best": float(sel.max()),
            "avg_close": float(r_close[sig].mean()),
        })
    return res


def scan_btst(data: Dict[str, pd.DataFrame], threshold: float = 70.0, cost_pct: float = 0.25) -> pd.DataFrame:
    """Score every symbol; returns one row per symbol sorted by score."""
    rows = []
    for sym, df in data.items():
        try:
            snap = btst_snapshot(df)
            if snap is None:
                continue
            bt = btst_backtest(df, threshold, cost_pct)
        except Exception:
            continue
        rows.append({
            "Symbol": sym, "Score": round(snap["score"], 0), "Rating": snap["rating"],
            "PA Signal": snap["pa_signal"],
            "Vol OK": "鉁�" if snap["vol_confirmed"] else "鈥�",
            "Price": round(snap["price"], 2), "Day %": round(snap["day_chg"], 2),
            "RVOL": round(snap["rvol"], 2) if isnum(snap["rvol"]) else float("nan"),
            "S1": round(snap["s1"], 2) if isnum(snap["s1"]) else float("nan"),
            "R1": round(snap["r1"], 2) if isnum(snap["r1"]) else float("nan"),
            "RSI": round(snap["rsi"], 0), "ADX": round(snap["adx"], 0),
            "Stop": round(snap["stop"], 2), "T1": round(snap["t1"], 2), "T2": round(snap["t2"], 2),
            "R:R (T1)": round(snap["rr_t1"], 2), "Risk %": round(snap["risk_pct"], 2),
            "Past signals": bt["n"],
            "Past win %": round(bt["win_rate"], 0) if isnum(bt["win_rate"]) else float("nan"),
            "Past avg % (net)": round(bt["avg_net"], 2) if isnum(bt["avg_net"]) else float("nan"),
            "Flags": "; ".join(snap["flags"]),
            "_snap": snap, "_bt": bt,
        })
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["Score", "RVOL"], ascending=[False, False]).reset_index(drop=True)
    return out
