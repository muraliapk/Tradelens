"""
levels.py - TrendLens price-level engine.

Pure pandas / numpy. No network, no Streamlit, no dependency on engine.py, so it
can be tested on any OHLCV DataFrame (columns: Open, High, Low, Close, Volume).

What it builds
  1. Support / resistance ZONES  - swing pivots + reference levels (previous day,
     previous week, 52-week) clustered into zones, each scored 0-100 for strength.
  2. Volume                      - relative volume, accumulation / distribution,
     OBV, climax / dry-up / absorption signals, volume profile (POC, value area,
     high / low volume nodes) and VWAP / anchored VWAP.
  3. Price action                - candle patterns judged IN CONTEXT (at a zone,
     with volume), sweeps (upthrust / spring), breakouts, retests, structure.
  4. Trade planner               - concrete entry, stop-loss and targets built from
     the zones, with reward:risk, a quality grade and a pass / fail checklist.

Everything here is a rule-based heuristic. A strong zone is a place where price
reacted before - not a guarantee it will react again. Entry / stop / target
numbers are a plan to test, not a promise.

Public API
    analyze_levels(df, tf="1d", daily=None, bias_score=None, forming=False)
    nearest_levels(df, tf="1d", daily=None, forming=False)       (light version)
    volume_profile(df, bins=48)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

OHLCV = ["Open", "High", "Low", "Close", "Volume"]
MIN_BARS = 60
NAN = float("nan")

LOOKBACK = {"1d": 260, "1wk": 200, "1h": 300, "15m": 320, "5m": 450}      # bars used to find zones
PROFILE_BARS = {"1d": 120, "1wk": 104, "1h": 200, "15m": 300, "5m": 375}  # bars in the displayed volume profile
ANCHOR_BARS = {"1d": 60, "1wk": 40, "1h": 120, "15m": 150, "5m": 150}     # window for the anchored-VWAP swing
INTRADAY = ("5m", "15m", "1h")


# --------------------------------------------------------------------------
# small helpers (kept local so this module stands alone)
# --------------------------------------------------------------------------
def _f(x) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else NAN
    except Exception:
        return NAN


def _ok(x) -> bool:
    try:
        return math.isfinite(float(x))
    except Exception:
        return False


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


def _has_volume(df: pd.DataFrame) -> bool:
    return len(df) > 0 and float((df["Volume"] > 0).mean()) > 0.8


def _prep(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or len(df) == 0:
        return None
    out = df.copy()
    for c in OHLCV:
        if c not in out.columns:
            out[c] = 0.0 if c == "Volume" else np.nan
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out[OHLCV].dropna(subset=["Open", "High", "Low", "Close"])
    out["Volume"] = out["Volume"].fillna(0.0)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    return out


def _pivots(d: pd.DataFrame, k: int) -> Tuple[List[int], List[int]]:
    """Confirmed pivots (k bars each side -> no look-ahead). Returns (high idx, low idx)."""
    hi = d["High"].to_numpy(dtype=float)
    lo = d["Low"].to_numpy(dtype=float)
    n = len(d)
    ph: List[int] = []
    pl: List[int] = []
    for i in range(k, n - k):
        if hi[i] > hi[i - k:i].max() and hi[i] >= hi[i + 1:i + k + 1].max():
            ph.append(i)
        if lo[i] < lo[i - k:i].min() and lo[i] <= lo[i + 1:i + k + 1].min():
            pl.append(i)
    return ph, pl


# --------------------------------------------------------------------------
# volume profile
# --------------------------------------------------------------------------
def _profile_hist(d: pd.DataFrame, bins: int):
    """Spread each bar's volume evenly over the price bins its High-Low range touches."""
    H = d["High"].to_numpy(dtype=float)
    L = d["Low"].to_numpy(dtype=float)
    V = d["Volume"].to_numpy(dtype=float)
    lo, hi = float(L.min()), float(H.max())
    if not hi > lo:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    i0 = np.clip(np.searchsorted(edges, L, side="right") - 1, 0, bins - 1)
    i1 = np.clip(np.searchsorted(edges, H, side="right") - 1, 0, bins - 1)
    vol = np.zeros(bins)
    for a, b, v in zip(i0, i1, V):
        vol[a:b + 1] += v / (b - a + 1)
    return edges, vol


def volume_profile(df: pd.DataFrame, bins: int = 48) -> dict:
    """POC (price with most volume), value area (70% of volume), high / low volume nodes."""
    empty = {"available": False, "centers": np.array([]), "volume": np.array([]), "bin": NAN,
             "poc": NAN, "vah": NAN, "val": NAN, "hvn": [], "lvn": []}
    if df is None or len(df) < 20 or not _has_volume(df):
        return empty
    h = _profile_hist(df, bins)
    if h is None or h[1].sum() <= 0:
        return empty
    edges, vol = h
    centers = (edges[:-1] + edges[1:]) / 2.0
    poc = int(np.argmax(vol))
    total = float(vol.sum())
    lo_i = hi_i = poc
    area = float(vol[poc])
    while area < 0.70 * total:
        up = vol[hi_i + 1] if hi_i + 1 < bins else -1.0
        dn = vol[lo_i - 1] if lo_i - 1 >= 0 else -1.0
        if up < 0 and dn < 0:
            break
        if up >= dn:
            hi_i += 1
            area += float(up)
        else:
            lo_i -= 1
            area += float(dn)
    sm = np.convolve(vol, np.ones(3) / 3.0, mode="same")
    mean = float(sm.mean())
    hvn, lvn = [], []
    for i in range(2, bins - 2):
        win = sm[i - 2:i + 3]
        if mean > 0 and sm[i] >= 1.3 * mean and sm[i] == win.max():
            hvn.append(float(centers[i]))
        if mean > 0 and sm[i] <= 0.6 * mean and sm[i] == win.min():
            lvn.append(float(centers[i]))
    return {"available": True, "centers": centers, "volume": vol, "bin": float(edges[1] - edges[0]),
            "poc": float(centers[poc]), "vah": float(edges[hi_i + 1]), "val": float(edges[lo_i]),
            "hvn": hvn, "lvn": lvn}


def _node_ratio(edges: np.ndarray, vol: np.ndarray, lo: float, hi: float) -> float:
    base = float(vol.mean())
    if base <= 0:
        return NAN
    b = len(vol)
    i0 = int(np.clip(np.searchsorted(edges, lo, side="right") - 1, 0, b - 1))
    i1 = int(np.clip(np.searchsorted(edges, hi, side="right") - 1, 0, b - 1))
    return float(vol[i0:i1 + 1].mean() / base)


# --------------------------------------------------------------------------
# reference levels (previous day / week, 52 week)
# --------------------------------------------------------------------------
def _ref_points(df: pd.DataFrame, tf: str, daily: Optional[pd.DataFrame], forming: bool) -> List[dict]:
    pts: List[dict] = []
    last_date = df.index[-1].normalize()
    if tf == "1wk":
        y = df.tail(52)
        return [{"price": float(y["High"].max()), "kind": "H", "w": 2.5, "tag": "52W high"},
                {"price": float(y["Low"].min()), "kind": "L", "w": 2.5, "tag": "52W low"}]
    src = daily if (daily is not None and len(daily)) else (df if tf == "1d" else None)
    if src is None:
        return pts
    if tf in INTRADAY:
        comp = src[src.index.normalize() < last_date]
    else:
        comp = src.iloc[:-1] if forming else src
    if len(comp):
        last = comp.iloc[-1]
        pts += [{"price": float(last["High"]), "kind": "H", "w": 2.0, "tag": "PDH"},
                {"price": float(last["Low"]), "kind": "L", "w": 2.0, "tag": "PDL"}]
        if tf != "1d":      # on daily candles the last close IS the current price, so PDC adds nothing
            pts.append({"price": float(last["Close"]), "kind": "C", "w": 2.0, "tag": "PDC"})
        try:
            per = comp.index.to_period("W")
            cur_week = last_date.to_period("W")
            older = per < cur_week
            if bool(np.any(older)):
                pmax = per[older].max()
                wk = comp[per == pmax]
                pts += [{"price": float(wk["High"].max()), "kind": "H", "w": 2.0, "tag": "PWH"},
                        {"price": float(wk["Low"].min()), "kind": "L", "w": 2.0, "tag": "PWL"}]
        except Exception:
            pass
    y = src.tail(252)
    pts += [{"price": float(y["High"].max()), "kind": "H", "w": 2.5, "tag": "52W high"},
            {"price": float(y["Low"].min()), "kind": "L", "w": 2.5, "tag": "52W low"}]
    return pts


def _tag_points(tag: str) -> float:
    """Reference levels are watched by everyone, so they carry strength even without swing touches."""
    if tag.startswith("52W"):
        return 32.0
    if tag in ("PWH", "PWL"):
        return 26.0
    if tag == "PDC":
        return 16.0
    return 22.0


# --------------------------------------------------------------------------
# support / resistance zones
# --------------------------------------------------------------------------
def _strength_label(s: float) -> str:
    return "Strong" if s >= 70 else "Moderate" if s >= 50 else "Weak"


def _build_zones(d: pd.DataFrame, atr_arr: np.ndarray, rvol_arr: np.ndarray, refs: List[dict],
                 vol_avail: bool) -> List[dict]:
    n = len(d)
    price = float(d["Close"].iloc[-1])
    atr_now = float(atr_arr[-1])
    hi = d["High"].to_numpy(dtype=float)
    lo = d["Low"].to_numpy(dtype=float)

    ph3, pl3 = _pivots(d, 3)
    ph8, pl8 = _pivots(d, 8)
    major_h, major_l = set(ph8), set(pl8)
    pts: List[dict] = []
    for i in ph3:
        m = i in major_h
        pts.append({"price": float(hi[i]), "idx": i, "kind": "H", "w": 1.5 if m else 1.0, "major": m,
                    "rvol": float(rvol_arr[i]), "tag": None})
    for i in pl3:
        m = i in major_l
        pts.append({"price": float(lo[i]), "idx": i, "kind": "L", "w": 1.5 if m else 1.0, "major": m,
                    "rvol": float(rvol_arr[i]), "tag": None})
    for r in refs:
        pts.append({"price": r["price"], "idx": None, "kind": r["kind"], "w": r["w"], "major": False,
                    "rvol": NAN, "tag": r["tag"]})
    if not pts:
        return []

    # cluster nearby levels (anchored at the lowest price of each cluster)
    width = max(0.75 * atr_now, 0.002 * price)
    pts.sort(key=lambda p: p["price"])
    clusters: List[List[dict]] = []
    cur: List[dict] = []
    for p in pts:
        if cur and p["price"] - cur[0]["price"] > width:
            clusters.append(cur)
            cur = []
        cur.append(p)
    if cur:
        clusters.append(cur)
    # glue neighbouring clusters that are only a hair apart (greedy splitting can cut one zone in two)
    merged: List[List[dict]] = []
    for cl in clusters:
        if merged and cl[0]["price"] - merged[-1][-1]["price"] < 0.3 * atr_now \
                and cl[-1]["price"] - merged[-1][0]["price"] <= 1.1 * atr_now:
            merged[-1] = merged[-1] + cl
        else:
            merged.append(cl)
    clusters = merged

    prof = None
    if vol_avail:
        rng = float(hi.max() - lo.min())
        bins = int(_clip(rng / max(0.25 * atr_now, 1e-9), 40, 150))
        prof = _profile_hist(d, bins)

    zones: List[dict] = []
    min_thick = max(0.2 * atr_now, 0.001 * price)
    for members in clusters:
        w_total = sum(p["w"] for p in members)
        if w_total < 2.0:
            continue
        prices = [p["price"] for p in members]
        zl, zh = min(prices), max(prices)
        if zh - zl < min_thick:
            mid = (zl + zh) / 2.0
            zl, zh = mid - min_thick / 2.0, mid + min_thick / 2.0
        piv = [p for p in members if p["tag"] is None]
        tags = sorted({p["tag"] for p in members if p["tag"]})
        n_high = sum(1 for p in piv if p["kind"] == "H")
        n_low = sum(1 for p in piv if p["kind"] == "L")
        w_touch = sum(p["w"] for p in piv)
        major = any(p["major"] for p in piv)
        last_idx = max((p["idx"] for p in piv), default=None)
        age = (n - 1 - last_idx) if last_idx is not None else None
        rv = [p["rvol"] for p in piv if _ok(p["rvol"])]
        rvol_avg = float(np.mean(rv)) if rv else NAN
        node = _node_ratio(prof[0], prof[1], zl, zh) if prof is not None else NAN

        touch_pts = 34.0 * _clip((w_touch - 1.0) / 4.0, 0.0, 1.0)
        recency_pts = 18.0 * math.exp(-age / (0.5 * n)) if age is not None else 10.0
        vol_pts = 14.0 * _clip((rvol_avg - 0.8) / 1.0, 0.0, 1.0) if _ok(rvol_avg) else 0.0
        node_pts = 14.0 * _clip((node - 0.8) / 1.0, 0.0, 1.0) if _ok(node) else 0.0
        tag_pts = max((_tag_points(t) for t in tags), default=0.0)
        major_pts = 6.0 if major else 0.0
        norm = 66.0 + (28.0 if vol_avail else 0.0)
        zones.append({
            "low": float(zl), "high": float(zh), "mid": float((zl + zh) / 2.0),
            "touches": len(piv), "n_high": n_high, "n_low": n_low, "major": major, "tags": tags,
            "age_bars": age, "last_time": d.index[last_idx] if last_idx is not None else None,
            "rvol_avg": rvol_avg, "node_ratio": node,
            "_raw": touch_pts + recency_pts + vol_pts + node_pts + tag_pts + major_pts,
            "_norm": norm,
        })

    # role, flip, final strength, explanation
    out: List[dict] = []
    for z in zones:
        if price > z["high"]:
            role = "support"
        elif price < z["low"]:
            role = "resistance"
        else:
            role = "inside"
        flipped = (role == "support" and z["n_high"] > z["n_low"]) or \
                  (role == "resistance" and z["n_low"] > z["n_high"])
        raw = z.pop("_raw") + (8.0 if flipped else 0.0)
        strength = _clip(raw / z.pop("_norm") * 100.0, 0.0, 100.0)
        if strength < 25.0:
            continue
        if role == "support":
            dist = (price - z["high"]) / atr_now
        elif role == "resistance":
            dist = (z["low"] - price) / atr_now
        else:
            dist = 0.0
        why: List[str] = []
        if z["touches"]:
            why.append(f"{z['touches']} swing touch{'es' if z['touches'] != 1 else ''}"
                       + (" incl. a major swing" if z["major"] else ""))
        if z["age_bars"] is not None:
            why.append("tested on the latest bar" if z["age_bars"] == 0 else f"last tested {z['age_bars']} bars ago")
        if _ok(z["rvol_avg"]) and z["rvol_avg"] >= 1.3:
            why.append(f"heavy volume at the turns ({z['rvol_avg']:.1f}x normal)")
        if _ok(z["node_ratio"]) and z["node_ratio"] >= 1.3:
            why.append("high-volume node on the profile")
        if flipped:
            why.append("role flip: old resistance now support" if role == "support"
                       else "role flip: old support now resistance")
        if z["tags"]:
            why.append("key level: " + ", ".join(z["tags"]))
        z.update({"role": role, "flipped": flipped, "strength": float(strength),
                  "grade": _strength_label(strength), "dist_atr": float(dist), "why": why})
        out.append(z)
    out.sort(key=lambda z: z["mid"], reverse=True)
    for i, z in enumerate(out):
        z["id"] = f"Z{i}"
    return out


# --------------------------------------------------------------------------
# volume analysis
# --------------------------------------------------------------------------
def _avwap(d: pd.DataFrame, pos: int) -> pd.Series:
    tp = (d["High"] + d["Low"] + d["Close"]) / 3.0
    v = d["Volume"]
    pv = (tp * v).iloc[pos:].cumsum()
    vv = v.iloc[pos:].cumsum().replace(0.0, np.nan)
    s = pd.Series(np.nan, index=d.index)
    s.iloc[pos:] = (pv / vv).to_numpy()
    return s


def _session_vwap(d: pd.DataFrame) -> pd.Series:
    tp = (d["High"] + d["Low"] + d["Close"]) / 3.0
    g = d.index.normalize()
    pv = (tp * d["Volume"]).groupby(g).cumsum()
    vv = d["Volume"].groupby(g).cumsum().replace(0.0, np.nan)
    return pv / vv


def volume_module(d: pd.DataFrame, atr_s: pd.Series, tf: str, forming: bool, trend_score: float) -> dict:
    """Volume read of the last COMPLETED bar (the forming bar's volume is always understated)."""
    if not _has_volume(d):
        return {"available": False, "score": 0.0, "label": "n/a", "signals": [], "rvol": NAN, "live_rvol": NAN,
                "summary": "No volume data for this symbol (normal for indices), so volume tools are off.",
                "rvol_series": pd.Series(np.nan, index=d.index), "vwap": {}}
    v = d["Volume"]
    rvol_s = v / v.rolling(20).mean().shift(1)
    base_live = _f(v.iloc[-21:-1].mean())
    live_rvol = float(v.iloc[-1] / base_live) if _ok(base_live) and base_live > 0 else NAN

    w = d.iloc[:-1] if (forming and len(d) > MIN_BARS) else d
    wv, wc, wh, wl = w["Volume"], w["Close"], w["High"], w["Low"]
    wa = atr_s.reindex(w.index)
    base = _f(wv.iloc[-21:-1].mean())
    rvol = float(wv.iloc[-1] / base) if _ok(base) and base > 0 else NAN
    avg5, avg20 = _f(wv.iloc[-5:].mean()), _f(wv.iloc[-20:].mean())
    trend_ratio = avg5 / avg20 if _ok(avg20) and avg20 > 0 else NAN

    rng = (wh - wl).where((wh - wl) > 0)
    clv = (((wc - wl) - (wh - wc)) / rng).fillna(0.0)
    v20 = float(wv.iloc[-20:].sum())
    flow = float((clv * wv).iloc[-20:].sum() / v20) if v20 > 0 else 0.0
    chg = wc.diff()
    up_v = float(wv.iloc[-20:][chg.iloc[-20:] > 0].sum())
    dn_v = float(wv.iloc[-20:][chg.iloc[-20:] < 0].sum())
    udn = (up_v - dn_v) / (up_v + dn_v) if (up_v + dn_v) > 0 else 0.0
    ud_ratio = up_v / dn_v if dn_v > 0 else NAN

    wr = wv / wv.rolling(20).mean().shift(1)
    body_up = (wc > w["Open"]) & (wc >= wl + 0.5 * (wh - wl))
    body_dn = (wc < w["Open"]) & (wc <= wl + 0.5 * (wh - wl))
    last10 = slice(-10, None)
    acc_days = int(((wr >= 1.5) & body_up).iloc[last10].sum())
    dist_days = int(((wr >= 1.5) & body_dn).iloc[last10].sum())
    ad = (acc_days - dist_days) / max(acc_days + dist_days, 1)

    obv = (np.sign(chg).fillna(0.0) * wv).cumsum()
    o_lo, o_hi = obv.rolling(20).min(), obv.rolling(20).max()
    obv_n = float(((obv - o_lo) / (o_hi - o_lo).replace(0.0, np.nan)).iloc[-1]) if len(obv) >= 20 else NAN
    near_hi = float(wc.iloc[-1]) >= 0.99 * float(wc.iloc[-20:].max())
    near_lo = float(wc.iloc[-1]) <= 1.01 * float(wc.iloc[-20:].min())

    score = _clip(100.0 * (0.40 * flow + 0.35 * udn + 0.25 * ad), -100.0, 100.0)
    label = "Accumulation (buyers dominate)" if score >= 20 else \
            "Distribution (sellers dominate)" if score <= -20 else "Balanced"

    # ---- signals on the last completed bar -------------------------------
    sig: List[dict] = []
    a = _f(wa.iloc[-1])
    o_, h_, l_, c_ = (float(w[k].iloc[-1]) for k in ("Open", "High", "Low", "Close"))
    r_ = h_ - l_
    prior_hi = float(wh.iloc[-21:-1].max())
    prior_lo = float(wl.iloc[-21:-1].min())
    if _ok(rvol) and _ok(a) and a > 0:
        if rvol >= 2.5 and r_ >= 1.5 * a:
            side = "up" if c_ >= o_ else "down"
            sig.append({"label": "Volume climax", "tone": "warn",
                        "detail": f"{rvol:.1f}x normal volume on a wide {side} bar. Climaxes often mark exhaustion "
                                  "near an extreme; do not chase it."})
        if rvol >= 1.5 and c_ > prior_hi:
            sig.append({"label": "Breakout on heavy volume", "tone": "bull",
                        "detail": f"Closed above the 20-bar high on {rvol:.1f}x volume - real participation."})
        if rvol >= 1.5 and c_ < prior_lo:
            sig.append({"label": "Breakdown on heavy volume", "tone": "bear",
                        "detail": f"Closed below the 20-bar low on {rvol:.1f}x volume - real selling."})
        if rvol >= 1.8 and r_ < 0.7 * a:
            sig.append({"label": "Absorption", "tone": "warn",
                        "detail": f"{rvol:.1f}x volume but a small range: big orders are being absorbed. "
                                  "The next break of this bar's high/low usually shows who won."})
    if len(wc) >= 55 and _ok(base) and base > 0:
        v3 = float(wv.iloc[-3:].mean()) / base
        e50 = float(_ema(wc, 50).iloc[-1])
        if float(wc.iloc[-1]) < float(wc.iloc[-4]) and v3 < 0.75 and float(wc.iloc[-1]) > e50:
            sig.append({"label": "Quiet pullback in an uptrend", "tone": "bull",
                        "detail": f"Last 3 bars slipped on only {v3:.1f}x volume - sellers are not committed (healthy)."})
        if float(wc.iloc[-1]) > float(wc.iloc[-4]) and v3 < 0.75 and float(wc.iloc[-1]) < e50:
            sig.append({"label": "Weak bounce in a downtrend", "tone": "bear",
                        "detail": f"Last 3 bars rose on only {v3:.1f}x volume - buyers are not committed."})
    if acc_days + dist_days > 0:
        sig.append({"label": f"{acc_days} accumulation vs {dist_days} distribution days (last 10)",
                    "tone": "bull" if acc_days > dist_days else "bear" if dist_days > acc_days else "neutral",
                    "detail": "Accumulation day = up bar closing in its upper half on 1.5x+ volume; "
                              "distribution day = the mirror image."})
    if _ok(obv_n):
        if near_hi and obv_n < 0.6:
            sig.append({"label": "OBV divergence (bearish)", "tone": "bear",
                        "detail": "Price is at a 20-bar high but On-Balance Volume is not confirming - "
                                  "the rally has less volume behind it."})
        if near_lo and obv_n > 0.4:
            sig.append({"label": "OBV divergence (bullish)", "tone": "bull",
                        "detail": "Price is at a 20-bar low but On-Balance Volume is holding up - selling is losing force."})

    # ---- VWAP lines -------------------------------------------------------
    vw: dict = {}
    if tf in INTRADAY:
        vw["session"] = _session_vwap(d)
    a_n = min(ANCHOR_BARS.get(tf, 60), len(d))
    seg = d.iloc[-a_n:]
    pos_lo = int(np.argmin(seg["Low"].to_numpy())) + len(d) - a_n
    pos_hi = int(np.argmax(seg["High"].to_numpy())) + len(d) - a_n
    vw["avwap_low"] = _avwap(d, pos_lo)
    vw["avwap_high"] = _avwap(d, pos_hi)
    vw["anchor_low"] = d.index[pos_lo]
    vw["anchor_high"] = d.index[pos_hi]
    px = float(d["Close"].iloc[-1])
    av_lo, av_hi = _f(vw["avwap_low"].iloc[-1]), _f(vw["avwap_high"].iloc[-1])
    if _ok(av_lo) and _ok(av_hi):
        if px > av_lo and px > av_hi:
            sig.append({"label": "Above both anchored VWAPs", "tone": "bull",
                        "detail": f"Price is above the average price paid since the swing low ({av_lo:.2f}) "
                                  f"and since the swing high ({av_hi:.2f}): buyers are in profit."})
        elif px < av_lo and px < av_hi:
            sig.append({"label": "Below both anchored VWAPs", "tone": "bear",
                        "detail": f"Price is below the average price paid since the swing low ({av_lo:.2f}) "
                                  f"and since the swing high ({av_hi:.2f}): holders are under water."})
    if "session" in vw:
        sv = _f(vw["session"].iloc[-1])
        if _ok(sv):
            sig.append({"label": "Above today's VWAP" if px > sv else "Below today's VWAP",
                        "tone": "bull" if px > sv else "bear",
                        "detail": f"Session VWAP is {sv:.2f}. Intraday buyers want price above it, sellers below."})

    parts = []
    if _ok(rvol):
        parts.append(f"volume {rvol:.2f}x average")
    if _ok(trend_ratio):
        parts.append("rising" if trend_ratio > 1.15 else "falling" if trend_ratio < 0.85 else "steady")
    summary = f"{label}. " + ", ".join(parts).capitalize() + f". 20-bar money flow {flow:+.2f}; " \
              f"up/down volume {ud_ratio:.2f}." if _ok(ud_ratio) else f"{label}."
    if forming:
        summary += " (Today's candle is still forming, so signals use the last completed bar.)"
    return {"available": True, "score": float(score), "label": label, "signals": sig, "rvol": rvol,
            "live_rvol": live_rvol, "trend_ratio": trend_ratio, "money_flow": flow, "up_down_ratio": ud_ratio,
            "acc_days": acc_days, "dist_days": dist_days, "obv_pos": obv_n, "rvol_series": rvol_s,
            "vwap": vw, "summary": summary}


# --------------------------------------------------------------------------
# price action
# --------------------------------------------------------------------------
def _near(zones: List[dict], level: float, tol: float) -> Optional[dict]:
    hit = [z for z in zones if z["low"] - tol <= level <= z["high"] + tol]
    return max(hit, key=lambda z: z["strength"]) if hit else None


def _event_quality(base: float, bias: str, zone: Optional[dict], matched: bool, rv: float,
                   rng: float, a: float, trend: float) -> float:
    q = base
    if zone is not None and matched:
        q += 15.0 + 0.10 * zone["strength"]
    if _ok(rv):
        if rv >= 1.2:
            q += 10.0
        elif rv < 0.7:
            q -= 8.0
    if rng >= a:
        q += 5.0
    if bias == "bull":
        q += 5.0 if trend > 25 else -5.0 if trend < -25 else 0.0
    elif bias == "bear":
        q += 5.0 if trend < -25 else -5.0 if trend > 25 else 0.0
    return float(_clip(q, 5.0, 95.0))


def _candle_events(d: pd.DataFrame, zones: List[dict], atr_arr: np.ndarray, rvol_arr: np.ndarray,
                   vol_avail: bool, trend: float, forming: bool, look: int = 6) -> List[dict]:
    n = len(d)
    o = d["Open"].to_numpy(dtype=float)
    h = d["High"].to_numpy(dtype=float)
    l = d["Low"].to_numpy(dtype=float)
    c = d["Close"].to_numpy(dtype=float)
    zl = [z for z in zones if z["strength"] >= 35]
    events: List[dict] = []
    for i in range(max(1, n - look), n):
        rng = h[i] - l[i]
        a = atr_arr[i - 1] if math.isfinite(atr_arr[i - 1]) else atr_arr[i]
        if not (rng > 0 and a > 0):
            continue
        body = abs(c[i] - o[i])
        lw = min(o[i], c[i]) - l[i]
        uw = h[i] - max(o[i], c[i])
        rv = float(rvol_arr[i]) if vol_avail else NAN
        tol = 0.25 * a
        bars_ago = n - 1 - i
        found = []   # (name, bias, base quality, zone, matched, note)

        if lw >= 0.6 * rng and body <= 0.3 * rng and rng >= 0.6 * a:
            found.append(("Bullish pin bar (hammer)", "bull", 45, _near(zl, l[i], tol), True,
                          "Long lower wick: sellers pushed price down and were rejected."))
        if uw >= 0.6 * rng and body <= 0.3 * rng and rng >= 0.6 * a:
            found.append(("Bearish pin bar (shooting star)", "bear", 45, _near(zl, h[i], tol), True,
                          "Long upper wick: buyers pushed price up and were rejected."))
        po, pc = o[i - 1], c[i - 1]
        if pc < po and c[i] > o[i] and c[i] >= po and o[i] <= pc and body >= 0.5 * a and body > abs(pc - po):
            found.append(("Bullish engulfing", "bull", 45, _near(zl, l[i], tol), True,
                          "A green body swallowed the previous red one: buyers took over."))
        if pc > po and c[i] < o[i] and c[i] <= po and o[i] >= pc and body >= 0.5 * a and body > abs(pc - po):
            found.append(("Bearish engulfing", "bear", 45, _near(zl, h[i], tol), True,
                          "A red body swallowed the previous green one: sellers took over."))
        if body >= 0.7 * rng and rng >= 1.3 * a:
            if c[i] > o[i]:
                found.append(("Strong bullish bar", "bull", 40, None, False,
                              "Wide range, closed near the high: buyers in control."))
            else:
                found.append(("Strong bearish bar", "bear", 40, None, False,
                              "Wide range, closed near the low: sellers in control."))
        if h[i] <= h[i - 1] and l[i] >= l[i - 1] and (h[i - 1] - l[i - 1]) >= 0.8 * a:
            found.append(("Inside bar", "neutral", 30, None, False,
                          f"Compression inside the previous bar ({l[i - 1]:.2f}-{h[i - 1]:.2f}). "
                          "A close beyond that range shows direction."))
        if body <= 0.1 * rng and rng >= 0.5 * a:
            z = _near(zl, c[i], tol)
            if z is not None:
                found.append(("Doji at a key level", "neutral", 30, z, False,
                              "Indecision at a level; wait for the next candle to choose a side."))

        for z in zl:
            if h[i] > z["high"] and c[i] < z["high"] and (c[i] < o[i] or uw >= 0.4 * rng) \
                    and h[i] - z["high"] <= 1.5 * a and c[i - 1] <= z["high"] + 0.2 * a:
                found.append((f"Upthrust at resistance {z['mid']:.2f}", "bear", 55, z, True,
                              "Price wicked above the zone, then closed back below it: breakout failed "
                              "(buyers trapped)."))
            if l[i] < z["low"] and c[i] > z["low"] and (c[i] > o[i] or lw >= 0.4 * rng) \
                    and z["low"] - l[i] <= 1.5 * a and c[i - 1] >= z["low"] - 0.2 * a:
                found.append((f"Spring at support {z['mid']:.2f}", "bull", 55, z, True,
                              "Price wicked below the zone, then closed back above it: breakdown failed "
                              "(sellers trapped)."))
            if c[i] > z["high"] + 0.1 * a and c[i - 1] <= z["high"] + 0.1 * a:
                tail = (" on heavy volume - confirmed." if _ok(rv) and rv >= 1.3 else
                        " on below-average volume - unconfirmed, can fail." if _ok(rv) and rv < 1.0 else ".")
                found.append((f"Breakout above {z['mid']:.2f}", "bull", 50, z, True, "Closed above the zone" + tail))
            if c[i] < z["low"] - 0.1 * a and c[i - 1] >= z["low"] - 0.1 * a:
                tail = (" on heavy volume - confirmed." if _ok(rv) and rv >= 1.3 else
                        " on below-average volume - unconfirmed, can fail." if _ok(rv) and rv < 1.0 else ".")
                found.append((f"Breakdown below {z['mid']:.2f}", "bear", 50, z, True, "Closed below the zone" + tail))

        for name, bias, base_q, z, matched, note in found:
            q = _event_quality(base_q, bias, z, matched, rv, rng, a, trend)
            events.append({
                "i": i, "time": d.index[i], "bars_ago": bars_ago, "name": name, "bias": bias,
                "quality": q, "zone_id": z["id"] if z else None, "zone_mid": z["mid"] if z else NAN,
                "rvol": rv, "note": note, "final": not (forming and bars_ago == 0),
                "at_level": ((f"in zone {z['mid']:.2f}" if z["role"] == "inside"
                              else f"at {z['role']} {z['mid']:.2f}") if z else ""),
            })

    # retest of a broken level that is holding
    for z in zl:
        if not z["flipped"] or z["strength"] < 40:
            continue
        for i in range(n - 1, max(1, n - 7), -1):
            a = atr_arr[i - 1] if math.isfinite(atr_arr[i - 1]) else atr_arr[i]
            rv = float(rvol_arr[i]) if vol_avail else NAN
            rng = h[i] - l[i]
            if z["role"] == "support" and l[i] <= z["high"] + 0.1 * a and c[i] > z["high"]:
                q = _event_quality(55, "bull", z, True, rv, rng, a, trend)
                events.append({"i": i, "time": d.index[i], "bars_ago": n - 1 - i,
                               "name": f"Retest of broken resistance {z['mid']:.2f} holding", "bias": "bull",
                               "quality": q, "zone_id": z["id"], "zone_mid": z["mid"], "rvol": rv,
                               "note": "Old resistance is acting as support: the classic break-and-retest.",
                               "final": not (forming and n - 1 - i == 0), "at_level": f"at support {z['mid']:.2f}"})
                break
            if z["role"] == "resistance" and h[i] >= z["low"] - 0.1 * a and c[i] < z["low"]:
                q = _event_quality(55, "bear", z, True, rv, rng, a, trend)
                events.append({"i": i, "time": d.index[i], "bars_ago": n - 1 - i,
                               "name": f"Retest of broken support {z['mid']:.2f} failing", "bias": "bear",
                               "quality": q, "zone_id": z["id"], "zone_mid": z["mid"], "rvol": rv,
                               "note": "Old support is acting as resistance: the classic break-and-retest.",
                               "final": not (forming and n - 1 - i == 0), "at_level": f"at resistance {z['mid']:.2f}"})
                break

    events = [e for e in events if e["quality"] >= 35 or (e["bias"] == "neutral" and e["quality"] >= 30)]
    # one event of each kind per bar (a dense cluster of zones must not repeat the same story)
    best: Dict[tuple, dict] = {}
    for e in events:
        first = e["name"].split(" ")[0]
        cat = first if first in ("Upthrust", "Spring", "Breakout", "Breakdown", "Retest") else e["name"]
        key = (e["i"], cat)
        if key not in best or e["quality"] > best[key]["quality"]:
            best[key] = e
    events = list(best.values())
    events.sort(key=lambda e: (e["bars_ago"], -e["quality"]))
    return events


def _structure(d: pd.DataFrame) -> dict:
    ph, pl = _pivots(d, 3)
    px = float(d["Close"].iloc[-1])
    hi = d["High"].to_numpy(dtype=float)
    lo = d["Low"].to_numpy(dtype=float)
    if len(ph) < 2 or len(pl) < 2:
        return {"label": "Not enough swings", "score": 0.0, "bos": None, "last_swing_high": hi[ph[-1]] if ph else NAN,
                "last_swing_low": lo[pl[-1]] if pl else NAN}
    h1, h2 = hi[ph[-2]], hi[ph[-1]]
    l1, l2 = lo[pl[-2]], lo[pl[-1]]
    hh, hl = h2 > h1, l2 > l1
    bos = None
    if hh and hl:
        label, score = "Uptrend: higher highs and higher lows", 35.0
        if px > h2:
            bos, score = "Price is above the last swing high (break of structure up)", 50.0
        elif px < l2:
            bos, score = "Price lost the last higher low (uptrend structure broken)", -25.0
    elif (not hh) and (not hl):
        label, score = "Downtrend: lower highs and lower lows", -35.0
        if px < l2:
            bos, score = "Price is below the last swing low (break of structure down)", -50.0
        elif px > h2:
            bos, score = "Price reclaimed the last lower high (downtrend structure broken)", 25.0
    else:
        label, score = "Range / transition (mixed swings)", 0.0
        if px > h2:
            bos, score = "Price is above the last swing high", 20.0
        elif px < l2:
            bos, score = "Price is below the last swing low", -20.0
    return {"label": label, "score": score, "bos": bos, "last_swing_high": float(h2), "last_swing_low": float(l2),
            "prev_swing_high": float(h1), "prev_swing_low": float(l1)}


def price_action_module(d: pd.DataFrame, zones: List[dict], atr_arr: np.ndarray, rvol_arr: np.ndarray,
                        vol_avail: bool, trend: float, forming: bool) -> dict:
    events = _candle_events(d, zones, atr_arr, rvol_arr, vol_avail, trend, forming)
    st = _structure(d)
    score = st["score"]
    ev = 0.0
    for e in events:
        if e["bias"] == "neutral" or e["bars_ago"] > 2:
            continue
        wt = 0.30 if e["bars_ago"] == 0 else 0.20 if e["bars_ago"] == 1 else 0.10
        ev += (1.0 if e["bias"] == "bull" else -1.0) * e["quality"] * wt
    score = float(_clip(score + _clip(ev, -45.0, 45.0), -100.0, 100.0))
    label = "Bullish" if score >= 45 else "Mildly bullish" if score >= 15 else \
            "Bearish" if score <= -45 else "Mildly bearish" if score <= -15 else "Neutral"

    rg = (d["High"] - d["Low"]).to_numpy(dtype=float)
    compression = len(rg) >= 7 and rg[-1] <= rg[-7:].min() * 1.0001
    o, h, l, c = (float(d[k].iloc[-1]) for k in ("Open", "High", "Low", "Close"))
    rng = h - l
    a = float(atr_arr[-1])
    last = {"colour": "green" if c >= o else "red", "range_atr": rng / a if a > 0 else NAN,
            "body_pct": abs(c - o) / rng * 100.0 if rng > 0 else 0.0,
            "upper_wick_pct": (h - max(o, c)) / rng * 100.0 if rng > 0 else 0.0,
            "lower_wick_pct": (min(o, c) - l) / rng * 100.0 if rng > 0 else 0.0,
            "close_location_pct": (c - l) / rng * 100.0 if rng > 0 else 50.0}
    summary = f"{label} price action (score {score:+.0f}). {st['label']}." + (f" {st['bos']}." if st["bos"] else "")
    if compression:
        summary += " Narrow-range bar (NR7): volatility is compressed and a larger move often follows."
    return {"score": score, "label": label, "structure": st, "events": events, "compression": bool(compression),
            "last_bar": last, "summary": summary}


# --------------------------------------------------------------------------
# trade planner
# --------------------------------------------------------------------------
def _confirmation(pa: dict, sign: int, zone: Optional[dict]) -> Optional[dict]:
    want = "bull" if sign > 0 else "bear"
    for e in pa["events"]:
        if not e["final"] or e["bars_ago"] > 2 or e["bias"] != want or e["quality"] < 50:
            continue
        if e["name"].startswith(("Breakout", "Breakdown")):     # those belong to breakout setups
            continue
        if zone is not None and e["zone_id"] == zone["id"]:
            return e
    return None


def _targets(side: str, entry: float, risk: float, zones: List[dict], atr: float) -> dict:
    """
    T1 = the first meaningful level at least 1R away (closer levels are 'hurdles' and are reported,
    not skipped silently). Only zones of strength 35+ count as levels. T2 = the level after that.
    """
    if side == "long":
        ahead = sorted([z for z in zones if z["low"] > entry + 0.1 * atr and z["strength"] >= 35],
                       key=lambda z: z["low"])
        edge = lambda z: z["low"] - 0.1 * atr      # aim just short of the level
        sgn = 1.0
    else:
        ahead = sorted([z for z in zones if z["high"] < entry - 0.1 * atr and z["strength"] >= 35],
                       key=lambda z: -z["high"])
        edge = lambda z: z["high"] + 0.1 * atr
        sgn = -1.0
    word = "resistance" if side == "long" else "support"
    hurdles = [z for z in ahead if abs(edge(z) - entry) < risk]
    far = [z for z in ahead if abs(edge(z) - entry) >= risk]
    if far and abs(edge(far[0]) - entry) <= 4.0 * risk:
        t1 = edge(far[0])
        r1 = f"just before the next {word} {far[0]['mid']:.2f} (strength {far[0]['strength']:.0f})"
        if len(far) > 1 and abs(edge(far[1]) - entry) <= 6.0 * risk:
            t2 = edge(far[1])
            r2 = f"just before the following {word} {far[1]['mid']:.2f} (strength {far[1]['strength']:.0f})"
        else:
            t2 = entry + sgn * max(2.5 * risk, abs(t1 - entry) + 0.5 * risk)
            r2 = f"{abs(t2 - entry) / risk:.1f}R - no further {word} within reach"
    elif far:
        t1, r1 = entry + sgn * 2.0 * risk, f"2R - the next {word} ({far[0]['mid']:.2f}) is far away"
        t2 = entry + sgn * 4.0 * risk                 # a target many times the risk away is not a realistic exit
        r2 = f"4R - the next {word} ({far[0]['mid']:.2f}) is too far to plan for"
    else:
        t1, r1 = entry + sgn * 1.5 * risk, f"1.5R - no {word} beyond 1R in range"
        t2, r2 = entry + sgn * 2.5 * risk, "2.5R"
    if sgn * (t2 - t1) <= 0:
        t2 = entry + sgn * max(2.5 * risk, abs(t1 - entry) + 0.5 * risk)
        r2 = "2.5R"
    return {"t1": float(t1), "t2": float(t2), "t1_reason": r1, "t2_reason": r2,
            "hurdles": [{"mid": z["mid"], "strength": z["strength"]} for z in hurdles]}


def _plan(price: float, atr: float, zones: List[dict], trend: float, vol: dict, pa: dict) -> List[dict]:
    buf = max(0.2 * atr, 0.0005 * price)
    cands: List[Tuple[str, str, dict]] = []     # (side, kind, zone)
    sup = sorted([z for z in zones if z["low"] < price and z["strength"] >= 35 and z["dist_atr"] <= 4.0],
                 key=lambda z: z["dist_atr"])
    res = sorted([z for z in zones if z["high"] > price and z["strength"] >= 35 and z["dist_atr"] <= 4.0],
                 key=lambda z: z["dist_atr"])
    for z in sup[:2]:
        cands.append(("long", "pullback", z))
    for z in res[:2]:
        cands.append(("short", "rejection", z))
    brk = [z for z in res if z["strength"] >= 40 and z["dist_atr"] <= 1.5]
    if brk:
        cands.append(("long", "breakout", brk[0]))
    bdn = [z for z in sup if z["strength"] >= 40 and z["dist_atr"] <= 1.5]
    if bdn:
        cands.append(("short", "breakdown", bdn[0]))

    vol_ok = vol.get("available", False)

    # a breakout / breakdown that has ALREADY closed beyond its zone on convincing volume: enter now, not later
    zmap = {z["id"]: z for z in zones}
    seen_side = set()
    for e in sorted(pa["events"], key=lambda ev: (ev["bars_ago"], -ev["quality"])):
        if not e["final"] or e["bars_ago"] > 1 or e["quality"] < 55 or e["zone_id"] not in zmap:
            continue
        if e["name"].startswith("Breakout") and e["bias"] == "bull":
            side_n = "long"
        elif e["name"].startswith("Breakdown") and e["bias"] == "bear":
            side_n = "short"
        else:
            continue
        zz = zmap[e["zone_id"]]
        if side_n in seen_side or zz["strength"] < 40:
            continue
        if side_n == "long" and not (zz["high"] < price <= zz["high"] + 0.9 * atr):
            continue
        if side_n == "short" and not (zz["low"] - 0.9 * atr <= price < zz["low"]):
            continue
        if vol_ok and not (_ok(e["rvol"]) and e["rvol"] >= 1.2):    # a low-volume break is not good enough to act on
            continue
        seen_side.add(side_n)
        cands.append((side_n, "breakout_now", zz))
    setups: List[dict] = []
    for side, kind, z in cands:
        sign = 1 if side == "long" else -1
        if kind == "pullback":
            entry = z["high"] if price > z["high"] else price
            stop = z["low"] - buf
            label = "Buy the retest of broken resistance" if z["flipped"] else "Buy the dip at support"
            stop_reason = f"below the support zone ({z['low']:.2f}) with a {buf:.2f} buffer"
            trigger = (f"Limit buy at {entry:.2f} (top of the zone), or wait for a bullish candle to close "
                       f"inside {z['low']:.2f}-{z['high']:.2f}.")
            elo, ehi = z["low"], z["high"]
        elif kind == "rejection":
            entry = z["low"] if price < z["low"] else price
            stop = z["high"] + buf
            label = "Sell the retest of broken support" if z["flipped"] else "Sell the rejection at resistance"
            stop_reason = f"above the resistance zone ({z['high']:.2f}) with a {buf:.2f} buffer"
            trigger = (f"Limit sell at {entry:.2f} (bottom of the zone), or wait for a bearish candle to close "
                       f"inside {z['low']:.2f}-{z['high']:.2f}.")
            elo, ehi = z["low"], z["high"]
        elif kind == "breakout":
            entry = z["high"] + 0.1 * atr
            stop = z["low"] - buf
            label = "Buy the breakout above resistance"
            stop_reason = f"back below the broken zone ({z['low']:.2f}) - a failed breakout"
            trigger = (f"Buy only after a candle CLOSES above {entry:.2f}; stronger if that bar has 1.3x+ "
                       "average volume. A wick above the zone is not a breakout.")
            elo, ehi = z["high"], entry
        elif kind == "breakout_now":
            entry = price
            if side == "long":
                stop = z["low"] - buf
                label = "Buy the confirmed breakout"
                stop_reason = f"back below the broken zone ({z['low']:.2f}) - a failed breakout"
                trigger = (f"A candle has just closed above {z['high']:.2f}"
                           + (" on above-average volume" if vol_ok else "") + f". Buy near {entry:.2f}; skip it if "
                           f"price runs above {z['high'] + 1.2 * atr:.2f} before you get in.")
                elo, ehi = z["high"], z["high"] + 0.9 * atr
            else:
                stop = z["high"] + buf
                label = "Sell the confirmed breakdown"
                stop_reason = f"back above the broken zone ({z['high']:.2f}) - a failed breakdown"
                trigger = (f"A candle has just closed below {z['low']:.2f}"
                           + (" on above-average volume" if vol_ok else "") + f". Sell near {entry:.2f}; skip it if "
                           f"price falls below {z['low'] - 1.2 * atr:.2f} before you get in.")
                elo, ehi = z["low"] - 0.9 * atr, z["low"]
        else:
            entry = z["low"] - 0.1 * atr
            stop = z["high"] + buf
            label = "Sell the breakdown below support"
            stop_reason = f"back above the broken zone ({z['high']:.2f}) - a failed breakdown"
            trigger = (f"Sell only after a candle CLOSES below {entry:.2f}; stronger if that bar has 1.3x+ "
                       "average volume.")
            elo, ehi = entry, z["low"]
        risk = abs(entry - stop)
        if risk <= 0:
            continue
        tg = _targets(side, entry, risk, zones, atr)
        rr1 = abs(tg["t1"] - entry) / risk
        rr2 = abs(tg["t2"] - entry) / risk
        risk_atr = risk / atr

        # status / readiness
        conf = _confirmation(pa, sign, z) if kind in ("pullback", "rejection") else None
        if kind == "breakout_now":
            status, ready = f"READY - bar closed {'above' if side == 'long' else 'below'} the zone (breakout confirmed)", True
        elif kind in ("pullback", "rejection"):
            inside = z["low"] <= price <= z["high"]
            if conf is not None:
                status, ready = f"READY - {conf['name']} at the zone", True
            elif inside:
                status, ready = "In the zone - wait for a confirming candle to close", False
            elif z["dist_atr"] <= 0.5:
                status, ready = f"Near the zone ({z['dist_atr']:.1f} ATR away) - set an alert", False
            else:
                status, ready = f"Waiting - zone is {z['dist_atr']:.1f} ATR "\
                                f"{'below' if side == 'long' else 'above'} price", False
        else:
            status = f"Waiting for a close {'above' if side == 'long' else 'below'} {entry:.2f}"
            ready = False

        # quality score and checklist
        al = sign * trend / 100.0
        vs = sign * vol["score"] / 100.0 if vol_ok else 0.0
        ps = sign * pa["score"] / 100.0
        q = 30.0 * z["strength"] / 100.0
        q += 20.0 * (al + 1.0) / 2.0
        q += 20.0 * _clip((rr1 - 0.8) / 1.7, 0.0, 1.0)
        q += 15.0 * (vs + 1.0) / 2.0
        q += 15.0 * (ps + 1.0) / 2.0
        if z["dist_atr"] > 3.0:
            q -= 10.0
        if risk_atr > 2.0:
            q -= 15.0
        if conf is not None or kind == "breakout_now":
            q += 8.0
        strong_hurdle = [h for h in tg["hurdles"] if h["strength"] >= 50]
        if strong_hurdle:
            q -= 10.0
        q = float(_clip(q, 0.0, 100.0))
        if rr1 < 1.5:                       # a trade that does not pay well enough is never above grade C
            q = min(q, 54.0)
        grade = "A" if q >= 70 else "B" if q >= 55 else "C" if q >= 40 else "D"
        # what can be acted on NOW ranks above an equally good idea that is still far away
        near_now = status.startswith(("In the zone", "Near the zone"))
        priority = q + (10.0 if ready else 0.0) + (4.0 if near_now else 0.0)
        checks = [
            (f"Zone is strong (strength {z['strength']:.0f}, want 60+)", z["strength"] >= 60),
            ("Trend agrees with the trade direction", al >= 0.25),
            (f"Reward:risk to T1 is {rr1:.1f} (want 1.5+)", rr1 >= 1.5),
            (f"Stop is {risk_atr:.1f} ATR away (want 2.0 or less)", risk_atr <= 2.0),
            ("No strong level blocks the path to T1" if not strong_hurdle else
             f"A strong level ({strong_hurdle[0]['mid']:.2f}, strength {strong_hurdle[0]['strength']:.0f}) "
             "sits between entry and T1", not strong_hurdle),
        ]
        if vol_ok:
            checks.append(("Volume pressure supports the direction", vs >= 0.15))
        else:
            checks.append(("Volume pressure (no volume data for this symbol)", False))
        if kind in ("pullback", "rejection"):
            checks.append(("A confirming candle has closed at the zone", conf is not None))
        elif kind == "breakout_now":
            checks.append((f"A bar has closed {'above' if side == 'long' else 'below'} the zone"
                           + (" on above-average volume" if vol_ok else ""), True))
        else:
            checks.append((f"A bar has closed {'above' if side == 'long' else 'below'} the zone on volume (not yet)", False))
        if z["flipped"]:
            checks.append(("Zone has flipped role (break-and-retest)", True))
        setups.append({
            "side": side, "kind": kind, "label": label, "zone_id": z["id"], "zone_strength": z["strength"],
            "zone_low": z["low"], "zone_high": z["high"], "entry": float(entry), "entry_lo": float(elo),
            "entry_hi": float(ehi), "stop": float(stop), "stop_reason": stop_reason, "t1": tg["t1"], "t2": tg["t2"],
            "t1_reason": tg["t1_reason"], "t2_reason": tg["t2_reason"], "hurdles": tg["hurdles"], "risk": float(risk),
            "risk_pct": float(risk / entry * 100.0), "risk_atr": float(risk_atr), "rr_t1": float(rr1),
            "rr_t2": float(rr2), "status": status, "ready": ready, "trigger": trigger, "quality": q,
            "priority": float(priority), "grade": grade, "checklist": checks,
            "invalidation": f"A close {'below' if side == 'long' else 'above'} {stop:.2f} cancels the idea.",
        })
    setups.sort(key=lambda s: s["priority"], reverse=True)
    return setups


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------
def _context(df: pd.DataFrame, tf: str, daily: Optional[pd.DataFrame], forming: bool, lookback: Optional[int]):
    lb = lookback or LOOKBACK.get(tf, 260)
    atr_full = _atr(df, 14)
    rvol_full = df["Volume"] / df["Volume"].rolling(20).mean().shift(1)
    d = df.tail(lb)
    atr_s = atr_full.reindex(d.index)
    atr_arr = atr_s.bfill().to_numpy(dtype=float)
    rvol_arr = rvol_full.reindex(d.index).fillna(1.0).to_numpy(dtype=float)
    vol_avail = _has_volume(d)
    refs = _ref_points(df, tf, daily, forming)
    zones = _build_zones(d, atr_arr, rvol_arr, refs, vol_avail)
    return d, atr_s, atr_arr, rvol_arr, vol_avail, zones


def _fallback_trend(d: pd.DataFrame, atr_now: float) -> float:
    c = d["Close"]
    e20, e50 = float(_ema(c, 20).iloc[-1]), float(_ema(c, 50).iloc[-1])
    px = float(c.iloc[-1])
    return float(_clip(50.0 * _clip((px - e50) / (2.0 * atr_now), -1, 1) + (50.0 if e20 > e50 else -50.0), -100, 100))


def nearest_levels(df: pd.DataFrame, tf: str = "1d", daily: Optional[pd.DataFrame] = None,
                   forming: bool = False, min_strength: float = 45.0) -> dict:
    """Light version for scanners: nearest support / resistance and the room to the next resistance.
    Only zones of at least `min_strength` count (weak zones are not worth warning about)."""
    df = _prep(df)
    bad = {"ok": False, "next_resistance": None, "next_support": None, "room_atr": NAN, "support_gap_atr": NAN,
           "structure_stop": NAN, "atr": NAN, "price": NAN}
    if df is None or len(df) < MIN_BARS:
        return bad
    d, atr_s, atr_arr, rvol_arr, vol_avail, zones = _context(df, tf, _prep(daily), forming, None)
    atr_now = float(atr_arr[-1])
    price = float(d["Close"].iloc[-1])
    if not (atr_now > 0):
        return bad
    zones = [z for z in zones if z["strength"] >= min_strength]
    res = [z for z in zones if z["high"] > price]          # a zone price is inside counts: room = 0
    sup = [z for z in zones if z["low"] < price]
    nr = min(res, key=lambda z: z["low"]) if res else None
    ns = max(sup, key=lambda z: z["high"]) if sup else None
    buf = max(0.2 * atr_now, 0.0005 * price)
    return {"ok": True, "price": price, "atr": atr_now, "next_resistance": nr, "next_support": ns,
            "room_atr": max(0.0, (nr["low"] - price) / atr_now) if nr else NAN,
            "support_gap_atr": max(0.0, (price - ns["high"]) / atr_now) if ns else NAN,
            "structure_stop": (ns["low"] - buf) if ns else NAN}


def analyze_levels(df: pd.DataFrame, tf: str = "1d", daily: Optional[pd.DataFrame] = None,
                   bias_score: Optional[float] = None, forming: bool = False,
                   lookback: Optional[int] = None) -> dict:
    """Full dashboard analysis. `forming=True` means the last candle is still being built."""
    df = _prep(df)
    if df is None or len(df) < MIN_BARS:
        return {"ok": False, "error": f"Need at least {MIN_BARS} candles (have {0 if df is None else len(df)})."}
    daily = _prep(daily)
    d, atr_s, atr_arr, rvol_arr, vol_avail, zones = _context(df, tf, daily, forming, lookback)
    atr_now = float(atr_arr[-1])
    price = float(d["Close"].iloc[-1])
    if not (atr_now > 0) or not (price > 0):
        return {"ok": False, "error": "Price data is flat or invalid - cannot build levels."}
    trend = float(bias_score) if bias_score is not None and _ok(bias_score) else _fallback_trend(d, atr_now)

    vol = volume_module(d, atr_s, tf, forming, trend)
    pa = price_action_module(d, zones, atr_arr, rvol_arr, vol_avail, trend, forming)
    pb = PROFILE_BARS.get(tf, 120)
    profile = volume_profile(df.tail(pb), 48)
    setups = _plan(price, atr_now, zones, trend, vol, pa)
    primary = next((s for s in setups if s["quality"] >= 40), None)

    sup = sorted([z for z in zones if z["role"] == "support"], key=lambda z: z["dist_atr"])
    res = sorted([z for z in zones if z["role"] == "resistance"], key=lambda z: z["dist_atr"])
    inside = sorted([z for z in zones if z["role"] == "inside"], key=lambda z: -z["strength"])
    bits = []
    if sup:
        s = sup[0]
        bits.append(f"support {s['low']:.2f}-{s['high']:.2f} ({s['grade'].lower()}, {s['strength']:.0f}, "
                    f"{s['dist_atr']:.1f} ATR below)")
    if res:
        r = res[0]
        bits.append(f"resistance {r['low']:.2f}-{r['high']:.2f} ({r['grade'].lower()}, {r['strength']:.0f}, "
                    f"{r['dist_atr']:.1f} ATR above)")
    if inside:
        z = inside[0]
        summary = (f"Price {price:,.2f} is INSIDE a {z['grade'].lower()} zone {z['low']:.2f}-{z['high']:.2f} "
                   f"(strength {z['strength']:.0f}) - a decision area" + (", with " + " and ".join(bits) if bits else "") + ".")
    elif len(bits) == 2:
        summary = f"Price {price:,.2f} sits between " + " and ".join(bits) + "."
    elif bits:
        summary = f"Price {price:,.2f}; nearest " + bits[0] + "."
    else:
        summary = "No clear zones found in the lookback."
    if primary:
        summary += (f" Best setup: {primary['label']} - entry {primary['entry']:.2f}, stop {primary['stop']:.2f}, "
                    f"T1 {primary['t1']:.2f} (R:R {primary['rr_t1']:.1f}), grade {primary['grade']}.")
    else:
        summary += " No setup scores well enough right now - waiting is a valid position."
    return {"ok": True, "tf": tf, "price": price, "atr": atr_now, "asof": d.index[-1], "forming": forming,
            "trend_score": trend, "zones": zones, "supports": sup, "resistances": res, "volume": vol,
            "profile": profile, "price_action": pa, "setups": setups, "primary": primary, "summary": summary,
            "vol_available": vol_avail}
