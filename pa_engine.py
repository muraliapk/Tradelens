"""
Market Lens - strategy engine, part 2: price action.

Pure numpy. Works on the arrays made by vp_engine.arrays(). Nothing here looks at candles after the one being judged.

A single candle is never a signal. A reversal needs a SEQUENCE:
    1. the candle reaches the zone (the level),
    2. a trigger candle shows rejection there (hammer / pin bar, engulfing, strong reversal candle, or a failed break
       - price poked through the level and closed back),
    3. a later candle CONFIRMS by closing beyond the trigger candle's high (or low) without ever closing through the zone.
Breakouts / breakdowns are judged by whether price SUSTAINS beyond the level (closes, not wicks) with supporting candles.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

DEFAULTS = {
    "break_atr": 0.2,       # a close must be this many ATRs beyond the zone to count as a break
    "probe_atr": 0.15,      # a candle "reaches" a zone when its low / high comes within this many ATRs of it
    "deep_atr": 0.5,        # ... and did not go further through it than this (unless it closed back = failed break)
    "vol_min": 1.0,         # confirmation: relative volume at least normal on the confirming candle ...
    "vol_trigger": 1.3,     # ... or clearly high on the trigger candle
    "fb_window": 3,         # a failed break must be reversed within this many candles
}


def _p(params: Optional[dict]) -> dict:
    out = dict(DEFAULTS)
    if params:
        out.update({k: v for k, v in params.items() if k in DEFAULTS})
    return out


def patterns(A: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Candle structures for every candle (each uses only that candle and the one before)."""
    o, h, l, c = A["o"], A["h"], A["l"], A["c"]
    bp, uw, lw, clv, rat = A["body_pct"], A["up_wick"], A["lo_wick"], A["clv"], A["rng_atr"]
    n = len(c)
    if n == 0:
        return {k: np.zeros(0, dtype=bool) for k in ("strong_bull", "strong_bear", "hammer", "shooting", "bull_engulf",
                                                      "bear_engulf", "inside", "doji", "bull_trigger", "bear_trigger")}
    po, pc = np.r_[o[0], o[:-1]], np.r_[c[0], c[:-1]]
    ph, pl = np.r_[h[0], h[:-1]], np.r_[l[0], l[:-1]]
    first = np.arange(n) == 0
    strong_bull = (c > o) & (bp >= 0.6) & (clv >= 0.75) & (rat >= 0.8)
    strong_bear = (c < o) & (bp >= 0.6) & (clv <= 0.25) & (rat >= 0.8)
    hammer = (lw >= 0.55) & (bp <= 0.35) & (clv >= 0.6) & (rat >= 0.5)
    shooting = (uw >= 0.55) & (bp <= 0.35) & (clv <= 0.4) & (rat >= 0.5)
    bull_engulf = (c > o) & (pc < po) & (c >= po) & (o <= pc) & (np.abs(c - o) > np.abs(pc - po)) & ~first
    bear_engulf = (c < o) & (pc > po) & (c <= po) & (o >= pc) & (np.abs(c - o) > np.abs(pc - po)) & ~first
    inside = (h <= ph) & (l >= pl) & ~first
    doji = bp <= 0.1
    return {"strong_bull": strong_bull, "strong_bear": strong_bear, "hammer": hammer, "shooting": shooting,
            "bull_engulf": bull_engulf, "bear_engulf": bear_engulf, "inside": inside, "doji": doji,
            "bull_trigger": hammer | bull_engulf | strong_bull, "bear_trigger": shooting | bear_engulf | strong_bear}


def _name(PA: Dict[str, np.ndarray], j: int, bull: bool) -> str:
    if bull:
        if PA["bull_engulf"][j]:
            return "bullish engulfing"
        if PA["hammer"][j]:
            return "hammer / long lower wick"
        return "strong bullish candle"
    if PA["bear_engulf"][j]:
        return "bearish engulfing"
    if PA["shooting"][j]:
        return "shooting star / long upper wick"
    return "strong bearish candle"


def reversal(A: Dict[str, np.ndarray], PA: Dict[str, np.ndarray], zone: dict, side: str, i: int,
             params: Optional[dict] = None) -> dict:
    """
    Is there a CONFIRMED reversal at this zone as of candle i?  side 'sup' -> bullish reversal at a support zone,
    'res' -> bearish reversal at a resistance zone.

    Returns {ok, trigger_idx, trigger, vol_support, pressure_support, reasons[], missing[]}.
      vol_support       True / False / None (None = no volume data)  - candle volume agrees with the reversal
      pressure_support  True / False / None                          - ESTIMATED buy/sell pressure on the confirming candle agrees
    ok is the price-action part only; the caller combines it with the volume components.
    """
    P = _p(params)
    out = {"ok": False, "trigger_idx": None, "trigger": None, "vol_support": None, "pressure_support": None,
           "reasons": [], "missing": []}
    if i < 3 or i >= A["n"]:
        out["missing"].append("not enough candles yet")
        return out
    bull = side == "sup"
    lo, hi = float(zone["lo"]), float(zone["hi"])
    o, h, l, c, atr = A["o"], A["h"], A["l"], A["c"], A["atr"]
    found = None
    for j in (i - 1, i - 2):
        if j < 1:
            continue
        a_j = atr[j]
        tol, deep = P["probe_atr"] * a_j, P["deep_atr"] * a_j
        name = None
        if bull:
            reached = l[j] <= hi + tol
            if reached and c[j] > lo:
                if l[j] >= lo - deep and PA["bull_trigger"][j]:
                    name = _name(PA, j, True)
                elif l[j] < lo and A["lo_wick"][j] >= 0.4:
                    name = "spring (swept below support, closed back above)"
                else:                                   # failed breakdown over several candles
                    for m in range(max(0, j - P["fb_window"]), j):
                        if c[m] < lo - P["break_atr"] * atr[m]:
                            name = "failed breakdown (closed below support, then back above)"
                            break
        else:
            reached = h[j] >= lo - tol
            if reached and c[j] < hi:
                if h[j] <= hi + deep and PA["bear_trigger"][j]:
                    name = _name(PA, j, False)
                elif h[j] > hi and A["up_wick"][j] >= 0.4:
                    name = "upthrust (poked above resistance, closed back below)"
                else:
                    for m in range(max(0, j - P["fb_window"]), j):
                        if c[m] > hi + P["break_atr"] * atr[m]:
                            name = "failed breakout (closed above resistance, then back below)"
                            break
        if name:
            found = (j, name)
            break
    if found is None:
        out["missing"].append("no trigger candle (rejection / engulfing / failed break) at the zone in the last 2 candles")
        return out
    j, name = found
    out["trigger_idx"], out["trigger"] = j, name
    a_i = atr[i]
    if bull:
        broke = bool(np.any(c[j + 1:i + 1] < lo - P["break_atr"] * a_i))
        confirm = (c[i] > o[i]) and (c[i] > h[j]) and c[i] > lo and not broke
        if not confirm:
            out["missing"].append("waiting for a bullish candle to close above the trigger candle's high %.2f" % h[j])
    else:
        broke = bool(np.any(c[j + 1:i + 1] > hi + P["break_atr"] * a_i))
        confirm = (c[i] < o[i]) and (c[i] < l[j]) and c[i] < hi and not broke
        if not confirm:
            out["missing"].append("waiting for a bearish candle to close below the trigger candle's low %.2f" % l[j])
    if broke:
        out["missing"].append("price already closed through the zone - the reversal failed")
    if not confirm:
        return out
    if A["vol_ok"]:
        rv_i = A["rvol"][i] if np.isfinite(A["rvol"][i]) else 0.0
        rv_j = A["rvol"][j] if np.isfinite(A["rvol"][j]) else 0.0
        out["vol_support"] = bool(rv_i >= P["vol_min"] or rv_j >= P["vol_trigger"])
        out["pressure_support"] = bool(A["buy_frac"][i] >= 0.5) if bull else bool(A["buy_frac"][i] <= 0.5)
        if not out["vol_support"]:
            out["missing"].append("volume is below normal on the trigger and the confirming candle")
        if not out["pressure_support"]:
            out["missing"].append("estimated buy/sell pressure on the confirming candle points the other way")
    out["ok"] = True
    out["reasons"].append("%s at the zone, then a confirming candle closed %s %.2f" % (
        name, "above" if bull else "below", h[j] if bull else l[j]))
    return out


# --------------------------------------------------------------------------
# breakouts / breakdowns
# --------------------------------------------------------------------------
def sustained_beyond(A: Dict[str, np.ndarray], edge: float, direction: int, b: int, i: int) -> bool:
    """Every close from candle b to i is beyond `edge` (direction +1 above, -1 below)."""
    seg = A["c"][b:i + 1]
    if len(seg) == 0:
        return False
    return bool(np.all(seg > edge)) if direction > 0 else bool(np.all(seg < edge))


def break_supported(A: Dict[str, np.ndarray], PA: Dict[str, np.ndarray], direction: int, b: int, i: int) -> dict:
    """After a break at candle b: do the candles up to i support it (no opposite rejection, no fading)?"""
    seg = slice(b, i + 1)
    if direction > 0:
        contra = bool(np.any(PA["shooting"][seg] | PA["bear_engulf"][seg]))
        good = bool(A["clv"][b] >= 0.5 or A["c"][i] > A["c"][b])
        fading = bool(A["c"][i] < A["c"][b] - 0.5 * A["atr"][i])
    else:
        contra = bool(np.any(PA["hammer"][seg] | PA["bull_engulf"][seg]))
        good = bool(A["clv"][b] <= 0.5 or A["c"][i] < A["c"][b])
        fading = bool(A["c"][i] > A["c"][b] + 0.5 * A["atr"][i])
    ok = good and not contra and not fading
    why = []
    if contra:
        why.append("an opposite rejection candle appeared after the break")
    if fading:
        why.append("price is fading back toward the level")
    if not good:
        why.append("the break candle closed weakly and there was no follow-through")
    return {"ok": ok, "contra": contra, "fading": fading, "why": why}


def price_behaviour(A: Dict[str, np.ndarray], lo: float, hi: float, i: int, n: int = 6) -> dict:
    """How price treated a zone over the last n candles: touches, closes inside, rejections (reached but closed away)."""
    a = max(0, i - n + 1)
    h, l, c = A["h"][a:i + 1], A["l"][a:i + 1], A["c"][a:i + 1]
    touch = (h >= lo) & (l <= hi)
    inside = (c >= lo) & (c <= hi)
    rejected = touch & ~inside
    return {"touches": int(touch.sum()), "closes_inside": int(inside.sum()), "rejections": int(rejected.sum()),
            "accepted": bool(inside.sum() >= max(2, n // 2))}


def describe_recent(A: Dict[str, np.ndarray], PA: Dict[str, np.ndarray], i: int, back: int = 3) -> List[str]:
    """Names of the candle structures on the last few candles (newest first)."""
    names = {"strong_bull": "strong bullish candle", "strong_bear": "strong bearish candle", "hammer": "hammer / long lower wick",
             "shooting": "shooting star / long upper wick", "bull_engulf": "bullish engulfing", "bear_engulf": "bearish engulfing",
             "inside": "inside bar", "doji": "doji"}
    out = []
    for j in range(i, max(-1, i - back), -1):
        got = [t for k, t in names.items() if PA[k][j]]
        if got:
            out.append("%s: %s" % ("latest candle" if j == i else "%d candle(s) ago" % (i - j), ", ".join(got)))
    return out


LOADED = True        # last line - if it is missing, the file was cut off while copying
