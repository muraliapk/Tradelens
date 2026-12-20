"""
Market Lens - THE strategy: four parts, 25 marks each, 100 in all.

  1. Candle volume   (25)  DATA1  one closed candle: who was probably more active, buyers or sellers (ESTIMATE), and how
                                  busy the candle was compared with the same time on earlier days.
  2. Price volume    (25)  DATA2  the last 12 sessions' volume by PRICE: which price range trades the most, and whether
                                  buyers or sellers dominate there (ESTIMATE).
  3. Price action    (25)  DATA3  candle patterns confirmed by the next candle, structure, break / sustain / failed break.
  4. Support / resistance (25)    SAFETY: the day's four lines from daylevels.py - is price at a buyer-dominant support
                                  (or seller-dominant resistance), is there room to the target, is the stop sensible.

  80+ marks  -> the idea is recorded as a SUGGESTION (nothing is executed).
  90+ marks  -> the idea is EXECUTED (recorded as a running call: entry, stop-loss, targets are followed).
Both limits can be changed in the app (defaults 80 and 90).

Every mark is earned by a visible rule; the marks of both sides (buy and sell) are worked out and the stronger side has to
lead clearly, otherwise nothing is suggested.  Hard safety checks (a stop that is far too tight / wide, no room before
the next line, a market that is closed / too early / too late / stale) block a suggestion whatever the marks are.

ESTIMATE: Yahoo gives no bid / ask or trade-by-trade data. "Buyers / sellers" here is a statistical guess from each candle's
move, where it closed in its range, and its volume. It is always called "est." Indices (Nifty, Bank Nifty) have no volume on
Yahoo; a clearly labelled ETF volume PROXY is used when it can be fetched, otherwise the volume parts earn very little and
no suggestion can reach 80.

Nothing here has been proven profitable. The marks are rule-based weights, not probabilities.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import advisor as AD
import chain as CH
import daylevels as DL
import engine as E
import pa_engine as PAE
import vp_engine as VP

DEFAULTS = {
    "suggest": 80.0,           # marks needed for a suggestion
    "execute": 90.0,           # marks needed for execution
    "lead": 12.0,              # the stronger side must beat the other side by this many marks
    "first_entry": "09:45", "last_entry": "14:45",
    "stop_pad_atr": 0.15, "stop_min_atr": 0.3, "stop_max_atr": 2.5,
    "room_min_r": 0.8,         # the next line must be at least this many R away (R = the risk of the trade)
    "rr_min": 1.2,             # reward to Target 1, in R
    "t1_cap_r": 2.5, "t2_r": 3.0, "t2_cap_r": 6.0,
    "chase_atr": 0.3,
    "profile_sessions": 12,
}
PROXY = {"NIFTY 50": "NIFTYBEES", "BANK NIFTY": "BANKBEES"}
INDEX_NAMES = ("NIFTY 50", "BANK NIFTY", "NIFTY", "BANKNIFTY")
PARTS = ("Candle volume", "Price volume", "Price action", "Support / resistance")
TF_MIN = {"5m": 5, "15m": 15, "1h": 60}
INTRADAY = ("5m", "15m", "1h")


def params_with(p: Optional[dict] = None) -> dict:
    out = {}
    for m in (VP, PAE):
        out.update(m.DEFAULTS)
    out.update(DEFAULTS)
    if p:
        out.update({k: v for k, v in p.items() if v is not None})
    return out


def _c01(x: float) -> float:
    return 0.0 if not math.isfinite(x) else max(0.0, min(1.0, x))


def _m(x: float) -> str:
    """Marks as text: 80 or 79.8 (never rounds 79.8 up to 80)."""
    x = round(float(x), 1)
    return "%d" % x if abs(x - round(x)) < 0.05 else "%.1f" % x


def _hm(text: str) -> int:
    h, m = str(text).split(":")[:2]
    return int(h) * 60 + int(m)


def _grade(score: float) -> str:
    return "A+" if score >= 90 else "A" if score >= 80 else "B" if score >= 70 else "C" if score >= 60 else "D"


def _is_index(symbol: str) -> bool:
    return symbol.upper().strip() in INDEX_NAMES or symbol.startswith("^")


# --------------------------------------------------------------------------
# context (computed once per table of closed candles)
# --------------------------------------------------------------------------
def prepare(df: pd.DataFrame, tf: str = "15m", params: Optional[dict] = None, volume_ok: Optional[bool] = None,
            vol_source: str = "") -> dict:
    P = params_with(params)
    tbl = VP.candle_table(df, P, volume_ok)
    A = VP.arrays(tbl)
    PA = PAE.patterns(A)
    ema = pd.Series(A["c"]).ewm(span=20, adjust=False).mean().to_numpy() if A["n"] else np.zeros(0)
    return {"tbl": tbl, "A": A, "PA": PA, "ema": ema, "P": P, "tf": tf, "vol_source": vol_source, "vol_ok": A["vol_ok"]}


def bar_end(ts, tf: str) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    end = ts + pd.Timedelta(minutes=TF_MIN.get(tf, 15))
    close = ts.normalize() + pd.Timedelta(hours=15, minutes=30)
    return min(end, close) if ts < close else end


def _row(what: str, pts: float, mx: float, note: str) -> dict:
    return {"what": what, "pts": round(float(pts), 1), "max": mx, "note": note}


# --------------------------------------------------------------------------
# part 1 - candle volume (DATA1)
# --------------------------------------------------------------------------
def part_candle(ctx: dict, i: int, sgn: int) -> dict:
    A, vol_ok = ctx["A"], ctx["vol_ok"]
    word = "buying" if sgn > 0 else "selling"
    rows = []
    bf = float(A["buy_frac"][i])
    toward = sgn * (bf - 0.5) * 2.0
    a = 8.0 * _c01(toward / 0.5)
    rows.append(_row("Last candle: est. %s pressure" % word, a, 8,
                     "est. buyers %.0f%% / sellers %.0f%% of this candle's volume (estimate from the move and where it closed); "
                     "body %.0f%% of the range, closed at %.0f%% of its range" % (
                         bf * 100, (1 - bf) * 100, A["body_pct"][i] * 100, A["clv"][i] * 100)))
    lo = max(0, i - 2)
    if vol_ok and A["v"][lo:i + 1].sum() > 0:
        share3 = sgn * float(A["est_delta"][lo:i + 1].sum() / A["v"][lo:i + 1].sum())
        basis = "volume-weighted"
    else:
        share3 = sgn * float(np.mean(A["pressure"][lo:i + 1]))
        basis = "price-only (no volume)"
    b = 6.0 * _c01(share3 / 0.3)
    rows.append(_row("Last 3 candles: est. net %s" % word, b, 6,
                     "est. net %s share of the last 3 candles %+.0f%% (%s)" % (word, share3 * 100, basis)))
    if vol_ok:
        rv = [float(A["rvol"][j]) for j in (i, i - 1) if j >= 0 and np.isfinite(A["rvol"][j])]
        rvm = max(rv) if rv else 0.0
        c = 6.0 * _c01((rvm - 0.8) / 0.9)
        rows.append(_row("Volume expansion", c, 6, "relative volume %.2fx (this time of day vs earlier days; 1.0x = normal)" % rvm))
    else:
        c = 0.0
        rows.append(_row("Volume expansion", 0, 6, "no volume data for this symbol - cannot be measured"))
    rj = max([sgn * int(A["rej"][j]) for j in (i, i - 1) if j >= 0] + [0])
    aj = max([sgn * int(A["absorb"][j]) for j in (i, i - 1) if j >= 0] + [0])
    d = (3.0 if rj > 0 else 0.0) + (2.0 if (aj > 0 and vol_ok) else 0.0)
    rows.append(_row("Rejection / absorption", d, 5,
                     ("wick rejection against the other side" if rj > 0 else "no wick rejection")
                     + ("; heavy volume absorbed by the " + ("buyers" if sgn > 0 else "sellers") + " (est.)" if aj > 0 and vol_ok else "")))
    pts = a + b + c + d
    text = "Candle %s: %s" % (ctx["A"]["idx"][i].strftime("%H:%M"), ctx["tbl"]["read"].iloc[i])
    return {"name": PARTS[0], "pts": round(pts, 1), "max": 25, "rows": rows, "text": text}


# --------------------------------------------------------------------------
# part 2 - price volume (DATA2)
# --------------------------------------------------------------------------
def make_profile(ctx: dict, i: int) -> dict:
    A, P = ctx["A"], ctx["P"]
    a = VP.session_start_index(A, i, P["profile_sessions"])
    atr = float(A["atr"][i])
    return VP.volume_profile_arr(A, a, i, P, A["vol_ok"], atr_ref=atr if atr > 0 else None)


def part_price_volume(ctx: dict, i: int, sgn: int, prof: dict) -> dict:
    A, vol_ok = ctx["A"], ctx["vol_ok"]
    atr, price = float(A["atr"][i]), float(A["c"][i])
    rows = []
    if not prof.get("ok") or not atr > 0:
        return {"name": PARTS[1], "pts": 0.0, "max": 25, "rows": [_row("Volume by price", 0, 25, "not enough candles to build the profile")],
                "text": "Price volume: not enough candles."}
    zlo, zhi = (price - 0.6 * atr, price + 0.2 * atr) if sgn > 0 else (price - 0.2 * atr, price + 0.6 * atr)
    st = VP.zone_stats(prof, zlo, zhi)
    share = st["buy_share"] if sgn > 0 else st["sell_share"]
    who = "buyers" if sgn > 0 else "sellers"
    if share is None:
        a = 0.0
        note = "no volume data - dominance cannot be estimated"
    else:
        a = 10.0 * _c01((share - 0.5) / 0.15) * max(0.4, min(1.0, st["density"] / 1.2))
        note = "in the price range just %s the price, est. %s %.0f%% of the volume (estimate); this range is %.1fx as busy as a typical price level" % (
            "below" if sgn > 0 else "above", who, share * 100, st["density"])
    rows.append(_row("Dominance at this price", a, 10, note))
    node = None
    best = 1e9
    for z in prof["hvn"]:
        dist = (price - z["hi"]) if sgn > 0 else (z["lo"] - price)       # long: node must be below / at price; short: above / at price
        if -0.2 * atr <= dist <= 1.2 * atr and dist < best:
            node, best = z, dist
    if node is not None:
        edge = node["lo"] if sgn > 0 else node["hi"]
        beyond = sum(1 for j in (i, i - 1, i - 2) if j >= 0 and (A["c"][j] > edge if sgn > 0 else A["c"][j] < edge))
        b = 8.0 * beyond / 3.0
        nb = "high-volume node %.2f - %.2f; %d of the last 3 closes are %s it (acceptance)" % (
            node["lo"], node["hi"], beyond, "above" if sgn > 0 else "below")
    else:
        poc = prof["poc"]
        ok = (price > poc) if sgn > 0 else (price < poc)
        b = 4.0 if ok else 0.0
        nb = "no high-volume node close by; price is %s the most-traded price %.2f" % ("above" if ok == (sgn > 0) else "below", poc)
    if not vol_ok:
        b *= 0.5
    rows.append(_row("Acceptance of price", b, 8, nb))
    ahead = [z for z in prof["hvn"] if ((z["lo"] > price + 0.3 * atr) if sgn > 0 else (z["hi"] < price - 0.3 * atr))]
    if ahead:
        z0 = min(ahead, key=lambda z: abs(z["price"] - price))
        dist = ((z0["lo"] - price) if sgn > 0 else (price - z0["hi"])) / atr
        c = 7.0 * _c01(dist / 1.5)
        nc = "next busy price area %.2f is %.1f ATR away; thin volume between (a thin area lets price move quickly)" % (z0["price"], dist)
    else:
        c = 7.0
        nc = "no high-volume node ahead inside the profile range"
    if not vol_ok:
        c *= 0.5
    rows.append(_row("Clear path (thin volume ahead)", c, 7, nc))
    pts = a + b + c
    text = ("Price volume: most traded price %.2f, value area %.2f - %.2f (70%% of volume). %s" % (
        prof["poc"], prof["val"], prof["vah"], note))
    return {"name": PARTS[1], "pts": round(pts, 1), "max": 25, "rows": rows, "text": text,
            "poc": prof["poc"], "val": prof["val"], "vah": prof["vah"], "share": share, "density": st["density"]}


# --------------------------------------------------------------------------
# part 3 - price action (DATA3)
# --------------------------------------------------------------------------
def find_trigger(ctx: dict, i: int, sgn: int) -> Optional[dict]:
    """The trigger candle (one of the last two) for this side: a pattern, a sweep, a failed break or a held breakout."""
    A, PA = ctx["A"], ctx["PA"]
    best = None
    for j in (i - 1, i - 2):
        if j < 4:
            continue
        name, q = None, 0.0
        lo_j, hi_j, atr = A["l"][j], A["h"][j], float(A["atr"][j])
        if sgn > 0:
            if PA["bull_engulf"][j]:
                name, q = "bullish engulfing", 8.0
            elif PA["hammer"][j]:
                name, q = "hammer (lower-wick rejection)", 7.0
            elif PA["strong_bull"][j]:
                name, q = "strong bullish candle", 6.0
            prior = float(A["l"][max(0, j - 8):j].min())
            if lo_j < prior and A["c"][j] > prior and A["lo_wick"][j] >= 0.35 and q < 8.0:
                name, q = "spring (swept the recent low and closed back above)", 8.0
            for m in range(max(8, j - 3), j):                       # a close below the low of the 8 candles before it ...
                ref = float(A["l"][m - 8:m].min())
                if A["c"][m] < ref - 0.2 * atr and A["c"][j] > ref:        # ... and a close back above it within 3 candles
                    name, q = "failed breakdown (closed below the recent low, then back above)", 9.0
        else:
            if PA["bear_engulf"][j]:
                name, q = "bearish engulfing", 8.0
            elif PA["shooting"][j]:
                name, q = "shooting star (upper-wick rejection)", 7.0
            elif PA["strong_bear"][j]:
                name, q = "strong bearish candle", 6.0
            prior = float(A["h"][max(0, j - 8):j].max())
            if hi_j > prior and A["c"][j] < prior and A["up_wick"][j] >= 0.35 and q < 8.0:
                name, q = "upthrust (poked above the recent high and closed back below)", 8.0
            for m in range(max(8, j - 3), j):
                ref = float(A["h"][m - 8:m].max())
                if A["c"][m] > ref + 0.2 * atr and A["c"][j] < ref:
                    name, q = "failed breakout (closed above the recent high, then back below)", 9.0
        if name and (best is None or q > best["q"]):
            best = {"j": j, "q": q, "name": name, "kind": "reversal"}
    if best is None and i >= 25:                                     # a held breakout / breakdown (continuation)
        hh = float(A["h"][i - 22:i - 1].max())
        ll = float(A["l"][i - 22:i - 1].min())
        if sgn > 0 and A["c"][i] > hh and A["c"][i - 1] > hh:
            best = {"j": i - 1, "q": 6.0, "name": "breakout above the 20-candle high, held for 2 closes", "kind": "breakout"}
        if sgn < 0 and A["c"][i] < ll and A["c"][i - 1] < ll:
            best = {"j": i - 1, "q": 6.0, "name": "breakdown below the 20-candle low, held for 2 closes", "kind": "breakout"}
    return best


def _structure(ctx: dict, i: int, sgn: int):
    A, k = ctx["A"], 2
    arr = A["l"] if sgn > 0 else A["h"]
    sw = []
    for j in range(max(k, i - 40), i - k + 1):
        win = arr[j - k:j + k + 1]
        if (sgn > 0 and arr[j] == win.min()) or (sgn < 0 and arr[j] == win.max()):
            sw.append(float(arr[j]))
    step = len(sw) >= 2 and ((sgn > 0 and sw[-1] > sw[-2]) or (sgn < 0 and sw[-1] < sw[-2]))
    ema_ok = bool(A["c"][i] > ctx["ema"][i]) if sgn > 0 else bool(A["c"][i] < ctx["ema"][i])
    return (3.0 if step else 0.0) + (2.0 if ema_ok else 0.0), step, ema_ok


def part_price_action(ctx: dict, i: int, sgn: int, trig: Optional[dict]) -> dict:
    A = ctx["A"]
    rows = []
    confirmed = False
    if trig is None:
        rows.append(_row("Pattern", 0, 9, "no pattern (rejection, engulfing, failed break, held breakout) in the last 2 candles"))
        rows.append(_row("Confirmation", 0, 8, "nothing to confirm - a single candle is never a signal"))
    else:
        j = trig["j"]
        edge = A["h"][j] if sgn > 0 else A["l"][j]
        through = (np.min(A["c"][j + 1:i + 1]) <= A["l"][j]) if sgn > 0 else (np.max(A["c"][j + 1:i + 1]) >= A["h"][j])
        withc = (A["c"][i] > A["o"][i]) if sgn > 0 else (A["c"][i] < A["o"][i])
        beyond = (A["c"][i] > edge) if sgn > 0 else (A["c"][i] < edge)
        confirmed = bool(withc and beyond and not through)
        c_pts = (8.0 if A["body_pct"][i] >= 0.4 else 5.0) if confirmed else 0.0
        a_pts = trig["q"] if confirmed else 0.4 * trig["q"]
        rows.append(_row("Pattern", a_pts, 9, "%s at %s" % (trig["name"], A["idx"][j].strftime("%H:%M"))
                         + ("" if confirmed else " - not confirmed yet, so only part of the marks")))
        if confirmed:
            rows.append(_row("Confirmation", c_pts, 8, "candle %s closed %s the trigger candle's %s (%.2f)" % (
                A["idx"][i].strftime("%H:%M"), "above" if sgn > 0 else "below", "high" if sgn > 0 else "low", edge)))
        else:
            why = "a candle has to close %s the trigger candle's %s (%.2f) without closing through its other end" % (
                "above" if sgn > 0 else "below", "high" if sgn > 0 else "low", edge)
            rows.append(_row("Confirmation", 0, 8, "waiting: " + why))
    s_pts, step, ema_ok = _structure(ctx, i, sgn)
    shift = bool(trig is not None and confirmed and any(w in trig["name"] for w in ("failed", "spring", "upthrust")))
    if shift and not step:
        s_pts += 3.0                                           # a failed break / spring changes the structure by itself
    if not ema_ok and shift and abs(float(A["c"][i] - ctx["ema"][i])) >= 1.0 * float(A["atr"][i]):
        s_pts += 1.0                                           # reversal with room back to the 20-candle average
    rows.append(_row("Structure", s_pts, 5, "%s%s; price %s its 20-candle average" % (
        ("higher lows" if sgn > 0 else "lower highs") if step else "no " + ("higher lows" if sgn > 0 else "lower highs") + " yet",
        " (a failed break has shifted the structure)" if shift and not step else "",
        "above" if (ema_ok and sgn > 0) or (not ema_ok and sgn < 0) else "below")))
    d, dnote = 0.0, "no failed break, held breakout or sustained close"
    if trig is not None and confirmed:
        j = trig["j"]
        held = int(np.sum(A["c"][j + 1:i + 1] > A["h"][j])) if sgn > 0 else int(np.sum(A["c"][j + 1:i + 1] < A["l"][j]))
        if "failed" in trig["name"] or trig["kind"] == "breakout" or "spring" in trig["name"] or "upthrust" in trig["name"]:
            d, dnote = 3.0, "a failed break / spring or a held breakout confirms the side"
        elif held >= 2:
            d, dnote = 3.0, "price has closed beyond the trigger candle for %d candles in a row (sustained)" % held
    rows.append(_row("Break / sustain / failed break", d, 3, dnote))
    pts = sum(r["pts"] for r in rows)
    text = "Price action: " + ("%s, %s" % (trig["name"], "confirmed" if confirmed else "NOT confirmed yet") if trig else "no confirmed pattern")
    return {"name": PARTS[2], "pts": round(pts, 1), "max": 25, "rows": rows, "text": text, "confirmed": confirmed,
            "trigger": trig["name"] if trig else None}


# --------------------------------------------------------------------------
# the plan (entry / stop / targets) and part 4 - support / resistance (safety)
# --------------------------------------------------------------------------
def make_plan(ctx: dict, i: int, sgn: int, trig: Optional[dict], lv: Dict[str, Optional[dict]]) -> dict:
    A, P = ctx["A"], ctx["P"]
    atr = float(A["atr"][i])
    entry = float(A["c"][i])
    pad = P["stop_pad_atr"] * atr
    lows = [A["l"][i], A["l"][i - 1]] + ([A["l"][trig["j"]]] if trig else [])
    highs = [A["h"][i], A["h"][i - 1]] + ([A["h"][trig["j"]]] if trig else [])
    s1, r1 = lv.get("S1"), lv.get("R1")
    stop_reason = "beyond the low of the trigger / last candles" if sgn > 0 else "beyond the high of the trigger / last candles"
    if sgn > 0:
        stop = min(lows) - pad
        if s1 is not None and s1["lo"] < min(lows) and min(lows) - s1["lo"] <= 0.5 * atr:
            stop, stop_reason = s1["lo"] - pad, "just below support S1 (%.2f)" % s1["price"]
    else:
        stop = max(highs) + pad
        if r1 is not None and r1["hi"] > max(highs) and r1["hi"] - max(highs) <= 0.5 * atr:
            stop, stop_reason = r1["hi"] + pad, "just above resistance R1 (%.2f)" % r1["price"]
    if P.get("chain"):                                   # NIFTY / BANK NIFTY with a fresh option-chain file: stop and targets from the chain
        return CH.build_plan(P["chain"], sgn, entry, atr, float(stop), P)
    risk = abs(entry - stop)
    plan = {"entry": entry, "stop": float(stop), "risk": float(risk), "t1": None, "t2": None, "rr1": None, "rr2": None,
            "stop_reason": stop_reason, "t1_reason": "", "t2_reason": "", "veto": [], "notes": []}
    if not risk > 0 or not atr > 0:
        plan["veto"].append("no usable stop distance")
        return plan
    if risk < P["stop_min_atr"] * atr:
        plan["veto"].append("the stop would be only %.2f ATR away - ordinary noise would hit it" % (risk / atr))
    if risk > P["stop_max_atr"] * atr:
        plan["veto"].append("the stop would be %.1f ATR away - too wide to be a safe trade" % (risk / atr))
    ahead = [lv.get(n) for n in (("R1", "R2") if sgn > 0 else ("S1", "S2"))]
    ahead = [z for z in ahead if z is not None and ((z["lo"] > entry) if sgn > 0 else (z["hi"] < entry))]
    t1 = None
    if ahead:
        edge = ahead[0]["lo"] if sgn > 0 else ahead[0]["hi"]
        if abs(edge - entry) < P["room_min_r"] * risk:
            plan["veto"].append("the next %s (%s %.2f) is only %.1fR away - not enough room (needs %.1fR)" % (
                "resistance" if sgn > 0 else "support", ahead[0]["label"], ahead[0]["price"], abs(edge - entry) / risk, P["room_min_r"]))
        t1 = entry + sgn * min(abs(edge - entry), P["t1_cap_r"] * risk)
        plan["t1_reason"] = ("the next %s %s (%.2f)" % ("resistance" if sgn > 0 else "support", ahead[0]["label"], ahead[0]["price"])
                             if abs(edge - entry) <= P["t1_cap_r"] * risk else
                             "%.1fR from the entry (nearer than %s %.2f)" % (P["t1_cap_r"], ahead[0]["label"], ahead[0]["price"]))
    else:
        t1 = entry + sgn * 1.5 * risk
        plan["t1_reason"] = "1.5R from the entry (no %s line ahead - this is not a market level)" % ("resistance" if sgn > 0 else "support")
    t2 = None
    if len(ahead) > 1:
        e2 = ahead[1]["lo"] if sgn > 0 else ahead[1]["hi"]
        if (sgn > 0 and e2 > t1 + 0.25 * atr) or (sgn < 0 and e2 < t1 - 0.25 * atr):
            t2 = entry + sgn * min(abs(e2 - entry), P["t2_cap_r"] * risk)
            plan["t2_reason"] = "the second %s %s (%.2f)" % ("resistance" if sgn > 0 else "support", ahead[1]["label"], ahead[1]["price"])
    if t2 is None:
        t2 = entry + sgn * max(P["t2_r"] * risk, abs(t1 - entry) + risk)
        plan["t2_reason"] = "%.0fR from the entry" % P["t2_r"]
    plan["t1"], plan["t2"] = float(t1), float(t2)
    plan["rr1"], plan["rr2"] = abs(t1 - entry) / risk, abs(t2 - entry) / risk
    if plan["rr1"] < P["rr_min"] and not plan["veto"]:
        plan["veto"].append("reward to Target 1 is only %.2fR (needs %.1fR)" % (plan["rr1"], P["rr_min"]))
    return plan


def part_sr(ctx: dict, i: int, sgn: int, plan: dict, lv: Dict[str, Optional[dict]], has_levels: bool) -> dict:
    A = ctx["A"]
    atr, entry = float(A["atr"][i]), plan["entry"]
    rows = []
    base = lv.get("S1") if sgn > 0 else lv.get("R1")
    opp = lv.get("R1") if sgn > 0 else lv.get("S1")
    nm_base, nm_opp = ("S1", "R1") if sgn > 0 else ("R1", "S1")
    if plan.get("chain") is not None:                    # index with an option chain: room is measured to the OI wall the targets use
        opp = plan.get("ahead_zone")
        nm_opp = (opp or {}).get("label", "OI wall")
    who = "buyer" if sgn > 0 else "seller"
    if not has_levels or base is None:
        rows.append(_row("At a %s-dominant %s" % (who, "support" if sgn > 0 else "resistance"), 0, 8,
                         "no valid %s line below / above price right now" % ("support" if sgn > 0 else "resistance")))
    else:
        near_edge = (min(A["l"][i], A["l"][i - 1]) - base["hi"]) if sgn > 0 else (base["lo"] - max(A["h"][i], A["h"][i - 1]))
        held = (entry >= base["lo"] - 0.2 * atr) if sgn > 0 else (entry <= base["hi"] + 0.2 * atr)
        q = _c01(base["strength"] / 70.0)
        if base.get("weak"):
            q *= 0.6
        if base.get("share") is not None and base["share"] < 0.5:
            q *= 0.7
        if not held:
            a, where = 0.0, "price is %s %s - the %s did not hold" % ("below" if sgn > 0 else "above", nm_base, "support" if sgn > 0 else "resistance")
        elif near_edge / atr <= 0.8:
            a, where = 8.0 * q, "price touched / is at %s" % nm_base
        elif near_edge / atr <= 2.0:
            a, where = 4.0 * q, "price is close to %s (%.1f ATR away)" % (nm_base, near_edge / atr)
        else:
            a, where = 1.5, "price is far from %s (%.1f ATR)" % (nm_base, near_edge / atr)
        rows.append(_row("At a %s-dominant %s" % (who, "support" if sgn > 0 else "resistance"), a, 8,
                         "%s %.2f (%s; %s; evidence %.0f/100); %s" % (nm_base, base["price"], base["source"], base["dominance"], base["strength"], where)))
    risk = plan["risk"]
    if opp is not None and risk > 0:
        gap = ((opp["lo"] - entry) if sgn > 0 else (entry - opp["hi"]))
        rr_line = gap / risk
        b = 7.0 * _c01((rr_line - 0.8) / 1.7) if gap > 0 else 0.0
        rows.append(_row("Room to the next line", b, 7, "%s %.2f is %.1fR from the entry" % (nm_opp, opp["price"], max(rr_line, 0.0))))
        head = gap / atr
        d = 4.0 if head >= 1.2 else 2.0 if head >= 0.6 else 0.0
        rows.append(_row("Not right under %s" % ("resistance" if sgn > 0 else "support"), d, 4, "%.1f ATR of free space before %s" % (max(head, 0.0), nm_opp)))
    else:
        if plan.get("chain") is not None:
            what = "key %s OI wall" % ("call" if sgn > 0 else "put")
        else:
            what = "%s line" % ("resistance" if sgn > 0 else "support")
        rows.append(_row("Room to the next line", 4, 7, "no %s in range - room cannot be measured, so only part of the marks" % what))
        rows.append(_row("Not right under %s" % ("resistance" if sgn > 0 else "support"), 3, 4, "no line ahead"))
    ra = risk / atr if atr > 0 else 0.0
    c = 6.0 if 0.5 <= ra <= 1.8 else 3.0 if (0.3 <= ra < 0.5 or 1.8 < ra <= 2.5) else 0.0
    if plan.get("chain") is not None:                    # the chain stop is wide on purpose (behind a wall / above the noise floor)
        c = 6.0 if plan.get("chain_stop_ok") else 3.0
    rows.append(_row("Stop-loss distance", c, 6, "stop %.2f is %.2f ATR from the entry, %s" % (plan["stop"], ra, plan["stop_reason"])))
    pts = sum(r["pts"] for r in rows)
    text = "Support / resistance: " + ("; ".join("%s %.2f" % (n, lv[n]["price"]) for n in ("S2", "S1", "R1", "R2") if lv.get(n)) or "no valid lines")
    return {"name": PARTS[3], "pts": round(pts, 1), "max": 25, "rows": rows, "text": text}


# --------------------------------------------------------------------------
# one side / the decision at one candle
# --------------------------------------------------------------------------
def score_side(ctx: dict, i: int, sgn: int, lv: dict, has_levels: bool, prof: Optional[dict] = None, quick: bool = False) -> Optional[dict]:
    """The four parts for one side. quick=True stops early (returns None) when 80 marks are already out of reach."""
    P = ctx["P"]
    p1 = part_candle(ctx, i, sgn)
    trig = find_trigger(ctx, i, sgn)
    p3 = part_price_action(ctx, i, sgn, trig)
    if quick and p1["pts"] + p3["pts"] + 50.0 < P["suggest"]:
        return None
    prof = prof if prof is not None else make_profile(ctx, i)
    p2 = part_price_volume(ctx, i, sgn, prof)
    plan = make_plan(ctx, i, sgn, trig, lv)
    p4 = part_sr(ctx, i, sgn, plan, lv, has_levels)
    parts = [p1, p2, p3, p4]
    total = round(sum(p["pts"] for p in parts), 1)
    return {"side": "long" if sgn > 0 else "short", "total": total, "parts": parts, "plan": plan, "trigger": trig}


def decide_at(ctx: dict, i: int, lv: Dict[str, Optional[dict]], has_levels: bool = True, quick: bool = False) -> dict:
    """Both sides at candle i. Returns {best, other, action: 'EXECUTE' | 'SUGGEST' | 'NONE', reasons[], long, short}.
    No clock rules here (the caller adds them); uses only candles up to i."""
    P, A = ctx["P"], ctx["A"]
    out = {"i": i, "action": "NONE", "best": None, "other": None, "long": None, "short": None, "reasons": [], "veto": []}
    if i < 30 or not float(A["atr"][i]) > 0:
        out["reasons"].append("not enough candles yet")
        return out
    if quick:                                  # cheap pre-check (parts 1 and 3 only): if neither side can reach the level, stop here
        pot = []
        for sgn in (1, -1):
            pot.append(part_candle(ctx, i, sgn)["pts"] + part_price_action(ctx, i, sgn, find_trigger(ctx, i, sgn))["pts"] + 50.0)
        if max(pot) < P["suggest"]:
            out["reasons"].append("neither side can reach %s marks" % _m(P["suggest"]))
            return out
    prof = make_profile(ctx, i)
    sides = {}
    for sgn in (1, -1):
        sides["long" if sgn > 0 else "short"] = score_side(ctx, i, sgn, lv, has_levels, prof)
    out["long"], out["short"] = sides["long"], sides["short"]
    cand = [s for s in sides.values() if s is not None]
    if not cand:
        out["reasons"].append("neither side can reach %s marks" % _m(P["suggest"]))
        return out
    cand.sort(key=lambda s: -s["total"])
    best = cand[0]
    other = cand[1] if len(cand) > 1 else None
    out["best"], out["other"] = best, other
    if best["total"] < P["suggest"]:
        out["reasons"].append("short of the %s marks needed for a suggestion" % _m(P["suggest"]))
        return out
    if other is not None and best["total"] - other["total"] < P["lead"]:
        out["reasons"].append("signals conflict: buy side %s vs sell side %s marks - the stronger side must lead by %s" % (
            _m(sides["long"]["total"]), _m(sides["short"]["total"]), _m(P["lead"])))
        return out
    if best["plan"]["veto"]:
        out["veto"] = list(best["plan"]["veto"])
        out["reasons"].append("safety check failed: " + best["plan"]["veto"][0])
        return out
    out["action"] = "EXECUTE" if best["total"] >= P["execute"] else "SUGGEST"
    return out


# --------------------------------------------------------------------------
# text for the screen
# --------------------------------------------------------------------------
def scorecard_rows(side_res: dict) -> List[dict]:
    rows = []
    for p in side_res["parts"]:
        for r in p["rows"]:
            ratio = r["pts"] / r["max"] if r["max"] else 0.0
            rows.append({"aspect": "%s - %s" % (p["name"], r["what"]), "status": "pass" if ratio >= 0.7 else "warn" if ratio >= 0.4 else "fail",
                         "note": r["note"], "pts": r["pts"], "max": r["max"]})
    return rows


def _data_texts(side_res: dict) -> dict:
    t = {p["name"]: p["text"] for p in side_res["parts"]}
    return {"DATA1": t[PARTS[0]], "DATA2": t[PARTS[1]], "DATA3": t[PARTS[2]], "SR": t[PARTS[3]]}


def _side_words(side: str) -> dict:
    return AD._side_words(side)


# --------------------------------------------------------------------------
# the entry point the app / scanner / back-test call (same result shape as the old advisor.evaluate)
# --------------------------------------------------------------------------
def _frame_with_volume(raw_tf: pd.DataFrame, proxy: Optional[pd.DataFrame], symbol: str):
    """The frame + a label when a volume PROXY had to be borrowed (indices have no volume on Yahoo)."""
    df = VP.prepare(raw_tf)
    if len(df) and not VP.has_volume(df) and proxy is not None and len(proxy):
        df2, share = VP.attach_proxy_volume(df, proxy)
        if share >= 0.5:
            return df2, "PROXY - the volume of %s (an index ETF) stands in; it is not the index's own volume" % PROXY.get(symbol.upper(), "an ETF")
    return df, ""


def evaluate(symbol: str, tf: str, raw: Dict[str, pd.DataFrame], bench_raw=None, now=None, capital: float = 100000.0,
             risk_pct: float = 1.0, block_reason: Optional[str] = None, min_score: Optional[float] = None, fast: bool = False,
             params: Optional[dict] = None, gates: bool = True, mode: str = "intraday") -> dict:
    """
    raw: {tf: frame (may end with a forming candle), "1d": daily, "_proxy": volume proxy frame for an index (optional)}.
    mode "intraday": normal scan. mode "btst": end-of-day check (needs the day to be (nearly) complete; no upper time limit).
    gates=False skips the clock / freshness rules (used for the watch-list ranking and the on-screen read-out).
    action: CLOSED / WAIT / NO_TRADE / SUGGEST (80+) / ENTER_NOW (90+, executed).
    """
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    P = params_with(params)
    if min_score:
        P["suggest"] = float(min_score)
    if mode == "btst":                                   # the end-of-day check does not use the intraday option-chain file
        P.pop("chain", None)
        P["chain_required"] = False
    res = AD._base(symbol, tf, now)
    res.update(min_score=P["suggest"], execute_at=P["execute"], scores=None, parts=None, data=None, levels=None, day=None,
               vol_source="", mode=mode)
    res["chain"] = CH.brief(P["chain"]) if P.get("chain") else None
    res["chain_status"] = P.get("chain_status")
    raw = {k: v for k, v in (raw or {}).items() if v is not None and len(v)}
    if tf not in INTRADAY:
        res.update(when="The strategy reads 5-, 15- and 60-minute candles.", blockers=["Unsupported timeframe."])
        return res
    if tf not in raw or len(raw[tf]) < 90:
        res.update(when="Not enough %s candles for %s (need 90+). Check the symbol - Yahoo may be busy." % (AD.TF_NAME.get(tf, tf), symbol),
                   blockers=["Not enough price history."])
        return res
    is_index = _is_index(symbol)
    full, src = _frame_with_volume(raw[tf], raw.get("_proxy"), symbol)
    res["vol_source"] = src
    step = pd.Timedelta(minutes=TF_MIN[tf])
    ends = full.index + step
    cap = full.index.normalize() + pd.Timedelta(hours=15, minutes=30)
    ends = pd.DatetimeIndex(np.where(ends <= cap, ends, cap))
    closed = full[ends <= now]
    live = float(raw[tf]["Close"].iloc[-1])
    if len(closed) < 90:
        res.update(when="Not enough completed candles yet.", blockers=["Not enough completed candles."], price=live)
        return res
    asof = closed.index[-1]
    res.update(price=live, asof=asof)
    daily = raw.get("1d")
    sr = DL.day_sr(full, tf, daily, now, is_index, params=P)
    res["day"] = sr
    ctx = prepare(closed, tf, P, vol_source=src)
    i = ctx["A"]["n"] - 1
    atr = float(ctx["A"]["atr"][i])
    res["atr"] = atr
    has_levels = bool(sr.get("ok"))
    lv = DL.as_flat(sr["active"]) if has_levels else {"S1": None, "S2": None, "R1": None, "R2": None}
    res["levels"] = lv
    dec = decide_at(ctx, i, lv, has_levels)
    best, other = dec["best"], dec["other"]
    if best is None:
        best = score_side(ctx, i, 1, lv, has_levels)
        other = score_side(ctx, i, -1, lv, has_levels)
        best, other = (best, other) if best["total"] >= other["total"] else (other, best)
        dec["best"], dec["other"] = best, other
    sc = {best["side"]: best["total"], other["side"]: other["total"]}
    res["scores"] = {"long": sc.get("long"), "short": sc.get("short")}
    res["score"], res["grade"] = best["total"], _grade(best["total"])
    res["side"], res["side_text"] = best["side"], _side_words(best["side"])["side"]
    res["parts"] = best["parts"]
    res["data"] = _data_texts(best)
    res["scorecard"] = scorecard_rows(best)
    res["positives"] = [p["text"] for p in best["parts"] if p["pts"] >= 0.7 * p["max"]]
    res["market"] = None

    # ---- clock and data rules ------------------------------------------------------------------------------------
    pre = []
    open_now = AD.session_open(now)
    mins = now.hour * 60 + now.minute
    state = None
    if gates:
        if mode == "btst":
            if asof.normalize() != now.normalize():
                state, msg = "STALE", "No candles from today yet - holiday, or Yahoo is lagging."
            elif open_now and mins < 15 * 60:
                state, msg = "EARLY", "BTST is decided at the end of the day, when the whole day's candles are in (from 3:00 PM)."
            elif (not open_now) and bar_end(asof, tf) < now.normalize() + pd.Timedelta(hours=15, minutes=10):
                state, msg = "STALE", "The day's last candles are missing (the latest one ended at %s) - not safe to decide a BTST." % bar_end(asof, tf).strftime("%H:%M")
            elif open_now and (now - bar_end(asof, tf)).total_seconds() / 60.0 > TF_MIN[tf] + 12:
                state, msg = "STALE", "The latest completed candle ended %.0f min ago - the data feed is stale." % ((now - bar_end(asof, tf)).total_seconds() / 60.0)
        else:
            if not open_now:
                state, msg = "CLOSED", "Market is closed. New ideas start again %s." % AD.next_open_text(now)
            elif mins < _hm(P["first_entry"]):
                state, msg = "EARLY", "The first minutes are noisy - new ideas start at %s." % P["first_entry"]
            elif tf != "1h" and mins > _hm(P["last_entry"]) or (tf == "1h" and mins > _hm("14:15")):
                state, msg = "LATE", "Too late for a new intraday trade (last entry %s) - no time left." % P["last_entry"]
            else:
                lag = (now - bar_end(asof, tf)).total_seconds() / 60.0
                if asof.normalize() < now.normalize() and mins > _hm(P["first_entry"]) + 15:
                    state, msg = "STALE", "No candles from today yet - holiday, or Yahoo is lagging."
                elif lag > TF_MIN[tf] + AD.LIMITS["stale_extra_min"]:
                    state, msg = "STALE", "The latest completed candle ended %.0f min ago - the data feed is stale." % lag
    if state is not None:
        label = {"CLOSED": "MARKET CLOSED", "EARLY": "WAIT", "LATE": "NO NEW TRADES", "STALE": "DATA NOT FRESH"}[state]
        res.update(action="CLOSED" if state == "CLOSED" else ("WAIT" if state == "EARLY" else "NO_TRADE"), headline=label, when=msg)
        res["blockers"].append(msg)
        return res
    if block_reason:
        res.update(action="NO_TRADE", headline="ON HOLD", when=block_reason)
        res["blockers"].append(block_reason)
        return res
    # ---- NIFTY / BANK NIFTY decide on the uploaded option-chain file ------------------------------------------------
    if is_index and gates and mode != "btst" and P.get("chain_required") and not P.get("chain"):
        msg = P.get("chain_status") or "No option-chain file has been uploaded for %s." % symbol
        res.update(action="NO_TRADE", headline="UPLOAD OPTION CHAIN",
                   when="%s NIFTY / BANK NIFTY ideas are decided on the option-chain file - upload a fresh one in Market > Option chain." % msg)
        res["blockers"].append(msg)
        return res
    chain_block = ""
    if P.get("chain") and dec["action"] in ("EXECUTE", "SUGGEST"):
        ok_c, why_c = CH.stance(P["chain"], best["side"], P)
        if not ok_c:
            chain_block = why_c
            dec["action"], dec["reasons"], dec["veto"] = "NONE", [why_c], [why_c]
    if dec["action"] == "NONE":
        why = dec["reasons"][0] if dec["reasons"] else "the four parts do not add up to %s marks" % _m(P["suggest"])
        near = best["total"] >= P["suggest"] - 15.0
        miss = [r for p in best["parts"] for r in p["rows"] if r["pts"] < 0.5 * r["max"]]
        wait_note = ""
        if best["trigger"] is not None and not best["parts"][2].get("confirmed"):
            wait_note = best["parts"][2]["rows"][1]["note"]
        res.update(action="WAIT" if near else "NO_TRADE",
                   headline=("OPTION CHAIN DISAGREES" if chain_block else "WAIT - NOT ENOUGH MARKS" if near else "NO TRADE"),
                   when="Best side is %s with %s / 100 marks - %s." % ("BUY" if best["side"] == "long" else "SELL", _m(best["total"]), why),
                   watch=wait_note)
        res["blockers"] = list(dec["veto"]) or [why]
        if miss:
            res["warnings"] = ["Weak: %s - %s" % (m["what"], m["note"]) for m in miss[:3]]
        return res

    # ---- a suggestion or an execution --------------------------------------------------------------------------------
    sgn = 1 if best["side"] == "long" else -1
    pl = dict(best["plan"])
    sw = _side_words(best["side"])
    atr_i = max(atr, 1e-9)
    if mode == "btst":                                   # an overnight stop must survive an ordinary gap: at least half a daily range
        pl, why_not = _overnight(pl, sgn, raw.get("1d"), P)
        if why_not:
            res.update(action="WAIT" if best["total"] >= P["suggest"] - 15.0 else "NO_TRADE", headline="NO BTST",
                       when="Not a BTST: " + why_not, blockers=[why_not])
            return res
    skip_px = AD._tick(pl["entry"] + sgn * P["chase_atr"] * atr_i, "up" if sgn > 0 else "down")
    execute = dec["action"] == "EXECUTE"
    chase = sgn * (live - pl["entry"]) / atr_i
    limit = bool(execute and mode != "btst" and chase > P["chase_atr"])          # price has already run away: wait for a pullback
    size = E.position_size(float(capital), float(risk_pct), pl["entry"], pl["stop"], 1.0)
    exp = now
    if mode != "btst":
        exp = min(now + pd.Timedelta(minutes=4 * TF_MIN[tf]), now.normalize() + pd.Timedelta(hours=15))
    fno = AD.fno_plan(symbol, best["side"], pl["entry"], pl["stop"], pl["t1"], pl["t2"], tf, float(capital), float(risk_pct))
    if P.get("chain"):                                   # real listed strike and premium from the file
        fno = CH.decorate_fno(fno, P["chain"], best["side"], live, tf)
    conf = ", ".join("%s %s/%d" % (p["name"], _m(p["pts"]), p["max"]) for p in best["parts"])
    if execute and limit:
        headline = "%s - EXECUTE ON PULLBACK (%s marks)" % (sw["word"], _m(best["total"]))
        when = ("All four parts agree (%s), but price has already moved %.1f ATR past the entry. A %s limit order waits at %.2f "
                "until %s; it is cancelled if price does not come back." % (conf, chase, sw["verb"], pl["entry"], exp.strftime("%H:%M")))
    elif execute:
        headline = "%s - EXECUTE (%s marks)" % (sw["word"], _m(best["total"]))
        when = ("%s near %.2f. All four parts agree (%s). Skip it if your broker already shows %.2f or worse (price has run away)." % (
            sw["side"], pl["entry"], conf, skip_px))
    else:
        headline = "%s - SUGGESTION (%s marks)" % (sw["word"], _m(best["total"]))
        when = ("Suggestion only - %s marks, execution needs %s. %s near %.2f if you want it (%s)." % (
            _m(best["total"]), _m(P["execute"]), sw["side"], pl["entry"], conf))
    plan = {
        "symbol": symbol, "tf": tf, "side": best["side"], "side_text": sw["side"], "kind": "strategy100",
        "label": (best["trigger"]["name"] if best["trigger"] else "four-part setup"), "entry_mode": "limit" if limit else "market",
        "entry": pl["entry"], "stop": pl["stop"], "t1": pl["t1"], "t2": pl["t2"], "rr_t1": round(pl["rr1"], 2), "rr_t2": round(pl["rr2"], 2),
        "risk_per_share": round(pl["risk"], 2), "qty": int(size["qty"]), "risk_amount": round(float(size["risk_amount"]), 2),
        "capital_used": round(float(size["value"]), 2), "atr": round(float(atr), 4), "score": round(best["total"], 1),
        "grade": _grade(best["total"]), "issued_price": live, "anchor_time": asof, "expires_at": exp, "trigger_text": when,
        "stop_reason": pl["stop_reason"], "t1_reason": pl["t1_reason"], "t2_reason": pl["t2_reason"], "skip_beyond": skip_px,
        "zone_low": float(min(pl["entry"], pl["stop"])), "zone_high": float(max(pl["entry"], pl["stop"])),
        "scorecard": [{k: r[k] for k in ("aspect", "status", "note", "pts", "max")} for r in res["scorecard"]],
        "fno": fno, "execute": bool(execute), "execute_at": P["execute"],
        "parts": [{"name": p["name"], "pts": p["pts"], "max": p["max"], "text": p["text"]} for p in best["parts"]],
        "data": res["data"], "scores": res["scores"], "vol_source": src,
        "chain": pl.get("chain"), "ahead_zone": pl.get("ahead_zone"),
        "invalid": "A close %s %.2f cancels the idea." % ("below" if sgn > 0 else "above", pl["stop"]),
    }
    act = ("PLACE_LIMIT" if limit else "ENTER_NOW") if execute else "SUGGEST"
    res.update(action=act, headline=headline, when=when, plan=plan, blockers=[], fno=fno)
    return res


def _overnight(pl: dict, sgn: int, daily: Optional[pd.DataFrame], P: dict):
    """BTST: the stop must be at least half a daily range from the entry (a gap of that size is ordinary); the targets stay on
    the market's own lines, so a too-small reward after the wider stop means no BTST."""
    out = dict(pl)
    try:
        d = VP.prepare(daily) if daily is not None and len(daily) else None
        d_atr = float(VP.atr_arr(d["High"].to_numpy(float), d["Low"].to_numpy(float), d["Close"].to_numpy(float), 14)[-1]) if d is not None and len(d) > 15 else 0.0
    except Exception:
        d_atr = 0.0
    if not d_atr > 0:
        return out, "the daily range is unknown, so an overnight stop cannot be sized safely"
    need = 0.5 * d_atr
    if out["risk"] < need:
        out["risk"] = need
        out["stop"] = out["entry"] - sgn * need
        out["stop_reason"] = "half of the average daily range (%.2f) from the entry - the stop must survive an ordinary overnight gap" % need
        out["rr1"] = abs(out["t1"] - out["entry"]) / need
        out["rr2"] = abs(out["t2"] - out["entry"]) / need
    if out["risk"] > 1.5 * d_atr:
        return out, "the stop is more than 1.5 daily ranges away - too wide to hold overnight"
    if out["rr1"] < P["rr_min"]:
        return out, "with a stop that survives an overnight gap, Target 1 is only %.2fR away (needs %.1fR)" % (out["rr1"], P["rr_min"])
    return out, ""


# --------------------------------------------------------------------------
# helpers for the app: watch-list ranking and the end-of-day (BTST) pass
# --------------------------------------------------------------------------
def readiness(symbol: str, tf: str, raw: Dict[str, pd.DataFrame], now, capital: float = 100000.0, risk_pct: float = 1.0,
              params: Optional[dict] = None) -> dict:
    """How close is this symbol to a suggestion right now? (the clock rules are ignored - this is for ranking only)"""
    r = evaluate(symbol, tf, raw, None, now, capital, risk_pct, None, None, False, params, gates=False)
    return {"symbol": symbol, "score": (r["score"] if (r.get("parts") and math.isfinite(r["score"])) else None), "side": r.get("side"),
            "scores": r.get("scores"), "action": r["action"], "price": r.get("price"), "when": r.get("when", ""),
            "weak": r.get("warnings", []), "levels": r.get("levels"), "vol_source": r.get("vol_source", ""), "res": r}


LOADED = True        # last line - if it is missing, the file was cut off while copying
