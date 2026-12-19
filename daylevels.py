"""
Market Lens - the day's support and resistance (S1, S2, R1, R2), worked out from the OPEN price and the volume traded
near it.  Pure pandas / numpy - no Streamlit, no network.

How the four lines are found
  * At the day's open the volume profile of the last 12 sessions is read (volume by price). Busy price areas near the
    open price are candidates; swing highs / lows add more.
  * Each candidate is judged from the ESTIMATED buyer / seller split of the volume traded there (Yahoo has no real
    bid / ask, so this is an estimate and is always called "est."): a support has to be buyer-dominant, a resistance
    seller-dominant. Price must also have reacted there before.
  * S1, S2 are the two nearest valid supports below the open price; R1, R2 the two nearest valid resistances above.
    If fewer than two pass every test, weaker zones (still with real evidence) fill in and are marked "weak"; if there
    are still gaps, yesterday's pivot / round-number reference levels are used and marked "reference".

When the lines change
  * Only when price breaks BOTH lines on one side (a close beyond the outer line, S2 or R2) and SUSTAINS there (several
    closes in a row). Then the old four lines leave the chart and four new ones are worked out for the current price.
  * The old lines are not deleted from the record: every set, with its start / end time and the reason it ended, stays in
    `sets` / `events` (the app saves them). Only the chart forgets them.
  * Only closed candles are used, so replaying a day gives what the live app showed at that moment.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import daystate as DS
import sr_engine as SR
import vp_engine as VP

DEFAULTS = {
    "sustain": 2,             # closes in a row beyond the outer line before the lines are redrawn
    "break_atr": 0.2,         # a close must be this far (in ATRs) beyond the outer line
    "weak_score": 30.0,       # a weaker zone may fill an empty slot when its evidence score is at least this
    "max_sets": 8,
}
BAR_MIN = {"5m": 5, "15m": 15, "1h": 60}


def _dedupe_label(levels: List[dict], side: str) -> List[dict]:
    levels.sort(key=lambda z: -z["price"] if side == "S" else z["price"])
    for k, z in enumerate(levels):
        z["label"] = "%s%d" % (side, k + 1)
    return levels


def _grade(score: float) -> str:
    return "Strong" if score >= 70 else "Moderate" if score >= 50 else "Weak"


def _dominance(z: dict, side: str) -> str:
    word = "buyers" if side == "S" else "sellers"
    sh = z.get("share")
    if sh is None:
        return "no volume data - dominance unknown"
    return "%s %.0f%% (est.)" % (word, sh * 100.0)


def _from_zone(z: dict, side: str, weak: bool) -> dict:
    why = [z["sources"]]
    if z.get("reactions"):
        why.append("price reacted here %d time(s)" % z["reactions"])
    if z.get("density") is not None and z["density"] > 0:
        why.append("volume density %.1fx" % z["density"])
    lvl = {"label": "", "price": float(z["mid"]), "lo": float(z["lo"]), "hi": float(z["hi"]),
           "strength": float(z["score"]), "grade": _grade(z["score"]), "share": z.get("share_est"),
           "density": float(z.get("density") or 0.0), "reactions": int(z.get("reactions") or 0),
           "source": "weak volume zone" if weak else "volume zone", "weak": bool(weak), "why": "; ".join(why)}
    lvl["dominance"] = _dominance(lvl, side)
    return lvl


def _from_ref(c: dict, side: str, atr: float) -> dict:
    half = 0.15 * atr
    lvl = {"label": "", "price": float(c["price"]), "lo": float(c["price"]) - half, "hi": float(c["price"]) + half,
           "strength": float(c["strength"]), "grade": _grade(c["strength"]), "share": None, "density": 0.0, "reactions": 0,
           "source": "reference level", "weak": True, "why": c["why"], "dominance": "no volume evidence - reference level only"}
    return lvl


def _pick_side(zs: dict, price: float, atr: float, side: str, P: dict, ref: Optional[dict]) -> List[dict]:
    """The two levels for one side: valid volume zones first, then weaker zones, then reference levels."""
    role = "support" if side == "S" else "resistance"
    sgn = -1.0 if side == "S" else 1.0
    gap = P["gap_atr"] * atr
    reach = P["max_dist_atr"] * atr

    def ok_pos(z):
        return sgn * (z["mid"] - price) >= 0.1 * atr and sgn * (z["mid"] - price) <= reach

    chosen: List[dict] = []

    def add(z, weak):
        if len(chosen) >= 2:
            return
        if any(abs(c["price"] - z["mid"]) < gap for c in chosen):
            return
        chosen.append(_from_zone(z, side, weak))

    valid = sorted([z for z in zs.get("valid", []) if z["role"] == role and ok_pos(z)], key=lambda z: abs(z["mid"] - price))
    for z in valid:
        add(z, False)
    if len(chosen) < 2:
        weakz = [z for z in zs.get("all", []) if z["role"] == role and ok_pos(z) and not z["valid"]
                 and z["score"] >= P["weak_score"] and (z.get("share_est") is None or z["share_est"] >= 0.45)]
        weakz.sort(key=lambda z: (abs(z["mid"] - price)))
        for z in weakz:
            add(z, True)
    if len(chosen) < 2 and ref:
        for c in ref.get(side, []):
            if len(chosen) >= 2:
                break
            if all(abs(x["price"] - c["price"]) >= gap for x in chosen) and sgn * (c["price"] - price) >= 0.1 * atr:
                chosen.append(_from_ref(c, side, atr))
    return _dedupe_label(chosen, side)


def _make_set(A: dict, i: int, price: float, P: dict, df_prep, daily, day, tf: str, is_index: bool, atr_d: float,
              start, reason: str) -> dict:
    atr = float(A["atr"][i]) if A["n"] else float("nan")
    zs = SR.compute_zones(A, i, P, price=price) if (A["n"] and atr > 0) else {"valid": [], "all": [], "why": "no candles"}
    ref = None
    try:
        hist = df_prep[df_prep.index <= A["idx"][i]]
        ref = DS.anchor_levels(hist, tf, daily, day, price, atr_d, is_index)
        ref = {"S": ref["S"], "R": ref["R"]}
    except Exception:
        ref = None
    S = _pick_side(zs, price, atr, "S", P, ref) if atr > 0 else []
    R = _pick_side(zs, price, atr, "R", P, ref) if atr > 0 else []
    return {"start": start, "end": None, "reason": reason, "broken": None, "anchor": float(price), "S": S, "R": R,
            "evidence": zs.get("why", "")}


def day_sr(df_all: Optional[pd.DataFrame], tf: str, daily: Optional[pd.DataFrame] = None, now=None, is_index: bool = False,
           volume_ok: Optional[bool] = None, params: Optional[dict] = None) -> dict:
    """
    Returns {ok, why, day, open, price, atr, sets[], active{S[],R[]}, events[], volume_ok}.
    Every set: {start, end, reason, broken, anchor, S:[level..], R:[level..]}; a level is {label, price, lo, hi, strength,
    grade, share, dominance, source, weak, why}. df_all may end with a still-forming candle (it is ignored for the maths).
    """
    P = dict(SR.DEFAULTS)
    P.update(VP.DEFAULTS)
    P.update(DEFAULTS)
    if params:
        P.update(params)
    bad = {"ok": False, "why": "Day levels are drawn on intraday charts (5m / 15m / 1h).", "sets": [], "events": [], "active": None}
    if df_all is None or tf not in BAR_MIN:
        return bad
    raw = VP.prepare(df_all)
    if len(raw) < 20:
        bad["why"] = "Not enough candles."
        return bad
    now_ts = pd.Timestamp(now) if now is not None else None
    step = pd.Timedelta(minutes=BAR_MIN[tf])
    closed = raw if now_ts is None else raw[(raw.index + step) <= now_ts]
    day = (now_ts if now_ts is not None else raw.index[-1]).normalize()
    today_raw = raw[raw.index.normalize() == day]
    if len(today_raw) == 0:
        bad["why"] = "No candles from today yet - the lines are drawn from the open price once trading starts."
        return bad
    if len(closed) < 20:
        bad["why"] = "Not enough closed candles."
        return bad
    tbl = VP.candle_table(closed, P, volume_ok)
    A = VP.arrays(tbl)
    n = A["n"]
    open_px = float(today_raw["Open"].iloc[0])
    first_ts = today_raw.index[0]
    dnum = day.year * 10000 + day.month * 100 + day.day
    f = int(np.searchsorted(A["day"], dnum, side="left"))          # first closed candle of today (n if none has closed yet)
    hist_end = f - 1
    if hist_end < 20:
        bad["why"] = "Not enough earlier candles to read the volume near the open price."
        return bad
    atr_tf = float(A["atr"][min(hist_end, n - 1)])
    if not atr_tf > 0:
        bad["why"] = "Price data is flat."
        return bad
    atr_d = DS._daily_atr(daily, day, atr_tf, tf)
    df_prep = closed
    sets = [_make_set(A, hist_end, open_px, P, df_prep, daily, day, tf, is_index, atr_d, first_ts, "Day open")]
    events = [{"time": first_ts, "kind": "open", "set": 0,
               "text": "Day open %.2f: four lines drawn from the open price and the volume traded near it." % open_px}]
    up_run = dn_run = 0
    for k in range(f, n):
        if A["idx"][k].normalize() != day:
            continue
        cur = sets[-1]
        c = float(A["c"][k])
        atr = float(A["atr"][k]) if A["atr"][k] > 0 else atr_tf
        buf = P["break_atr"] * atr
        outer_up = cur["R"][-1] if cur["R"] else None
        outer_dn = cur["S"][-1] if cur["S"] else None
        up_run = up_run + 1 if (outer_up is not None and c > outer_up["hi"] + buf) else 0
        dn_run = dn_run + 1 if (outer_dn is not None and c < outer_dn["lo"] - buf) else 0
        hit = None
        if up_run >= P["sustain"]:
            hit = ("R", outer_up)
        elif dn_run >= P["sustain"]:
            hit = ("S", outer_dn)
        if hit is not None and len(sets) < P["max_sets"]:
            end = A["idx"][k] + step
            cur["end"] = end
            cur["broken"] = "%s %.2f" % (hit[1]["label"], hit[1]["price"])
            new = _make_set(A, k, c, P, df_prep, daily, day, tf, is_index, atr_d, end,
                            "%s %.2f broken and held for %d closes" % (hit[1]["label"], hit[1]["price"], P["sustain"]))
            sets.append(new)
            events.append({"time": end, "kind": "break", "set": len(sets) - 1,
                           "text": "%s %.2f broken and held (%d closes in a row) - four new lines drawn from %.2f; the old lines "
                                   "leave the chart and stay in the record." % (hit[1]["label"], hit[1]["price"], P["sustain"], c)})
            up_run = dn_run = 0
    last_px = float(raw["Close"].iloc[-1])
    return {"ok": True, "why": "", "day": day, "sets": sets, "active": sets[-1], "events": events, "price": last_px,
            "open": open_px, "atr": atr_tf, "atr_day": atr_d, "volume_ok": bool(A["vol_ok"]),
            "session_end": day + pd.Timedelta(hours=15, minutes=30)}


def levels_at(res: dict, ts) -> Optional[dict]:
    """The set of four lines that was active at time ts (a candle's close time)."""
    if not res or not res.get("ok"):
        return None
    ts = pd.Timestamp(ts)
    pick = None
    for s in res["sets"]:
        if s["start"] <= ts and (s["end"] is None or ts < s["end"]):
            pick = s
    return pick


def as_flat(active: Optional[dict]) -> Dict[str, Optional[dict]]:
    """{'S1': level, 'S2': level, 'R1': level, 'R2': level} (None where there is no level)."""
    out: Dict[str, Optional[dict]] = {"S1": None, "S2": None, "R1": None, "R2": None}
    if not active:
        return out
    for side in ("S", "R"):
        for z in active.get(side, []):
            out[z["label"]] = z
    return out


def position_text(active: Optional[dict], price: float) -> str:
    """Where price sits relative to the four lines, in words."""
    if not active:
        return ""
    fl = as_flat(active)
    r1, r2, s1, s2 = fl["R1"], fl["R2"], fl["S1"], fl["S2"]
    if r2 and price > r2["hi"]:
        return "Price is above R2 (%.2f) - a break is under way." % r2["price"]
    if s2 and price < s2["lo"]:
        return "Price is below S2 (%.2f) - a break is under way." % s2["price"]
    if s1 and r1:
        return "Price is between S1 (%.2f) and R1 (%.2f)." % (s1["price"], r1["price"])
    if r1 and not s1:
        return "Price is below R1 (%.2f); no support line is valid yet." % r1["price"]
    if s1 and not r1:
        return "Price is above S1 (%.2f); no resistance line is valid yet." % s1["price"]
    return "No valid line near price right now."


LOADED = True        # last line - if it is missing, the file was cut off while copying
