"""
Market Lens - strategy engine, part 4: the combined decision (BUY / SELL / HOLD / EXIT / WAIT).

It combines the four components before any signal:
    1. Candle-based volume   (vp_engine.candle_table: relative volume, body / wicks, ESTIMATED pressure, absorption)
    2. Price-based volume    (vp_engine.volume_profile_arr: how much volume traded at the level, ESTIMATED buy / sell share)
    3. Price action          (pa_engine: trigger candle + confirming candle, failed breaks, sustain)
    4. Dynamic S/R           (sr_engine: S1, S2, R1, R2 that change only on a confirmed structure change)
A BUY / SELL needs ALL FOUR to agree. One that disagrees, or cannot be checked, gives WAIT, and the reason is written out.

At resistance:  bearish confirmation -> EXIT (if you are long) / SELL (if you are not);  a break that is holding with buying
confirmation -> HOLD (never a premature sell);  nothing confirmed -> WAIT.
At support:     the mirror image.
`position` is what YOU hold: "none", "long" or "short" (the app cannot know - you place the orders yourself).

Everything uses only candles up to the one being judged (closed candles). Buy / sell dominance is an ESTIMATE from OHLCV;
real bid / ask or order-flow data is not available, and this module never presents the estimate as fact.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import pa_engine as PAE
import sr_engine as SR
import vp_engine as VP

DEFAULTS = {
    "near_atr": 0.5,          # "at the level": the candle's low / high is within this many ATRs of the zone
    "first_entry": "09:45",   # no new trade before this (the opening 30 minutes are noisy)
    "last_entry": "14:45",    # no new intraday trade after this (square-off is 15:15)
    "stop_pad_atr": 0.15,     # stop sits this far beyond the trigger candle / zone
    "stop_min_atr": 0.25, "stop_max_atr": 2.0,
    "rr_min": 1.5,
    "t2_r": 3.0,
    "chase_atr": 0.3,         # do not enter if price is already this far beyond the entry
    "recent_bars": 6,         # a confirmed break counts as "just happened" for this many candles
    "require_volume": True,   # False = allow price-only signals when no volume exists (weaker evidence, flagged)
    "ok_share": 0.5,          # estimated buy (sell) share at a support (resistance) must be at least this
}
TF_MIN = {"5m": 5, "15m": 15, "1h": 60}
NAMES = ("Candle volume", "Price volume", "Price action", "Support / resistance")


def _p(params: Optional[dict]) -> dict:
    out = dict(DEFAULTS)
    if params:
        out.update({k: v for k, v in params.items() if k in DEFAULTS})
    return out


def merged_params(params: Optional[dict]) -> dict:
    """Every setting the strategy uses (the three engines' settings plus the decision settings)."""
    out = {}
    for mod in (VP, PAE, SR):
        out.update(mod.DEFAULTS)
    out.update(DEFAULTS)
    if params:
        out.update(params)
    return out


def _n(x, nd: int = 2) -> str:
    try:
        return "{:,.{}f}".format(float(x), nd)
    except Exception:
        return "n/a"


def _hm(text: str):
    h, m = str(text).split(":")[:2]
    return int(h) * 60 + int(m)


def bar_end(ts, tf: str) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    end = ts + pd.Timedelta(minutes=TF_MIN.get(tf, 15))
    close = ts.normalize() + pd.Timedelta(hours=15, minutes=30)
    return min(end, close) if ts < close else end


# --------------------------------------------------------------------------
# context: everything that can be computed once per table
# --------------------------------------------------------------------------
def build_context(df: pd.DataFrame, tf: str = "15m", params: Optional[dict] = None, volume_ok: Optional[bool] = None,
                  volume_source: str = "") -> dict:
    """Run the candle table, patterns and the level tracker over the candles (closed candles only). volume_source is a
    label for the screen: "" / "real" for the instrument's own volume, "PROXY ..." when borrowed from an index ETF."""
    P = merged_params(params)
    tbl = VP.candle_table(df, P, volume_ok)
    A = VP.arrays(tbl)
    PA = PAE.patterns(A)
    trk = SR.track(A, PA, P)
    return {"tbl": tbl, "A": A, "PA": PA, "track": trk, "params": P, "tf": tf, "vol_source": volume_source,
            "vol_ok": A["vol_ok"]}


def _zone_text(z: dict) -> str:
    return "%s %s (zone %s - %s)" % (z["name"], _n(z["mid"]), _n(z["lo"]), _n(z["hi"]))


def _levels_view(ctx: dict, i: int) -> Dict[str, Optional[dict]]:
    snap = ctx["track"]["snaps"][i] if ctx["track"]["ok"] and i < len(ctx["track"]["snaps"]) else None
    return SR.active(snap, float(ctx["A"]["c"][i]))


# --------------------------------------------------------------------------
# the decision
# --------------------------------------------------------------------------
def _base(ctx: dict, i: int, position: str) -> dict:
    A = ctx["A"]
    ts = A["idx"][i]
    return {"signal": "WAIT", "idx": i, "time": ts, "signal_time": bar_end(ts, ctx["tf"]), "price": float(A["c"][i]),
            "atr": float(A["atr"][i]), "position": position, "headline": "", "why": [], "blocked": [], "components": [],
            "confirmed_by": [], "level": None, "entry": None, "entry_condition": "", "stop": None, "targets": [],
            "rr": None, "invalidation": [], "levels": {}, "break": None, "tags": []}


def _comp(name: str, status, text: str) -> dict:
    return {"name": name, "status": status, "text": text}


def _volume_texts(ctx: dict, i: int) -> str:
    return str(ctx["tbl"]["read"].iloc[i])


def _near(ctx: dict, i: int, levels: dict, role: str):
    A, P = ctx["A"], ctx["params"]
    names = ("S1", "S2") if role == "support" else ("R1", "R2")
    atr = A["atr"][i]
    for nm in names:
        z = levels.get(nm)
        if not z:
            continue
        if role == "support" and A["l"][i] <= z["hi"] + P["near_atr"] * atr and A["c"][i] >= z["lo"] - P["break_atr"] * atr:
            return z
        if role == "resistance" and A["h"][i] >= z["lo"] - P["near_atr"] * atr and A["c"][i] <= z["hi"] + P["break_atr"] * atr:
            return z
    return None


def _break_branch(ctx: dict, i: int, position: str, out: dict) -> bool:
    """A break of a level is in progress, or was just confirmed: never fight it with a premature signal."""
    trk, P = ctx["track"], ctx["params"]
    pend = trk["pend"][i]
    recent = None
    for e in reversed(trk["events"]):
        if e["kind"] == "update" and e.get("dir") and i - P["recent_bars"] <= e["idx"] <= i:
            recent = e
            break
        if e["idx"] < i - P["recent_bars"]:
            break
    if pend is not None:
        d, lvl, chk = pend["dir"], pend["level"], pend.get("checks") or {}
        up = d > 0
        word = "above" if up else "below"
        done = [k for k in ("c2_volume", "c3_sustain", "c4_new_distribution", "c5_price_action") if chk.get(k)]
        out["break"] = {"state": "pending", "dir": d, "level": lvl["name"], "edge": chk.get("edge"), "confirmed": len(done), "of": 4}
        out["why"].append("Price closed %s %s; the break is not confirmed yet (%d of 4 checks: volume, sustain, new volume "
                          "distribution, price action). The old levels stay until it is confirmed." % (word, _zone_text(lvl), len(done)))
        if (position == "long" and up) or (position == "short" and not up):
            out["signal"] = "HOLD"
            out["headline"] = "HOLD - the break is going your way; do not sell into it"
        elif position == "none":
            out["headline"] = "WAIT - a break of %s is being tested; no premature %s" % (lvl["name"], "sell" if up else "buy")
        else:
            out["headline"] = "WAIT - a break of %s is in progress against your position; keep your stop" % lvl["name"]
        out["entry_condition"] = "No new entry while a break is being confirmed."
        out["invalidation"].append("The break fails if a candle closes back %s %s." % ("below" if up else "above", _n(chk.get("edge", lvl["mid"]))))
        return True
    if recent is not None:
        up = recent["dir"] > 0
        out["break"] = {"state": "confirmed", "dir": recent["dir"], "level": recent.get("level_name"), "edge": recent["checks"]["edge"]}
        out["why"].append("Break confirmed: " + recent["reason"])
        out["tags"].append("break confirmed")
        if (position == "long" and up) or (position == "short" and not up):
            out["signal"] = "HOLD"
            out["headline"] = "HOLD - breakout confirmed %s with volume and price holding" % ("above resistance" if up else "below support")
            out["confirmed_by"] = list(NAMES)
        elif position == "none":
            out["headline"] = "WAIT - %s confirmed; the new levels are set, wait for a setup there" % ("breakout" if up else "breakdown")
        else:
            out["signal"] = "EXIT"
            out["headline"] = "EXIT - %s confirmed against your %s position" % ("breakout" if up else "breakdown", position)
        out["entry_condition"] = "Wait for a confirmed reversal at a NEW level (see the levels now shown)."
        out["invalidation"].append("The break is void if price closes back %s %s." % ("below" if up else "above", _n(recent["checks"]["edge"])))
        return True
    return False


def _plan(ctx: dict, i: int, side: str, zone: dict, rv: dict, levels: dict) -> dict:
    """Entry / stop / targets from real levels. Returns {ok, entry, stop, t1, t2, rr, notes[], blocked[]}."""
    A, P = ctx["A"], ctx["params"]
    atr, j = float(A["atr"][i]), int(rv["trigger_idx"])
    long = side == "long"
    entry = float(A["c"][i])
    pad = P["stop_pad_atr"] * atr
    stop = (min(float(A["l"][j]), zone["lo"]) - pad) if long else (max(float(A["h"][j]), zone["hi"]) + pad)
    risk = abs(entry - stop)
    plan = {"ok": False, "entry": entry, "stop": float(stop), "t1": None, "t2": None, "rr": None, "notes": [], "blocked": [],
            "risk": float(risk)}
    if risk < P["stop_min_atr"] * atr:
        plan["blocked"].append("the stop would be only %.2f ATR away - too tight, normal noise would hit it" % (risk / atr))
    if risk > P["stop_max_atr"] * atr:
        plan["blocked"].append("the stop would be %.1f ATR away - too far for a good risk:reward" % (risk / atr))
    names = ("R1", "R2") if long else ("S1", "S2")
    ahead = []
    for nm in names:
        z = levels.get(nm)
        if z and ((long and z["lo"] > entry) or (not long and z["hi"] < entry)):
            ahead.append(z)
    sgn = 1.0 if long else -1.0
    t1 = None
    if ahead:
        edge1 = ahead[0]["lo"] if long else ahead[0]["hi"]
        if abs(edge1 - entry) >= 0.5 * risk:
            t1 = float(edge1)
            plan["notes"].append("Target 1 is the next %s, %s" % ("resistance" if long else "support", _zone_text(ahead[0])))
        else:
            plan["blocked"].append("the next %s (%s) is closer than 0.5R - not enough room" % (
                "resistance" if long else "support", ahead[0]["name"]))
    else:
        t1 = entry + sgn * P["rr_min"] * risk
        plan["notes"].append("No %s level in range, so Target 1 is simply %.1fR from the entry (not a market level)" % (
            "resistance" if long else "support", P["rr_min"]))
    if t1 is not None:
        t2 = None
        if len(ahead) > 1:
            e2 = ahead[1]["lo"] if long else ahead[1]["hi"]
            if (long and e2 > t1 + 0.25 * atr) or (not long and e2 < t1 - 0.25 * atr):
                t2 = float(e2)
                plan["notes"].append("Target 2 is %s" % _zone_text(ahead[1]))
        if t2 is None:
            t2 = entry + sgn * max(P["t2_r"] * risk, abs(t1 - entry) + risk)
            plan["notes"].append("Target 2 is %.0fR from the entry" % P["t2_r"])
        plan["t1"], plan["t2"] = float(t1), float(t2)
        plan["rr"] = abs(t1 - entry) / risk if risk > 0 else None
        if plan["rr"] is not None and plan["rr"] < P["rr_min"]:
            plan["blocked"].append("reward to Target 1 is only %.2fR (needs %.1fR)" % (plan["rr"], P["rr_min"]))
    plan["ok"] = not plan["blocked"]
    return plan


def _session_gate(ctx: dict, out: dict) -> List[str]:
    P = ctx["params"]
    t = out["signal_time"]
    mins = t.hour * 60 + t.minute
    bad = []
    if mins < _hm(P["first_entry"]):
        bad.append("too early in the session (new trades start after %s)" % P["first_entry"])
    if mins > _hm(P["last_entry"]):
        bad.append("too late for a new intraday trade (none after %s)" % P["last_entry"])
    return bad


def decide(ctx: dict, i: int, position: str = "none") -> dict:
    """The decision as of closed candle i. position: what the user holds - 'none', 'long' or 'short'."""
    A, P, trk = ctx["A"], ctx["params"], ctx["track"]
    position = position if position in ("none", "long", "short") else "none"
    out = _base(ctx, i, position)
    if not trk["ok"]:
        out["headline"] = "WAIT - not enough candles yet"
        out["blocked"].append(trk["why"])
        return out
    if i < trk["start"]:
        out["headline"] = "WAIT - warming up (the first levels need %d sessions of candles)" % P["warm_sessions"]
        return out
    levels = _levels_view(ctx, i)
    out["levels"] = levels
    atr, price = out["atr"], out["price"]
    vol_ok = ctx["vol_ok"]
    if not vol_ok:
        out["tags"].append("no volume data")
        out["why"].append("No volume is available for this instrument, so the two volume components cannot be checked.")
    if _break_branch(ctx, i, position, out):
        out["components"] = _components(ctx, i, None, None, None, levels, out)
        out["levels"] = levels
        return out
    if not any(levels.values()):
        out["headline"] = "WAIT - no valid support / resistance yet (not enough evidence; none is invented)"
        out["blocked"].append("no level has enough evidence")
        return out

    zs = _near(ctx, i, levels, "support")
    zr = _near(ctx, i, levels, "resistance")
    if zs is not None and zr is not None:
        out["headline"] = "WAIT - support and resistance are both within %.1f ATR; the range is too tight to trade" % P["near_atr"]
        out["blocked"].append("levels too close together")
        out["components"] = _components(ctx, i, None, None, None, levels, out)
        return out
    if zs is None and zr is None:
        return _between(ctx, i, position, levels, out)

    sup = zs is not None
    zone = zs if sup else zr
    rv = PAE.reversal(A, ctx["PA"], zone, "sup" if sup else "res", i, P)
    out["level"] = {"name": zone["name"], "mid": zone["mid"], "lo": zone["lo"], "hi": zone["hi"],
                    "role": zone["role"], "score": zone["score"], "reactions": zone["reactions"]}
    beh = PAE.price_behaviour(A, zone["lo"], zone["hi"], i)
    out["why"].append("Price %s is at %s. %s." % (_n(price), _zone_text(zone), _evidence_text(zone)))
    out["why"].append("Price behaviour at the zone over the last 6 candles: %d touch(es), %d rejection(s), %d close(s) inside." % (
        beh["touches"], beh["rejections"], beh["closes_inside"]))
    comps = _components(ctx, i, zone, rv, sup, levels, out)
    out["components"] = comps
    if not rv["ok"]:
        word = "support" if sup else "resistance"
        out["headline"] = "WAIT - price is at %s %s; no confirmed %s reversal yet" % (word, zone["name"], "bullish" if sup else "bearish")
        out["blocked"] += rv["missing"]
        if position == "long" and not sup:
            out["headline"] = "WAIT - price is at resistance %s; no confirmed bearish reversal yet, watch for a break instead" % zone["name"]
        out["entry_condition"] = ("Trade only after %s" % ("a bullish trigger candle and a confirming candle closing above its high."
                                                           if sup else "a bearish trigger candle and a confirming candle closing below its low."))
        out["invalidation"].append("A close %s %s makes this %s void (a break, not a reversal)." % (
            "below" if sup else "above", _n(zone["lo"] if sup else zone["hi"]), word))
        return out
    statuses = [c["status"] for c in comps]
    unknown = [c["name"] for c in comps if c["status"] is None]
    against = [c["name"] for c in comps if c["status"] is False]
    if against:
        out["headline"] = "WAIT - signals conflict (%s disagree)" % ", ".join(against)
        out["blocked"].append("not every component agrees: " + ", ".join(against))
        for c in comps:
            if c["status"] is False:
                out["blocked"].append("%s: %s" % (c["name"], c["text"]))
        return out
    if unknown and (P["require_volume"] or not (set(unknown) <= {"Candle volume", "Price volume"})):
        out["headline"] = "WAIT - evidence is incomplete (%s could not be confirmed)" % ", ".join(unknown)
        out["blocked"].append("could not check: " + ", ".join(unknown))
        return out
    out["confirmed_by"] = [c["name"] for c in comps if c["status"]]
    if not all(statuses) and unknown:
        out["tags"].append("price-only: weaker evidence")
    # confirmed reversal: what it means for what you hold
    if sup:
        mine = {"none": "BUY", "short": "EXIT", "long": "HOLD"}[position]
    else:
        mine = {"none": "SELL", "long": "EXIT", "short": "HOLD"}[position]
    out["signal"] = mine
    if mine in ("EXIT", "HOLD"):
        side_txt = "long" if sup else "short"
        if mine == "EXIT":
            out["headline"] = "EXIT %s - confirmed %s reversal at %s %s" % (
                "SHORT" if sup else "LONG", "bullish" if sup else "bearish", "support" if sup else "resistance", zone["name"])
            out["entry_condition"] = "Close the position now (next candle). The reversal is confirmed by all four components."
        else:
            out["headline"] = "HOLD - the %s reversal at %s favours your %s position" % (
                "bullish" if sup else "bearish", zone["name"], side_txt)
            out["entry_condition"] = "Keep the position; no new entry is needed."
        out["stop"] = float(min(A["l"][rv["trigger_idx"]], zone["lo"]) - P["stop_pad_atr"] * atr) if sup else \
            float(max(A["h"][rv["trigger_idx"]], zone["hi"]) + P["stop_pad_atr"] * atr)
        nxt = [levels.get(n) for n in (("R1", "R2") if sup else ("S1", "S2")) if levels.get(n)]
        out["targets"] = [float(nxt[0]["lo"] if sup else nxt[0]["hi"])] if nxt else []
        out["invalidation"].append("A close %s %s means the reversal failed." % ("below" if sup else "above", _n(out["stop"])))
        return out
    plan = _plan(ctx, i, "long" if sup else "short", zone, rv, levels)
    gate = _session_gate(ctx, out)
    blocked = plan["blocked"] + gate
    out["entry"], out["stop"] = plan["entry"], plan["stop"]
    out["targets"] = [t for t in (plan["t1"], plan["t2"]) if t is not None]
    out["rr"] = plan["rr"]
    out["why"] += plan["notes"]
    if blocked:
        out["signal"] = "WAIT"
        out["headline"] = "WAIT - the %s setup is confirmed but fails a trade check" % ("bullish" if sup else "bearish")
        out["blocked"] += blocked
        out["confirmed_by"] = out["confirmed_by"]
        return out
    out["headline"] = "%s - confirmed %s reversal at %s %s" % (mine, "bullish" if sup else "bearish",
                                                                   "support" if sup else "resistance", zone["name"])
    out["entry_condition"] = ("Enter on the next candle near %s (do not chase: skip it if price is already %s %s). "
                              "Entry is valid for 2 candles only." % (
                                  _n(plan["entry"]), "above" if sup else "below",
                                  _n(plan["entry"] + (1 if sup else -1) * P["chase_atr"] * atr)))
    out["invalidation"] += [
        "A candle closes %s %s (stop-loss)." % ("below" if sup else "above", _n(plan["stop"])),
        "A candle closes %s the zone (%s) - a break, not a reversal." % (
            "below" if sup else "above", _n(zone["lo"] if sup else zone["hi"])),
        "Not entered within 2 candles, or price has moved %s ATR beyond the entry: the setup has gone stale." % _n(P["chase_atr"], 1)]
    return out


def _evidence_text(z: dict) -> str:
    sh = z.get("share_est")
    part = "tested %d time(s) as a %s" % (z["reactions"], z["role"])
    if sh is not None:
        part += ", estimated %s share of its volume %.0f%% (estimate, not real order flow)" % (
            "buy" if z["role"] == "support" else "sell", 100.0 * sh)
    else:
        part += ", no volume data for dominance"
    return "Evidence: score %.0f/100, volume density %.1fx, %s" % (z["score"], z["density"], part)


def _components(ctx, i, zone, rv, sup, levels, out) -> List[dict]:
    """The four components' verdicts. status True = confirms, False = contradicts, None = cannot be checked / neutral."""
    A, P = ctx["A"], ctx["params"]
    read = _volume_texts(ctx, i)
    comps = []
    # 1 candle volume
    if not ctx["vol_ok"]:
        c1 = _comp(NAMES[0], None, "No volume data - not judged. " + read)
    elif zone is None or rv is None or not rv["ok"]:
        c1 = _comp(NAMES[0], None, "Latest candle: " + read)
    else:
        good = rv["vol_support"] and rv["pressure_support"]
        c1 = _comp(NAMES[0], bool(good), ("Confirms: " if good else "Does not confirm: ") + read)
    comps.append(c1)
    # 2 price volume
    if not ctx["vol_ok"]:
        c2 = _comp(NAMES[1], None, "No volume data - volume by price cannot be built (the zone is judged by price only).")
    elif zone is None:
        c2 = _comp(NAMES[1], None, "Not at a level.")
    else:
        sh = zone.get("share_est")
        if sh is None:
            c2 = _comp(NAMES[1], None, "No estimate available.")
        else:
            ok = sh >= P["ok_share"] and zone["density"] >= P["min_density"]
            who = "buyer" if zone["role"] == "support" else "seller"
            c2 = _comp(NAMES[1], bool(ok), "%s: volume here is %.1fx a typical price bin and the ESTIMATED %s share is %.0f%%." % (
                "Confirms" if ok else "Does not confirm", zone["density"], who, 100.0 * sh))
    comps.append(c2)
    # 3 price action
    if zone is None or rv is None:
        beh = PAE.describe_recent(A, ctx["PA"], i)
        comps.append(_comp(NAMES[2], None, "; ".join(beh) if beh else "No notable candle structure."))
    elif rv["ok"]:
        comps.append(_comp(NAMES[2], True, "; ".join(rv["reasons"])))
    elif rv["trigger"] and any("closed through" in m for m in rv["missing"]):
        comps.append(_comp(NAMES[2], False, "; ".join(rv["missing"])))
    else:
        comps.append(_comp(NAMES[2], None, "; ".join(rv["missing"]) or "No trigger yet."))
    # 4 support / resistance
    if zone is None:
        have = ", ".join(_zone_text(levels[r]) for r in SR.ROLES if levels.get(r))
        comps.append(_comp(NAMES[3], None, "Active levels: " + (have or "none")))
    else:
        comps.append(_comp(NAMES[3], True, "Price is at %s; the level is valid (%s)." % (_zone_text(zone), "support" if sup else "resistance")))
    return comps


def _between(ctx, i, position, levels, out) -> dict:
    """Price is not at any level."""
    A = ctx["A"]
    price, atr = out["price"], out["atr"]
    sup = [levels[r] for r in ("S1", "S2") if levels.get(r)]
    res = [levels[r] for r in ("R1", "R2") if levels.get(r)]
    parts = []
    if sup:
        parts.append("%s is %.1f ATR below" % (sup[0]["name"], (price - sup[0]["mid"]) / atr))
    if res:
        parts.append("%s is %.1f ATR above" % (res[0]["name"], (res[0]["mid"] - price) / atr))
    out["why"].append("Price %s is between the levels: %s. A trade needs a confirmed reversal AT a level." % (_n(price), "; ".join(parts) or "no level near"))
    out["components"] = _components(ctx, i, None, None, None, levels, out)
    if position == "none":
        out["headline"] = "WAIT - price is between levels; nothing to confirm yet"
        out["entry_condition"] = "Wait for price to reach %s and show a confirmed reversal." % (
            " or ".join(z["name"] for z in (sup[:1] + res[:1])) or "a level")
    else:
        out["signal"] = "HOLD"
        out["headline"] = "HOLD - no exit signal: price is between levels"
        out["entry_condition"] = "Keep your %s position and your stop; act only at a level." % position
    inv = []
    if position == "long" and sup:
        inv.append("Exit if a candle closes below %s (support %s)." % (_n(sup[0]["lo"] - ctx["params"]["break_atr"] * atr), sup[0]["name"]))
    if position == "short" and res:
        inv.append("Exit if a candle closes above %s (resistance %s)." % (_n(res[0]["hi"] + ctx["params"]["break_atr"] * atr), res[0]["name"]))
    out["invalidation"] += inv
    return out


# --------------------------------------------------------------------------
# one call for the screen
# --------------------------------------------------------------------------
def evaluate(df: pd.DataFrame, tf: str = "15m", params: Optional[dict] = None, position: str = "none",
             volume_ok: Optional[bool] = None, volume_source: str = "") -> dict:
    """Everything the Strategy tab shows for the latest closed candle."""
    ctx = build_context(df, tf, params, volume_ok, volume_source)
    n = ctx["A"]["n"]
    res = {"ctx": ctx, "ok": n > 0 and ctx["track"]["ok"], "n": n, "tf": tf}
    if n == 0:
        res["decision"] = None
        res["why"] = "no candles"
        return res
    i = n - 1
    res["decision"] = decide(ctx, i, position)
    res["why"] = ctx["track"]["why"] if not ctx["track"]["ok"] else ""
    res["levels"] = res["decision"]["levels"] if res["decision"] else {}
    A = ctx["A"]
    a = VP.session_start_index(A, i, ctx["params"]["profile_sessions"])
    res["profile"] = VP.volume_profile_arr(A, a, i, ctx["params"], ctx["vol_ok"], atr_ref=float(A["atr"][i]))
    res["recent"] = ctx["tbl"].tail(6)
    res["events"] = [e for e in ctx["track"]["events"]] if ctx["track"]["ok"] else []
    return res


LOADED = True        # last line - if it is missing, the file was cut off while copying
