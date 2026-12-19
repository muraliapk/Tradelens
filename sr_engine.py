"""
Market Lens - strategy engine, part 3: dynamic support and resistance (S1, S2, R1, R2).

The idea
  * Levels come from many candles (about 12 sessions), not from one swing:
      - price-volume distribution: high-volume nodes of the volume profile (vp_engine),
      - price action: swing pivots that repeat (or that happened on heavy volume),
    merged into zones, then each zone is SCORED from evidence: volume density, how often price really REACTED there,
    the ESTIMATED buy / sell share of the volume there, how recent the last test was.
  * A support must have buyers' evidence AT that zone (price came down to it and bounced, estimated buy share not
    seller-dominated). A resistance must have sellers' evidence. A zone's old role does NOT carry over: a broken
    resistance becomes a support candidate only if price later comes back to it and buyers defend it.
  * S1 / S2 = the nearest two valid supports below price, R1 / R2 = the nearest two valid resistances above price.
    If fewer than two are valid, fewer are shown. Nothing is invented. Evidence is never "projected".
  * Levels are FROZEN. They change only after a significant break is confirmed by ALL of:
      1. a candle closes beyond the zone by at least `break_atr` ATRs,
      2. volume confirms (relative volume >= `vol_confirm` on the break candle, or on it and the next one together),
      3. price SUSTAINS beyond the level (>= `sustain_bars` consecutive closes, none back inside),
      4. a new price-volume distribution exists (>= `dist_bars` candles traded beyond and >= 60% of their volume is beyond),
      5. price action supports it (no opposite rejection candle, no fading).
    If the break fails (price closes back inside) or never confirms within `pending_max` candles, the old levels stay.
    When a confirmed break replaces levels, the old ones leave the chart and are kept only in the research log
    (`events`), together with the reason.
  * One extra rule: once per session, an EMPTY slot (fewer than 2 supports or 2 resistances) is filled if new evidence
    makes a zone valid. Existing levels are never moved or removed by this - except a level that price has left more than
    `max_dist_atr` behind, which counts as an empty slot and is replaced only when a nearer zone has real evidence.

The tracker walks the candles in order, one at a time, and only ever uses candles up to the current one, so replaying
history gives exactly what the live app would have shown at that moment (no look-ahead).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

import pa_engine as PAE
import vp_engine as VP

DEFAULTS = {
    "warm_sessions": 5,        # full sessions needed before the first levels are drawn
    "min_window_bars": 60,     # fewest candles in the zone-building window
    "profile_sessions": 12,
    "break_atr": 0.2, "vol_confirm": 1.3, "sustain_bars": 2, "dist_bars": 3, "pending_max": 8, "beyond_share": 0.6,
    "react_atr": 0.5, "react_bars": 4,
    "gap_atr": 0.5,            # S2 / R2 must be at least this far from S1 / R1
    "max_dist_atr": 12.0,      # levels farther than this from price are not shown
    "min_score": 45.0, "min_density": 1.0, "min_share": 0.50,   # min_share: est. buyers (support) / sellers (resistance) must be the larger side
    "pivot_k": 3, "pivot_cluster_atr": 0.5, "min_half_atr": 0.2, "max_width_atr": 1.0,
}
ROLES = ("S1", "S2", "R1", "R2")


def _p(params: Optional[dict]) -> dict:
    out = dict(DEFAULTS)
    if params:
        out.update({k: v for k, v in params.items() if k in DEFAULTS})
    return out


def _pp(p: dict) -> dict:
    """Parameters handed to the volume / price-action modules (they ignore keys they do not know)."""
    return p


# --------------------------------------------------------------------------
# candidate zones
# --------------------------------------------------------------------------
def _pivot_zones(A, a: int, i: int, p: dict, atr: float):
    k = int(p["pivot_k"])
    h, l = A["h"], A["l"]
    pts = []
    for j in range(a + k, i - k + 1):
        if h[j] >= h[j - k:j + k + 1].max() and h[j] > h[j - 1]:
            pts.append((float(h[j]), j))
        if l[j] <= l[j - k:j + k + 1].min() and l[j] < l[j - 1]:
            pts.append((float(l[j]), j))
    if not pts:
        return []
    pts.sort()
    groups, cur = [], [pts[0]]
    cl = p["pivot_cluster_atr"] * atr
    for pt in pts[1:]:
        if pt[0] - cur[-1][0] <= cl:
            cur.append(pt)
        else:
            groups.append(cur)
            cur = [pt]
    groups.append(cur)
    out = []
    rv = A["rvol"]
    for g in groups:
        prices = [x[0] for x in g]
        heavy = any(np.isfinite(rv[x[1]]) and rv[x[1]] >= 1.5 for x in g)
        if len(g) >= 2 or heavy:
            out.append([min(prices) - 0.1 * atr, max(prices) + 0.1 * atr, "swing pivots (%d)" % len(g)])
    return out


def _forward(A, a: int, i: int, rb: int):
    """For every candle k in a..i: the highest high / lowest low / lowest close / highest close of the NEXT rb candles
    (NaN where fewer than rb candles exist yet, so a reaction is only counted once its follow-through is complete)."""
    L = i - a + 1
    nan = np.full(L, np.nan)
    out = [nan.copy() for _ in range(4)]
    if L > rb:
        from numpy.lib.stride_tricks import sliding_window_view as swv
        h, l, c = A["h"][a:i + 1], A["l"][a:i + 1], A["c"][a:i + 1]
        m = L - rb
        out[0][:m] = swv(h[1:], rb).max(axis=1)[:m]
        out[1][:m] = swv(l[1:], rb).min(axis=1)[:m]
        out[2][:m] = swv(c[1:], rb).min(axis=1)[:m]
        out[3][:m] = swv(c[1:], rb).max(axis=1)[:m]
    return out


def _reactions(A, a: int, i: int, lo: float, hi: float, role: str, F, p: dict):
    """How many separate times price REACTED at this zone in this role, and the mean relative volume of those candles."""
    fmax, fmin, fcmin, fcmax = F
    sl = slice(a, i + 1)
    h, l, c, atr = A["h"][sl], A["l"][sl], A["c"][sl], A["atr"][sl]
    mid = (lo + hi) / 2.0
    prev_c = np.r_[np.nan, c[:-1]]
    if role == "support":
        probe = (l <= hi + 0.1 * atr) & (l >= lo - 0.35 * atr)
        keep = c >= lo - 0.1 * atr
        approach = prev_c > mid
        follow = ((fmax - hi) >= p["react_atr"] * atr) & (fcmin >= lo - 0.2 * atr)
    else:
        probe = (h >= lo - 0.1 * atr) & (h <= hi + 0.35 * atr)
        keep = c <= hi + 0.1 * atr
        approach = prev_c < mid
        follow = ((lo - fmin) >= p["react_atr"] * atr) & (fcmax <= hi + 0.2 * atr)
    mask = probe & keep & approach & follow & np.isfinite(fmax)
    cnt, last, rvs = 0, -99, []
    for k in np.flatnonzero(mask):
        if k - last > p["react_bars"]:
            cnt += 1
            r = A["rvol"][a + k]
            if np.isfinite(r):
                rvs.append(float(r))
        last = int(k)
    return cnt, (float(np.mean(rvs)) if rvs else float("nan"))


def compute_zones(A, i: int, p: dict, since: Optional[int] = None, price: Optional[float] = None) -> dict:
    """All valid support / resistance zones as of candle i (a list; the caller picks S1, S2, R1, R2).
    since: candle where the current price structure began (the last confirmed break). A zone that price has come back to at
    least 3 times since then is judged on the volume traded SINCE then (the new distribution), not on the old structure."""
    res = {"valid": [], "all": [], "profile": None, "why": ""}
    a = VP.session_start_index(A, i, p["profile_sessions"])
    if i - a + 1 < p["min_window_bars"]:
        res["why"] = "not enough candles yet (%d of %d)" % (i - a + 1, p["min_window_bars"])
        return res
    atr = float(A["atr"][i])
    price = float(A["c"][i]) if price is None else float(price)     # price: the reference for "below = support, above = resistance"
    if not atr > 0:
        res["why"] = "no volatility measure yet"
        return res
    prof = VP.volume_profile_arr(A, a, i, p, A["vol_ok"], atr_ref=atr)
    res["profile"] = prof
    if not prof["ok"]:
        res["why"] = "no price range in the window"
        return res
    raw = [[z["lo"], z["hi"], "volume node"] for z in prof["hvn"]]
    raw += _pivot_zones(A, a, i, p, atr)
    raw.sort(key=lambda z: z[0])
    merged: List[list] = []
    for z in raw:
        if merged and z[0] <= merged[-1][1] + 0.25 * atr:
            merged[-1][1] = max(merged[-1][1], z[1])
            if z[2] not in merged[-1][2]:
                merged[-1][2] += " + " + z[2]
        else:
            merged.append(list(z))
    F = _forward(A, a, i, p["react_bars"])
    prof_since = None
    if since is not None and since > a and i - since >= 4:
        prof_since = VP.volume_profile_arr(A, since, i, p, A["vol_ok"], atr_ref=atr)
    bars_day = max(1.0, (i - a + 1) / max(1, len(np.unique(A["day"][a:i + 1]))))
    mids, tot = prof["mids"], prof["total"]
    for lo, hi, src in merged:
        width = hi - lo
        m = (mids >= lo) & (mids <= hi)
        center = float(np.average(mids[m], weights=tot[m])) if (m.any() and tot[m].sum() > 0) else (lo + hi) / 2.0
        half = max(p["min_half_atr"] * atr, min(width / 2.0, 0.5 * p["max_width_atr"] * atr))
        lo, hi = center - half, center + half
        st = VP.zone_stats(prof, lo, hi)
        touched = np.flatnonzero((A["h"][a:i + 1] >= lo) & (A["l"][a:i + 1] <= hi))
        last_touch = int(a + touched[-1]) if len(touched) else -1
        age_sessions = (i - last_touch) / bars_day if last_touch >= 0 else 99.0
        rec = 10.0 if age_sessions <= 1 else (6.0 if age_sessions <= 3 else 2.0)
        for role in ("support", "resistance"):
            if role == "support" and not center < price - 0.1 * atr:
                continue
            if role == "resistance" and not center > price + 0.1 * atr:
                continue
            n_re, rv_re = _reactions(A, a, i, lo, hi, role, F, p)
            share = st["buy_share"] if role == "support" else st["sell_share"]
            basis = "last %d sessions" % p["profile_sessions"]
            if prof_since is not None and prof_since["ok"] and share is not None and \
                    int(((A["h"][since:i + 1] >= lo) & (A["l"][since:i + 1] <= hi)).sum()) >= 3:
                st_n = VP.zone_stats(prof_since, lo, hi)
                if st_n["buy_share"] is not None:
                    share = st_n["buy_share"] if role == "support" else st_n["sell_share"]
                    basis = "since the last confirmed break"
            dens_pts = min(max((st["density"] - 1.0) / 1.5, 0.0), 1.0) * 30.0
            react_pts = min(n_re, 3) / 3.0 * 35.0
            if share is not None:
                share_pts = min(max((share - 0.45) / 0.15, 0.0), 1.0) * 15.0
                rv_pts = (min(max((rv_re - 0.8) / 0.7, 0.0), 1.0) * 10.0) if np.isfinite(rv_re) else 0.0
                score = dens_pts + react_pts + share_pts + rec + rv_pts
            else:
                score = (dens_pts + react_pts + rec) / 0.75          # no volume data: score out of what can be measured
            why = []
            min_re = 1 if share is not None else 2
            if n_re < min_re:
                why.append("price has not reacted here as a %s (%d of %d needed)" % (role, n_re, min_re))
            if st["density"] < p["min_density"]:
                why.append("not a busy price area")
            if share is not None and share < p["min_share"]:
                why.append("estimated volume here is dominated by the other side")
            if score < p["min_score"]:
                why.append("evidence score %.0f is below %.0f" % (score, p["min_score"]))
            z = {"lo": float(lo), "hi": float(hi), "mid": float(center), "role": role, "score": float(min(score, 100.0)),
                 "density": float(st["density"]), "share_est": share, "reactions": int(n_re),
                 "react_rvol": rv_re, "last_touch": last_touch, "sources": src, "valid": not why, "why_not": why,
                 "volume_known": share is not None, "share_basis": basis}
            res["all"].append(z)
            if z["valid"]:
                res["valid"].append(z)
    return res


def select_levels(valid: List[dict], price: float, atr: float, p: dict) -> Dict[str, Optional[dict]]:
    """S1, S2 = nearest two valid supports below price; R1, R2 = nearest two valid resistances above."""
    out: Dict[str, Optional[dict]] = {r: None for r in ROLES}
    sup = sorted([z for z in valid if z["role"] == "support" and z["mid"] < price - 0.1 * atr], key=lambda z: -z["mid"])
    res = sorted([z for z in valid if z["role"] == "resistance" and z["mid"] > price + 0.1 * atr], key=lambda z: z["mid"])
    for lst, names, sign in ((sup, ("S1", "S2"), -1), (res, ("R1", "R2"), 1)):
        chosen: List[dict] = []
        for z in lst:
            if abs(z["mid"] - price) > p["max_dist_atr"] * atr:
                break
            if chosen and abs(chosen[-1]["mid"] - z["mid"]) < p["gap_atr"] * atr:
                continue
            chosen.append(z)
            if len(chosen) == 2:
                break
        for nm, z in zip(names, chosen):
            out[nm] = dict(z, name=nm)
    return out


def _brief(levels: Optional[Dict[str, Optional[dict]]]) -> List[dict]:
    if not levels:
        return []
    return [{"name": k, "mid": round(levels[k]["mid"], 2), "lo": round(levels[k]["lo"], 2), "hi": round(levels[k]["hi"], 2),
             "score": round(levels[k]["score"])} for k in ROLES if levels.get(k)]


def _overlap(z1: dict, z2: dict, atr: float) -> bool:
    return z1["lo"] <= z2["hi"] + 0.3 * atr and z2["lo"] <= z1["hi"] + 0.3 * atr


# --------------------------------------------------------------------------
# the tracker: walks the candles in order, changes levels only on a confirmed structure change
# --------------------------------------------------------------------------
def break_checks(A, PA, pending: dict, i: int, p: dict) -> dict:
    """The five conditions for a pending break, using candles pending['bar'] .. i only."""
    b, d, lvl = pending["bar"], pending["dir"], pending["level"]
    edge = lvl["hi"] if d > 0 else lvl["lo"]
    n_bars = i - b + 1
    chk = {"edge": float(edge), "bars": n_bars}
    chk["c1_close_beyond"] = True
    if A["vol_ok"]:
        r_b = A["rvol"][b] if np.isfinite(A["rvol"][b]) else 0.0
        if i >= b + 1:
            r2 = A["rvol"][b + 1] if np.isfinite(A["rvol"][b + 1]) else 0.0
            r_pair = (r_b + r2) / 2.0
        else:
            r_pair = r_b
        chk["rvol"] = float(max(r_b, r_pair))
        chk["c2_volume"] = bool(chk["rvol"] >= p["vol_confirm"])
    else:
        chk["rvol"] = None
        chk["c2_volume"] = None                      # no volume data: this test cannot be made (waived, and said so)
    chk["c3_sustain"] = bool(PAE.sustained_beyond(A, edge, d, b, i) and n_bars >= p["sustain_bars"])
    share = 0.0
    c4 = False
    if n_bars >= p["dist_bars"]:
        prof = VP.volume_profile_arr(A, b, i, p, A["vol_ok"], atr_ref=float(A["atr"][i]))
        if prof["ok"]:
            tot = prof["total"]
            m = prof["mids"] > edge if d > 0 else prof["mids"] < edge
            share = float(tot[m].sum() / tot.sum()) if tot.sum() > 0 else 0.0
            c4 = share >= p["beyond_share"]
    chk["beyond_share"] = share
    chk["c4_new_distribution"] = bool(c4)
    sup = PAE.break_supported(A, PA, d, b, i)
    chk["c5_price_action"] = bool(sup["ok"])
    chk["pa_why"] = sup["why"]
    chk["all"] = bool(chk["c3_sustain"] and chk["c4_new_distribution"] and chk["c5_price_action"]
                      and chk["c2_volume"] is not False)
    return chk


def track(A: Dict[str, np.ndarray], PA: Dict[str, np.ndarray], params: Optional[dict] = None) -> dict:
    """
    Walk the candles in order. Returns
      ok, why, start,
      snaps[i]  the active levels as of candle i  ({'S1','S2','R1','R2'} -> zone dict or None; None before `start`)
      pend[i]   the break being watched as of candle i (or None)
      events    the research log: init / update / fill / false break / unconfirmed, with time and reason
    """
    p = _p(params)
    n = A["n"]
    res = {"ok": False, "why": "", "start": None, "snaps": [None] * n, "pend": [None] * n, "events": [], "params": p, "n": n}
    days = np.unique(A["day"]) if n else np.zeros(0)
    if n == 0 or len(days) <= p["warm_sessions"]:
        res["why"] = "needs more than %d sessions of candles (have %d)" % (p["warm_sessions"], len(days))
        return res
    first_new = int(np.searchsorted(A["day"], days[p["warm_sessions"]], side="left"))
    s = first_new - 1
    if s < p["min_window_bars"] - 1:
        res["why"] = "not enough candles before the first levels"
        return res
    idx = A["idx"]
    bars_day = max(1, int(round((s + 1) / p["warm_sessions"])))          # candles per session, measured on the warm-up only
    events = res["events"]
    zones0 = compute_zones(A, s, p)
    cur = select_levels(zones0["valid"], float(A["c"][s]), float(A["atr"][s]), p)
    events.append({"idx": s, "time": idx[s], "kind": "init", "reason": "first levels from the last %d sessions" % p["warm_sessions"],
                   "old": [], "new": _brief(cur)})
    pending: Optional[dict] = None
    last_fill = s
    since: Optional[int] = None
    for i in range(s, n):
        if i > s:
            c_i, atr_i = float(A["c"][i]), float(A["atr"][i])
            buf = p["break_atr"] * atr_i
            if pending is not None:
                b, d, lvl = pending["bar"], pending["dir"], pending["level"]
                edge = lvl["hi"] if d > 0 else lvl["lo"]
                back = c_i <= edge if d > 0 else c_i >= edge
                dismiss = None
                if back:
                    events.append({"idx": i, "time": idx[i], "kind": "false break",
                                   "reason": "price pushed through %s (%.2f) but closed back inside - old levels kept" % (
                                       lvl["name"], edge), "old": [], "new": []})
                    pending = None
                else:
                    chk = break_checks(A, PA, pending, i, p)
                    pending["checks"] = chk
                    if chk["all"]:
                        cur, ev = _confirm(A, cur, pending, chk, i, p)
                        events.append(ev)
                        since = pending["bar"]
                        pending = None
                        last_fill = i
                    elif i >= b + 1 and chk["c2_volume"] is False:
                        dismiss = "volume did not confirm the break (%.1fx normal, needs %.1fx)" % (chk["rvol"], p["vol_confirm"])
                    elif i - b >= p["pending_max"]:
                        dismiss = "it did not get all the confirmations within %d candles" % p["pending_max"]
                if dismiss:
                    pending = None
                    cur, ev = _retire(cur, lvl, dismiss, c_i, buf, i, idx[i])
                    if ev is not None:
                        events.append(ev)
            ups = [z for z in (cur["R1"], cur["R2"]) if z and c_i > z["hi"] + buf]
            dns = [z for z in (cur["S1"], cur["S2"]) if z and c_i < z["lo"] - buf]
            new_dir, lvl = 0, None
            if ups:
                new_dir, lvl = 1, min(ups, key=lambda z: z["mid"])
            elif dns:
                new_dir, lvl = -1, max(dns, key=lambda z: z["mid"])
            if new_dir and (pending is None or pending["dir"] != new_dir):
                pending = {"dir": new_dir, "level": lvl, "bar": i, "time": idx[i], "checks": None}
            stale = any(z and abs(z["mid"] - c_i) > p["max_dist_atr"] * atr_i for z in cur.values())
            if pending is None and (stale or sum(1 for r in ROLES if cur[r]) < 4) and i - last_fill >= bars_day:
                last_fill = i
                z2 = compute_zones(A, i, p, since)
                cur2, ev = _fill(cur, z2, c_i, atr_i, i, idx[i], p)
                if ev is not None:
                    cur = cur2
                    events.append(ev)
        res["snaps"][i] = cur
        res["pend"][i] = dict(pending) if pending is not None else None
    res["ok"] = True
    res["start"] = s
    return res


def relabel(levels: Dict[str, Optional[dict]], price: float) -> Dict[str, Optional[dict]]:
    """Names by distance: the nearest support below is S1, the next S2; the nearest resistance above is R1, the next R2."""
    sup = sorted([z for z in levels.values() if z and z["role"] == "support"], key=lambda z: -z["mid"])
    res = sorted([z for z in levels.values() if z and z["role"] == "resistance"], key=lambda z: z["mid"])
    out: Dict[str, Optional[dict]] = {r: None for r in ROLES}
    for nm, z in zip(("S1", "S2"), sup[:2]):
        out[nm] = dict(z, name=nm)
    for nm, z in zip(("R1", "R2"), res[:2]):
        out[nm] = dict(z, name=nm)
    return out


def active(levels: Optional[Dict[str, Optional[dict]]], price: float, atr: float = 0.0) -> Dict[str, Optional[dict]]:
    """The levels that are on their proper side of `price` right now (a support must be below, a resistance above)."""
    out: Dict[str, Optional[dict]] = {r: None for r in ROLES}
    if not levels:
        return out
    for r in ROLES:
        z = levels.get(r)
        if z and ((z["role"] == "support" and z["mid"] < price) or (z["role"] == "resistance" and z["mid"] > price)):
            out[r] = z
    return out


def _retire(cur, lvl, why: str, price: float, buf: float, i: int, ts):
    """An unconfirmed break: if price still sits beyond the zone it can no longer be a support / resistance on that side,
    so it stops being shown. No replacement is invented - the empty slot is only filled later by real evidence."""
    beyond = price > lvl["hi"] + buf if lvl["role"] == "resistance" else price < lvl["lo"] - buf
    if not beyond:
        return cur, None
    keep = {r: (z if (z and z["mid"] != lvl["mid"]) else None) for r, z in cur.items()}
    new = relabel(keep, price)
    return new, {"idx": i, "time": ts, "kind": "retired",
                 "reason": "%s (%.2f) retired: price closed beyond it but %s - it is no longer shown as a %s" % (
                     lvl["name"], lvl["mid"], why, lvl["role"]),
                 "old": _brief(cur), "new": _brief(new)}


def _confirm(A, cur, pending, chk, i: int, p: dict):
    """A break is confirmed: recompute from fresh evidence, keep still-valid old levels, log old -> new with the reason."""
    price, atr = float(A["c"][i]), float(A["atr"][i])
    z_new = compute_zones(A, i, p, since=pending["bar"])
    pool = list(z_new["valid"])
    for r in ROLES:
        z = cur.get(r)
        if not z:
            continue
        still = (z["role"] == "support" and z["mid"] < price - 0.1 * atr and price >= z["lo"] - p["break_atr"] * atr) or \
                (z["role"] == "resistance" and z["mid"] > price + 0.1 * atr and price <= z["hi"] + p["break_atr"] * atr)
        if still and not any(_overlap(z, q, atr) and q["role"] == z["role"] for q in pool):
            pool.append(z)                            # old evidence is kept when nothing newer replaces it
    new = select_levels(pool, price, atr, p)
    lvl = pending["level"]
    d = pending["dir"]
    vol_txt = ("volume %.1fx normal" % chk["rvol"]) if chk["rvol"] is not None else "volume not available (test waived)"
    reason = ("%s %s at %.2f: %s, %d closes held beyond it, %.0f%% of the new volume traded beyond it, price action supportive" % (
        lvl["name"], "broken upward" if d > 0 else "broken downward", chk["edge"], vol_txt, chk["bars"],
        100.0 * chk["beyond_share"]))
    if not any(new[r] for r in ROLES):
        reason += "; no valid level has enough evidence yet, so none is shown"
    ev = {"idx": i, "time": A["idx"][i], "kind": "update", "reason": reason, "old": _brief(cur), "new": _brief(new),
          "checks": chk, "dir": d, "level_name": lvl["name"], "since": pending["bar"]}
    return new, ev


def _fill(cur, z2, price: float, atr: float, i: int, ts, p: dict):
    """Add valid zones for EMPTY slots only. Nothing existing is moved or removed - except a level that price has left
    more than `max_dist_atr` behind: it is no longer a 'nearest' level, so it counts as an empty slot (and is dropped only
    when a nearer level with real evidence takes its place)."""
    far = p["max_dist_atr"] * atr
    gone = [cur[r] for r in ROLES if cur[r] and abs(cur[r]["mid"] - price) > far]
    have_s = [cur[r] for r in ("S1", "S2") if cur[r] and abs(cur[r]["mid"] - price) <= far]
    have_r = [cur[r] for r in ("R1", "R2") if cur[r] and abs(cur[r]["mid"] - price) <= far]
    if len(have_s) >= 2 and len(have_r) >= 2:
        return cur, None
    pool = list(have_s) + list(have_r)
    added = []
    for z in z2["valid"]:
        side = have_s if z["role"] == "support" else have_r
        if len(side) >= 2:
            continue
        if any(_overlap(z, q, atr) and q["role"] == z["role"] for q in pool):
            continue
        pool.append(z)
        side.append(z)
        added.append(z)
    if not added:
        return cur, None
    new = select_levels(pool, price, atr, p)
    keep_far = [g for g in gone if not any(a["role"] == g["role"] for a in added)]     # nothing nearer on that side: keep it
    if keep_far:
        new = relabel({"%d" % k: z for k, z in enumerate([q for q in new.values() if q] + keep_far)}, price)
    # never drop an existing level because of ordering / distance rules
    for q in have_s + have_r:
        if not any(new[r] and new[r]["mid"] == q["mid"] for r in ROLES):
            return cur, None
    left = [g for g in gone if not any(new[r] and new[r]["mid"] == g["mid"] for r in ROLES)]
    why = "empty slot filled by new evidence: " + ", ".join(
        "%s %.2f" % (new[r]["name"], new[r]["mid"]) for r in ROLES if new[r] and any(new[r]["mid"] == z["mid"] for z in added))
    if left:
        why += "; replaced %s (price is more than %.0f ATR away from it)" % (
            ", ".join("%.2f" % g["mid"] for g in left), p["max_dist_atr"])
    return new, {"idx": i, "time": ts, "kind": "fill",
                 "reason": why,
                 "old": _brief(cur), "new": _brief(new)}


LOADED = True        # last line - if it is missing, the file was cut off while copying
