"""
Market Lens - option-chain layer for NIFTY 50 and BANK NIFTY (no Streamlit in this file).

The person downloads the option-chain CSV from NSE by hand and uploads it. This module
  * reads that CSV (Indian number format, "-" = no value) and checks it belongs to the box it was uploaded in,
  * keeps ONLY the latest file per index: a newer file replaces the older one completely (old numbers are never mixed in),
  * analyses it: OI walls (call walls above price = resistance, put walls below = support), PCR, max pain, the expected move
    (ATM straddle), a rule-based bias,
  * gives the strategy an OI-based stop-loss and targets for NIFTY / BANK NIFTY (stocks are never touched),
  * quotes the real premium of the strike to buy and an estimated delta read from the neighbouring strikes.

Honest limits (also shown on screen)
  * A file is ONE snapshot taken at one moment. The CSV has no time stamp and no index level, so the time is when it was
    uploaded and the level is read from put-call parity; a file whose level is far from the live price is treated as old.
  * "Call OI = resistance, put OI = support" assumes the open interest was written by option sellers. NSE does not say who wrote it.
    Every reading here is an estimate ("est.") and none of it is back-tested (there is no history to test on).
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd

SLOTS = ("NIFTY 50", "BANK NIFTY")
KEY = {"NIFTY 50": "chain_nifty", "BANK NIFTY": "chain_banknifty"}
LOG_KEY = "chain_log"
LOG_KEEP = 40
TRIM_PCT = 10.0                      # strikes farther than this from the level are not stored
COLS = ("k", "c_oi", "c_chg", "c_vol", "c_iv", "c_ltp", "c_bid", "c_ask", "p_oi", "p_chg", "p_vol", "p_iv", "p_ltp", "p_bid", "p_ask")

DEFAULTS = {
    "chain_max_age": 90.0,           # minutes a file stays valid for decisions (and the same trading day only)
    "chain_wall_pct": 3.5,           # OI walls are looked for within this % of the price
    "chain_key_share": 0.5,          # a "key" wall holds at least this share of the biggest wall on its side
    "chain_stop_min_atr": 1.25,      # the stop is never closer than this many ATR ...
    "chain_noise_frac": 0.30,        # ... or this share of the expected one-day move (from the option IV), whichever is larger
    "chain_stop_max_atr": 3.5, "chain_cap_frac": 0.70,     # and never farther than this (the larger of the two)
    "chain_pad_atr": 0.25,           # the stop goes this far beyond the OI wall it hides behind
    "chain_target_pad_atr": 0.10,    # a target is set this far before the OI wall that is likely to stop price
    "chain_gate": 40,              # bias score (-100..+100) that blocks a trade on the opposite side
    "chain_mismatch_warn": 0.8, "chain_mismatch_stale": 1.5,   # % gap between the file's level and the live price
}


class ChainError(Exception):
    """The file cannot be used - the message says why, in plain words."""


def _p(P: Optional[dict], name: str) -> float:
    v = (P or {}).get(name)
    return float(DEFAULTS[name] if v is None else v)


def slot_for(symbol: str) -> Optional[str]:
    s = str(symbol or "").upper().replace("_", " ").strip()
    if s in ("BANK NIFTY", "BANKNIFTY", "NIFTY BANK", "^NSEBANK"):
        return "BANK NIFTY"
    if s in ("NIFTY 50", "NIFTY", "NIFTY50", "^NSEI"):
        return "NIFTY 50"
    return None


# --------------------------------------------------------------------------
# reading the CSV
# --------------------------------------------------------------------------
def _num(x) -> Optional[float]:
    if x is None:
        return None
    s = str(x).strip().replace(",", "").replace('"', "")
    if s in ("", "-", "--", "NA", "N/A", "nan", "NaN"):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


_NAME = {"OI": "oi", "OPEN INTEREST": "oi", "CHNG IN OI": "chg_oi", "CHANGE IN OI": "chg_oi", "VOLUME": "vol", "IV": "iv",
         "LTP": "ltp", "CHNG": "chg", "CHANGE": "chg", "BID QTY": "bid_qty", "BID QUANTITY": "bid_qty", "BID": "bid", "ASK": "ask",
         "ASK QTY": "ask_qty", "ASK QUANTITY": "ask_qty"}


def _decode(data) -> str:
    if isinstance(data, str):
        return data
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return data.decode(enc)
        except Exception:
            continue
    raise ChainError("The file could not be read as text. Download the option chain as CSV from NSE and upload that file.")


def _hint(filename: str) -> Tuple[Optional[str], Optional[str]]:
    """(index named in the file name, expiry date 'YYYY-MM-DD' named in the file name)"""
    name = str(filename or "").upper()
    idx = None
    if re.search(r"BANK[\s_-]*NIFTY", name):
        idx = "BANK NIFTY"
    elif "NIFTY" in name:
        idx = "NIFTY 50"
    exp = None
    m = re.search(r"(\d{1,2})[-_ ]([A-Z]{3})[-_ ](\d{4})", name)
    if m:
        try:
            exp = datetime.strptime("%s-%s-%s" % (m.group(1), m.group(2).title(), m.group(3)), "%d-%b-%Y").strftime("%Y-%m-%d")
        except ValueError:
            exp = None
    return idx, exp


def _implied(rows: List[dict]) -> Tuple[Optional[float], Optional[float]]:
    """(level from put-call parity near the money, strike step)"""
    ok = [r for r in rows if (r.get("c_ltp") or 0) > 0 and (r.get("p_ltp") or 0) > 0]
    ks = sorted(r["k"] for r in rows)
    step = None
    if len(ks) >= 3:
        diffs = sorted(b - a for a, b in zip(ks, ks[1:]) if b - a > 0)
        step = float(diffs[len(diffs) // 2]) if diffs else None
    if not ok:
        return None, step
    ok.sort(key=lambda r: abs(r["c_ltp"] - r["p_ltp"]))
    vals = sorted(r["k"] + r["c_ltp"] - r["p_ltp"] for r in ok[:3])
    return float(vals[len(vals) // 2]), step


def _max_pain(rows: List[dict]) -> Optional[float]:
    pts = [r for r in rows if r.get("c_oi") is not None or r.get("p_oi") is not None]
    if not pts:
        return None
    best, best_k = None, None
    for cand in pts:
        k = cand["k"]
        pain = sum(max(k - r["k"], 0.0) * (r.get("c_oi") or 0.0) + max(r["k"] - k, 0.0) * (r.get("p_oi") or 0.0) for r in pts)
        if best is None or pain < best:
            best, best_k = pain, k
    return float(best_k) if best_k is not None else None


def parse_csv(data, filename: str = "") -> dict:
    """Read an NSE option-chain CSV. Returns {rows, implied, step, stats, name_hint, expiry, sha, warnings}."""
    text = _decode(data)
    sha = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()
    table = list(csv.reader(io.StringIO(text)))
    head_i = None
    for i, row in enumerate(table[:15]):
        if any(str(c).strip().upper() in ("STRIKE", "STRIKE PRICE") for c in row):
            head_i = i
            break
    if head_i is None:
        raise ChainError("This does not look like an NSE option-chain file (no STRIKE column was found).")
    head = [str(c).strip().upper() for c in table[head_i]]
    k_idx = next(i for i, c in enumerate(head) if c in ("STRIKE", "STRIKE PRICE"))
    left, right = {}, {}
    for i, c in enumerate(head):
        nm = _NAME.get(c)
        if nm is None:
            continue
        (left if i < k_idx else right)[nm] = i
    need = ("oi", "ltp")
    if any(n not in left for n in need) or any(n not in right for n in need):
        raise ChainError("The file is missing the OI / LTP columns for calls or puts - download the full option chain from NSE.")

    def cell(row, idx):
        return _num(row[idx]) if idx is not None and idx < len(row) else None

    rows = []
    for row in table[head_i + 1:]:
        if k_idx >= len(row):
            continue
        k = _num(row[k_idx])
        if k is None or k <= 0:
            continue
        rows.append({"k": float(k),
                     "c_oi": cell(row, left.get("oi")), "c_chg": cell(row, left.get("chg_oi")), "c_vol": cell(row, left.get("vol")),
                     "c_iv": cell(row, left.get("iv")), "c_ltp": cell(row, left.get("ltp")), "c_bid": cell(row, left.get("bid")),
                     "c_ask": cell(row, left.get("ask")),
                     "p_oi": cell(row, right.get("oi")), "p_chg": cell(row, right.get("chg_oi")), "p_vol": cell(row, right.get("vol")),
                     "p_iv": cell(row, right.get("iv")), "p_ltp": cell(row, right.get("ltp")), "p_bid": cell(row, right.get("bid")),
                     "p_ask": cell(row, right.get("ask"))})
    rows.sort(key=lambda r: r["k"])
    if len(rows) < 10 or sum(1 for r in rows if (r["c_oi"] or 0) > 0 or (r["p_oi"] or 0) > 0) < 5:
        raise ChainError("Only %d usable strikes were found - the file looks empty or cut off. Download it again from NSE." % len(rows))
    implied, step = _implied(rows)
    stats = {"c_oi": float(sum(r["c_oi"] or 0 for r in rows)), "p_oi": float(sum(r["p_oi"] or 0 for r in rows)),
             "c_vol": float(sum(r["c_vol"] or 0 for r in rows)), "p_vol": float(sum(r["p_vol"] or 0 for r in rows)),
             "max_pain": _max_pain(rows), "strikes": len(rows)}
    hint, expiry = _hint(filename)
    warnings = []
    if implied is None:
        warnings.append("No strike has both a call and a put price, so the index level could not be read from the file.")
    return {"rows": rows, "implied": implied, "step": step, "stats": stats, "name_hint": hint, "expiry": expiry, "sha": sha, "warnings": warnings}


def check_upload(parsed: dict, slot: str, live_spot: Optional[float] = None) -> None:
    """Raise ChainError when the file was put in the wrong box (NIFTY file in the BANK NIFTY box or the reverse)."""
    if slot not in SLOTS:
        raise ChainError("Unknown index.")
    hint = parsed.get("name_hint")
    if hint and hint != slot:
        raise ChainError("The file name says %s, but you are uploading into the %s box. Use the other box." % (hint, slot))
    imp = parsed.get("implied")
    if live_spot and imp and abs(imp / live_spot - 1.0) > 0.08:
        raise ChainError("This file's index level is about %s but %s is at about %s now - it looks like the other index's file, "
                         "or a very old one." % (f"{imp:,.0f}", slot, f"{live_spot:,.0f}"))


# --------------------------------------------------------------------------
# storage form (kept in the journal's settings - the latest file replaces the previous one)
# --------------------------------------------------------------------------
def pack(parsed: dict, slot: str, uploaded_at, filename: str = "", expiry: Optional[str] = None) -> dict:
    imp = parsed.get("implied")
    rows = parsed["rows"]
    if imp:
        keep = [r for r in rows if abs(r["k"] / imp - 1.0) * 100.0 <= TRIM_PCT] or rows
    else:
        keep = rows
    return {"symbol": slot, "uploaded_at": pd.Timestamp(uploaded_at).strftime("%Y-%m-%dT%H:%M:%S"), "filename": str(filename or ""),
            "expiry": expiry or parsed.get("expiry"), "sha": parsed["sha"], "implied": imp, "step": parsed.get("step"),
            "stats": parsed["stats"], "cols": list(COLS), "rows": [[r.get(c) for c in COLS] for r in keep]}


def unpack(stored: dict) -> List[dict]:
    cols = stored.get("cols") or list(COLS)
    out = []
    for row in stored.get("rows") or []:
        out.append({c: (None if v is None else float(v)) for c, v in zip(cols, row)})
    out.sort(key=lambda r: r["k"])
    return out


def status(stored: Optional[dict], now, max_age: Optional[float] = None) -> dict:
    """Can this file be used for a decision right now? Same trading day, not too old, expiry not passed."""
    out = {"ok": False, "age_min": None, "why": "", "valid_until": None, "uploaded_at": None}
    if not stored or not stored.get("rows"):
        out["why"] = "No option-chain file has been uploaded for this index yet (Market tab, Option chain)."
        return out
    now = pd.Timestamp(now)
    up = pd.Timestamp(stored["uploaded_at"])
    age = (now - up).total_seconds() / 60.0
    lim = float(DEFAULTS["chain_max_age"] if max_age is None else max_age)
    out.update(age_min=age, uploaded_at=up, valid_until=up + pd.Timedelta(minutes=lim))
    if up.date() != now.date():
        out["why"] = "The uploaded file is from %s - upload today's option chain." % up.strftime("%d %b")
    elif age < -2.0:
        out["why"] = "The file's upload time is in the future - check the phone / server clock."
    elif age > lim:
        out["why"] = "The file was uploaded %d minutes ago (valid for %d) - upload a fresh option chain." % (round(age), round(lim))
    elif stored.get("expiry") and pd.Timestamp(stored["expiry"]).date() < now.date():
        out["why"] = "The file is for the %s expiry, which has passed - upload the current expiry." % pd.Timestamp(stored["expiry"]).strftime("%d %b")
    else:
        out["ok"] = True
    return out


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _walls(rows: List[dict], near: List[dict], px: float, res: bool, key_share: float) -> Tuple[List[dict], List[dict]]:
    """(the 3 biggest walls on this side, every KEY wall nearest first). A key wall is a local peak of open interest that holds at
    least `key_share` of the biggest wall - so a strike that is merely next to a big one is not counted."""
    oi_k, chg_k = ("c_oi", "c_chg") if res else ("p_oi", "p_chg")
    ks = [r["k"] for r in rows]
    pos = {k: i for i, k in enumerate(ks)}

    def peak(r: dict) -> bool:
        i = pos[r["k"]]
        nb = [(rows[j].get(oi_k) or 0.0) for j in (i - 1, i + 1) if 0 <= j < len(rows)]
        return (r.get(oi_k) or 0.0) >= (max(nb) if nb else 0.0)

    cand = [r for r in near if (r["k"] > px if res else r["k"] < px) and (r.get(oi_k) or 0) > 0]
    if not cand:
        return [], []
    mx = max(r[oi_k] for r in cand)
    walls = []
    for r in cand:
        oi, chg = float(r[oi_k]), float(r.get(chg_k) or 0.0)
        prev = oi - chg
        pct = (chg / prev) if prev > 0 else (1.0 if chg > 0 else 0.0)
        if pct >= 0.10:
            state = "adding" if chg > 0 else "steady"
        elif pct <= -0.10:
            state = "shedding"
        else:
            state = "steady"
        note = {("adding", True): "resistance building", ("shedding", True): "resistance weakening",
                ("adding", False): "support building", ("shedding", False): "support weakening"}.get((state, res), "no big change")
        walls.append({"strike": float(r["k"]), "oi": oi, "chg": chg, "share": oi / mx, "dist": abs(r["k"] - px), "state": state, "note": note,
                      "peak": peak(r)})
    top = sorted(walls, key=lambda w: -w["oi"])[:3]
    keys = sorted([w for w in walls if w["share"] >= key_share and w["peak"]], key=lambda w: w["dist"])
    return top, keys


def _mid(bid, ask, ltp):
    if bid and ask and bid > 0 and ask > 0 and ask >= bid and (ask - bid) <= 0.25 * max(ltp or 0.0, (bid + ask) / 2.0):
        return (bid + ask) / 2.0
    return ltp if ltp and ltp > 0 else None


def analyze(stored: dict, spot: Optional[float] = None, now=None, P: Optional[dict] = None) -> dict:
    """Everything the screen and the strategy need from the latest file. `spot` = live price when known."""
    rows = unpack(stored)
    now = pd.Timestamp(now) if now is not None else None
    implied = stored.get("implied")
    px = float(spot) if spot and spot > 0 else (float(implied) if implied else None)
    if px is None:
        raise ChainError("The index level is unknown (no live price and the file has no usable call / put prices).")
    src = "live price" if (spot and spot > 0) else "read from the file (put-call parity)"
    wall_pct, key_share = _p(P, "chain_wall_pct"), _p(P, "chain_key_share")
    near = [r for r in rows if abs(r["k"] - px) <= wall_pct / 100.0 * px]
    res_top, res_keys = _walls(rows, near, px, True, key_share)
    sup_top, sup_keys = _walls(rows, near, px, False, key_share)
    atm_row = min(rows, key=lambda r: abs(r["k"] - px))
    atm = atm_row["k"]
    step = stored.get("step") or 50.0
    # expected move: the ATM straddle (call + put), from mid prices when the spread is sane
    c_mid, p_mid = _mid(atm_row.get("c_bid"), atm_row.get("c_ask"), atm_row.get("c_ltp")), _mid(atm_row.get("p_bid"), atm_row.get("p_ask"), atm_row.get("p_ltp"))
    straddle = (c_mid + p_mid) if (c_mid and p_mid) else None
    ivs = [v for v in (atm_row.get("c_iv"), atm_row.get("p_iv")) if v and v > 0]
    if not ivs:
        for r in rows:
            if abs(r["k"] - atm) <= 2 * step:
                ivs += [v for v in (r.get("c_iv"), r.get("p_iv")) if v and v > 0]
    iv_atm = float(sum(ivs) / len(ivs)) if ivs else None
    dte = None
    if stored.get("expiry") and now is not None:
        dte = max(0, (pd.Timestamp(stored["expiry"]).date() - now.date()).days)
    if iv_atm:
        day_move = px * iv_atm / 100.0 / math.sqrt(365.0)
    elif straddle and dte is not None:
        day_move = straddle / 0.8 / math.sqrt(max(dte, 1))
    else:
        day_move = None
    st = stored.get("stats") or {}
    pcr_oi = (st.get("p_oi") / st["c_oi"]) if st.get("c_oi") else None
    pcr_vol = (st.get("p_vol") / st["c_vol"]) if st.get("c_vol") else None
    c_near = sum(r.get("c_oi") or 0 for r in near)
    p_near = sum(r.get("p_oi") or 0 for r in near)
    pcr_near = (p_near / c_near) if c_near > 0 else None
    flow_rows = [r for r in rows if abs(r["k"] - px) <= 0.02 * px]
    d_p, d_c = sum(r.get("p_chg") or 0 for r in flow_rows), sum(r.get("c_chg") or 0 for r in flow_rows)
    flow = ((d_p - d_c) / (abs(d_p) + abs(d_c))) if (abs(d_p) + abs(d_c)) > 0 else 0.0
    tot_near = sum((r.get("c_oi") or 0) + (r.get("p_oi") or 0) for r in rows if abs(r["k"] - px) <= wall_pct / 100.0 * px)
    if tot_near > 0:                                    # a tiny change (early in the day) must not look like a strong lean: weight it by its size
        flow *= min(1.0, ((abs(d_p) + abs(d_c)) / tot_near) / 0.05)
    d_up = res_keys[0]["dist"] if res_keys else None
    d_dn = sup_keys[0]["dist"] if sup_keys else None
    skew = ((d_up - d_dn) / (d_up + d_dn)) if (d_up and d_dn and (d_up + d_dn) > 0) else 0.0
    a = _clip(((pcr_near or 1.0) - 1.0) / 0.4)
    score = round(100.0 * (0.35 * a + 0.45 * flow + 0.20 * skew), 1)
    bias = "Bullish" if score >= 20 else "Bearish" if score <= -20 else "Neutral"
    strength = "strong" if abs(score) >= 40 else "mild" if abs(score) >= 20 else "weak"
    mismatch = (abs(implied / px - 1.0) * 100.0) if (implied and spot and spot > 0) else None
    notes = []
    if all(abs(r.get("c_chg") or 0) + abs(r.get("p_chg") or 0) == 0 for r in rows):
        notes.append("The OI-change columns are empty in this file, so the fresh-buildup reading is switched off.")
    if straddle is None:
        notes.append("Bid / ask / price at the money are missing, so the expected move could not be worked out.")
    if mismatch is not None and mismatch > _p(P, "chain_mismatch_warn"):
        notes.append("The file's own index level (%s) is %.1f%% away from the live price (%s) - the file may be old." % (f"{implied:,.0f}", mismatch, f"{px:,.0f}"))
    lines = []
    if sup_keys and res_keys:
        lines.append("Price sits between the put wall %s (support) and the call wall %s (resistance) - %s points of room above, %s below." % (
            f"{sup_keys[0]['strike']:,.0f}", f"{res_keys[0]['strike']:,.0f}", f"{res_keys[0]['dist']:,.0f}", f"{sup_keys[0]['dist']:,.0f}"))
    if straddle:
        lines.append("The market is pricing about %s points (%.2f%%) of movement until expiry (ATM straddle %s)." % (
            f"{straddle:,.0f}", straddle / px * 100.0, f"{straddle:,.1f}"))
    return {"symbol": stored.get("symbol"), "expiry": stored.get("expiry"), "dte": dte, "uploaded_at": stored.get("uploaded_at"),
            "spot": px, "spot_src": src, "implied": implied, "atm": atm, "step": step, "rows": rows,
            "straddle": straddle, "exp_move_pct": (straddle / px * 100.0) if straddle else None, "iv_atm": iv_atm, "day_move": day_move,
            "pcr_oi": pcr_oi, "pcr_vol": pcr_vol, "pcr_near": pcr_near, "max_pain": st.get("max_pain"),
            "flow": flow, "skew": skew, "bias_score": score, "bias": bias, "strength": strength,
            "res_walls": res_top, "sup_walls": sup_top, "res_keys": res_keys, "sup_keys": sup_keys,
            "mismatch_pct": mismatch, "lines": lines, "notes": notes, "totals": st}


def brief(an: dict, st: Optional[dict] = None) -> dict:
    """The small, JSON-safe summary stored with a trade and in the upload log."""
    return {"bias": an["bias"], "score": an["bias_score"], "spot": round(an["spot"], 2), "pcr": (round(an["pcr_oi"], 2) if an.get("pcr_oi") else None),
            "max_pain": an.get("max_pain"), "straddle": (round(an["straddle"], 1) if an.get("straddle") else None),
            "res": [w["strike"] for w in an["res_walls"][:2]], "sup": [w["strike"] for w in an["sup_walls"][:2]],
            "uploaded_at": an.get("uploaded_at"), "expiry": an.get("expiry")}


# --------------------------------------------------------------------------
# what the strategy takes from the file
# --------------------------------------------------------------------------
def stance(an: dict, side: str, P: Optional[dict] = None) -> Tuple[bool, str]:
    """May this side be traded? A strong lean of the chain AGAINST the side blocks it (neutral never blocks)."""
    gate = _p(P, "chain_gate")
    sc = an["bias_score"]
    if side == "long" and sc <= -gate:
        return False, "the option chain leans bearish (%+.0f: %s) - it disagrees with a BUY-side idea" % (sc, _why(an))
    if side == "short" and sc >= gate:
        return False, "the option chain leans bullish (%+.0f: %s) - it disagrees with a SELL-side idea" % (sc, _why(an))
    return True, ""


def _why(an: dict) -> str:
    bits = []
    if an.get("pcr_near") is not None:
        bits.append("PCR %.2f near the price" % an["pcr_near"])
    if abs(an.get("flow", 0.0)) >= 0.2:
        bits.append("fresh %s OI building" % ("put" if an["flow"] > 0 else "call"))
    return ", ".join(bits) or "wall layout"


def build_plan(an: dict, sgn: int, entry: float, atr: float, base_stop: float, P: dict) -> dict:
    """
    Entry / stop-loss / targets for an index idea, from the option chain.
      stop  : behind a key OI wall (put wall below a BUY, call wall above a SELL) with a small pad, and never closer than the
              NOISE FLOOR = max(1.25 ATR, 30% of the expected one-day move from the option IV). If no wall is within reach, the stop
              sits at the noise floor. It is never tighter than the stop the standard method would give.
      target: just before the nearest key wall on the other side (that is where price is likely to stall), capped in R.
    Same shape as scorer.make_plan, plus chain_* fields.
    """
    pad = _p(P, "chain_pad_atr") * atr
    dm = an.get("day_move") or 0.0
    floor = max(_p(P, "chain_stop_min_atr") * atr, _p(P, "chain_noise_frac") * dm)
    cap = max(_p(P, "chain_stop_max_atr") * atr, _p(P, "chain_cap_frac") * dm)
    cap = max(cap, 1.5 * floor)
    base_risk = abs(entry - base_stop)
    plan = {"entry": float(entry), "stop": None, "risk": 0.0, "t1": None, "t2": None, "rr1": None, "rr2": None, "stop_reason": "",
            "t1_reason": "", "t2_reason": "", "veto": [], "notes": [], "chain": brief(an), "chain_stop_ok": True, "ahead_zone": None,
            "chain_floor": float(floor), "chain_cap": float(cap)}
    if not atr > 0 or not entry > 0:
        plan["veto"].append("no usable stop distance")
        return plan
    name = "put" if sgn > 0 else "call"
    walls = an["sup_keys"] if sgn > 0 else an["res_keys"]
    chosen, wall_risk = None, None
    for w in sorted(walls, key=lambda w: abs(w["strike"] - entry)):
        dist = (entry - w["strike"]) if sgn > 0 else (w["strike"] - entry)
        if dist <= 0:
            continue
        d = dist + pad
        if d < floor:
            continue                                   # a wall inside the normal noise protects nothing
        if d > cap:
            break
        chosen, wall_risk = w, d
        break
    risk = max(base_risk, wall_risk if chosen else floor)
    stop = entry - sgn * risk
    need = wall_risk if chosen else floor
    if chosen and wall_risk >= base_risk:
        plan["stop_reason"] = "just %s the %s OI wall %s (OI %s, %s); at least %.0f points from the entry so ordinary noise does not hit it" % (
            "below" if sgn > 0 else "above", name, f"{chosen['strike']:,.0f}", f"{chosen['oi']:,.0f}", chosen["note"], floor)
    elif base_risk >= need:
        plan["stop_reason"] = "beyond the low / high of the last candles (already wider than the OI / noise minimum of %.0f points)" % need
    else:
        plan["stop_reason"] = ("no key %s OI wall within reach, so the stop sits at the noise floor: the larger of %.2f ATR and %.0f%% of the "
                               "expected one-day move = %.0f points" % (name, _p(P, "chain_stop_min_atr"), 100 * _p(P, "chain_noise_frac"), floor))
    plan["stop"], plan["risk"] = float(stop), float(risk)
    if risk > cap + 1e-9:
        plan["chain_stop_ok"] = False
        plan["veto"].append("the stop would be %.0f points away - more than the %.0f-point limit for this index (too wide to be safe)" % (risk, cap))
    # ---- targets: key walls on the other side --------------------------------------------------------------------
    tpad = _p(P, "chain_target_pad_atr") * atr
    room_min, rr_min = float(P.get("room_min_r", 0.8)), float(P.get("rr_min", 1.2))
    t1_cap, t2_r, t2_cap = float(P.get("t1_cap_r", 2.5)), float(P.get("t2_r", 3.0)), float(P.get("t2_cap_r", 6.0))
    wname = "call" if sgn > 0 else "put"

    def edge_of(w: dict) -> float:
        return w["strike"] - sgn * tpad

    def ahead_of(lst: List[dict]) -> List[dict]:
        return sorted([w for w in lst if ((w["strike"] > entry) if sgn > 0 else (w["strike"] < entry))], key=lambda w: abs(w["strike"] - entry))

    big = ahead_of(an["res_walls"] if sgn > 0 else an["sup_walls"])
    for w in big:                                       # one of the 3 biggest walls right in front of the entry = no room
        if abs(edge_of(w) - entry) < room_min * risk:
            plan["veto"].append("the %s OI wall %s (one of the biggest) is only %.1fR away - not enough room (needs %.1fR)" % (
                wname, f"{w['strike']:,.0f}", abs(edge_of(w) - entry) / risk, room_min))
            break
    # smaller walls closer than that are inside the normal noise of a dense chain: price runs through them, so they are not targets
    ahead_w = [w for w in ahead_of(an["res_keys"] if sgn > 0 else an["sup_keys"]) if abs(edge_of(w) - entry) >= room_min * risk]
    if ahead_w:
        w1 = ahead_w[0]
        edge = edge_of(w1)
        plan["ahead_zone"] = {"lo": float(edge), "hi": float(edge), "price": float(w1["strike"]), "label": "%s OI wall" % wname}
        t1 = entry + sgn * min(abs(edge - entry), t1_cap * risk)
        plan["t1_reason"] = ("just before the %s OI wall %s" % (wname, f"{w1['strike']:,.0f}") if abs(edge - entry) <= t1_cap * risk
                             else "%.1fR from the entry (nearer than the %s OI wall %s)" % (t1_cap, wname, f"{w1['strike']:,.0f}"))
    else:
        t1 = entry + sgn * 1.5 * risk
        plan["t1_reason"] = "1.5R from the entry (no key %s OI wall ahead - this is not a market level)" % wname
    t2 = None
    if len(ahead_w) > 1:
        e2 = ahead_w[1]["strike"] - sgn * tpad
        if (sgn > 0 and e2 > t1 + 0.25 * atr) or (sgn < 0 and e2 < t1 - 0.25 * atr):
            t2 = entry + sgn * min(abs(e2 - entry), t2_cap * risk)
            plan["t2_reason"] = "just before the next %s OI wall %s" % (wname, f"{ahead_w[1]['strike']:,.0f}")
    if t2 is None:
        t2 = entry + sgn * max(t2_r * risk, abs(t1 - entry) + risk)
        plan["t2_reason"] = "%.0fR from the entry" % t2_r
    plan["t1"], plan["t2"] = float(t1), float(t2)
    plan["rr1"], plan["rr2"] = abs(t1 - entry) / risk, abs(t2 - entry) / risk
    if plan["rr1"] < rr_min and not plan["veto"]:
        plan["veto"].append("reward to Target 1 is only %.2fR (needs %.1fR)" % (plan["rr1"], rr_min))
    dm_txt = an.get("day_move")
    if dm_txt and abs(t2 - entry) > 1.5 * dm_txt:
        plan["notes"].append("Target 2 is farther than one and a half typical days of movement - treat it as a stretch target.")
    return plan


# --------------------------------------------------------------------------
# the option to buy: real quote from the file
# --------------------------------------------------------------------------
def quote(an: dict, side: str, spot: float, itm: bool = False) -> Optional[dict]:
    """Real premium (LTP / bid / ask) of the strike to buy: at-the-money, or one strike in-the-money. Delta is ESTIMATED from the
    price slope between the neighbouring strikes."""
    rows = an["rows"]
    if not rows:
        return None
    call = side == "long"
    step = an.get("step") or 50.0
    atm = min(rows, key=lambda r: abs(r["k"] - spot))["k"]
    pick = atm - step if (call and itm) else atm + step if ((not call) and itm) else atm
    by_k = {r["k"]: r for r in rows}
    r = by_k.get(pick)
    if r is None:
        return None
    pre = "c_" if call else "p_"
    ltp, bid, ask = r.get(pre + "ltp"), r.get(pre + "bid"), r.get(pre + "ask")
    mid = _mid(bid, ask, ltp)
    spread_pct = None
    if bid and ask and bid > 0 and ask >= bid and (bid + ask) > 0:
        spread_pct = (ask - bid) / ((bid + ask) / 2.0) * 100.0
    lo_r, hi_r = by_k.get(pick - step), by_k.get(pick + step)
    delta = None
    if lo_r and hi_r:
        a, b = _mid(lo_r.get(pre + "bid"), lo_r.get(pre + "ask"), lo_r.get(pre + "ltp")), _mid(hi_r.get(pre + "bid"), hi_r.get(pre + "ask"), hi_r.get(pre + "ltp"))
        if a and b:
            d = (a - b) / (2.0 * step) if call else (b - a) / (2.0 * step)
            if 0.05 <= d <= 0.98:
                delta = float(d)
    vol, oi = r.get(pre + "vol"), r.get(pre + "oi")
    weak = []
    if spread_pct is not None and spread_pct > 5.0:
        weak.append("wide bid-ask gap (%.1f%%)" % spread_pct)
    if (vol or 0) < 1000:
        weak.append("low volume (%s)" % f"{(vol or 0):,.0f}")
    return {"strike": float(pick), "type": "CE" if call else "PE", "ltp": ltp, "bid": bid, "ask": ask, "mid": mid, "spread_pct": spread_pct,
            "delta_est": delta, "iv": r.get(pre + "iv"), "oi": oi, "volume": vol, "weak": weak}


def decorate_fno(fno: dict, an: dict, side: str, spot: float, tf: str) -> dict:
    """Put the real strike and premium (from the file) into the F&O idea the strategy produced."""
    if not fno:
        return fno
    q = quote(an, side, spot, itm=tf in ("1h", "1d"))
    if q is None:
        return fno
    name = str(fno.get("contract", "NIFTY")).split(" ")[0]
    exp = pd.Timestamp(an["expiry"]).strftime("%d %b") if an.get("expiry") else ""
    fno["strike"] = q["strike"]
    fno["strike_text"] = "%s (listed in your chain%s)" % (f"{q['strike']:,.0f}", ", " + exp + " expiry" if exp else "")
    fno["contract"] = "%s %s %s" % (name, f"{q['strike']:.0f}", q["type"])
    fno["headline"] = "BUY " + fno["contract"] + (" (%s expiry)" % exp if exp else "")
    lines = list(fno.get("lines") or [])
    if q.get("ltp"):
        age = ""
        try:
            age = ", uploaded %d min ago" % round((pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None) - pd.Timestamp(an["uploaded_at"])).total_seconds() / 60.0)
        except Exception:
            pass
        lines.append("Real quote from your option-chain file%s: %s %s LTP %s, bid %s / ask %s%s. A snapshot - check the live premium in your broker before ordering." % (
            age, f"{q['strike']:,.0f}", q["type"], f"{q['ltp']:,.2f}", f"{q['bid']:,.2f}" if q["bid"] else "-", f"{q['ask']:,.2f}" if q["ask"] else "-",
            (", spread %.1f%%" % q["spread_pct"]) if q["spread_pct"] is not None else ""))
    if q["weak"]:
        lines.append("Liquidity warning: " + "; ".join(q["weak"]) + " - you may get a poor fill.")
    if an.get("dte") is not None and an["dte"] <= 2:
        lines.append("This expiry is %s day%s away - the premium loses value fast (time decay); keep the trade short." % (
            an["dte"], "" if an["dte"] == 1 else "s"))
    fno["lines"] = lines
    fno["chain_quote"] = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in q.items()}
    return fno


# --------------------------------------------------------------------------
# glue: what the scanner and the screen pass into scorer.evaluate(params=...)
# --------------------------------------------------------------------------
def params_for(symbol: str, settings: Optional[dict], now, spot: Optional[float] = None, required: bool = True,
               max_age: Optional[float] = None) -> dict:
    """Extra strategy parameters for NIFTY 50 / BANK NIFTY ({} for every other symbol - stocks are never touched)."""
    slot = slot_for(symbol)
    if slot is None:
        return {}
    out: dict = {"chain_required": bool(required)}
    stored = (settings or {}).get(KEY[slot])
    st = status(stored, now, max_age)
    if not st["ok"]:
        out["chain_status"] = st["why"]
        return out
    try:
        an = analyze(stored, spot, now, {"chain_max_age": max_age} if max_age else None)
    except ChainError as exc:
        out["chain_status"] = str(exc)
        return out
    if an.get("mismatch_pct") is not None and an["mismatch_pct"] > DEFAULTS["chain_mismatch_stale"]:
        out["chain_status"] = ("The file's own index level (%s) is %.1f%% away from the live price (%s) - it looks like an old file. "
                               "Upload a fresh option chain." % (f"{an['implied']:,.0f}", an["mismatch_pct"], f"{an['spot']:,.0f}"))
        return out
    an["status"] = {k: (str(v) if isinstance(v, pd.Timestamp) else v) for k, v in st.items()}
    out["chain"] = an
    return out


def log_entry(an: dict, slot: str, filename: str) -> dict:
    d = brief(an)
    d.update(symbol=slot, filename=filename)
    return d


LOADED = True        # last line - if it is missing, the file was cut off while copying
