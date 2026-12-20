"""
Market Lens - the call journal.

  * Journal      : every issued call is stored (JSON file) and FROZEN - entry, stop and targets never change.
  * track()      : replays the candles after the call to decide what happened (entered, stop-loss hit,
                   target 1 / target 2 hit, expired, cancelled). Works even if the app was closed meanwhile.
  * day_stats()  : suggestions / trades / profit & loss / win-rate for one date.
  * Scanner      : looks through your watch-list on every new candle and records calls that pass ALL checks.

How a result is counted (same rules for every call, so the win-rate is honest):
  * ENTER NOW calls are assumed filled at the suggested price; limit orders fill only if price trades to the limit.
  * Half the quantity is booked at Target 1; the stop for the rest moves to the entry price; the rest exits at
    Target 2, at the entry price, or at the 3:15 PM square-off (intraday). If a candle touches both stop and
    target, the stop is assumed first. Brokerage, taxes and slippage are NOT deducted.
  * P&L is for the stock / index itself at the suggested quantity. Option premiums will move differently.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import advisor as AD
import btst as BT
import chain as CH
import scorer as SC

IST = timezone(timedelta(hours=5, minutes=30))
T1_BOOK = 0.5                 # share of the position sold at Target 1
COOLDOWN_BARS = 0             # no cool-off: whatever meets the strategy is suggested (0 = off)
MAX_OPEN = 0                  # no cap on calls running at the same time (0 = off)
DAY_STOP_LIMIT = 0            # NO "stop after N losses" rule - the strategy alone decides (0 = off)
MAX_SAME_SIDE = 0             # no cap on calls on one side (0 = off)
SUGGEST_GAP_BARS = 4          # the same symbol / side is not suggested again within this many candles (stops repeat spam)
DAILY_HOLD_BARS = 15          # time-stop for daily-timeframe calls

OPEN_STATES = ("PENDING", "ACTIVE")


def btst_time(now) -> bool:
    """End-of-day BTST check: any trading day from 3:00 PM until late evening (no 3:15 - 3:30 window any more)."""
    now = pd.Timestamp(now)
    mins = now.hour * 60 + now.minute
    return now.weekday() < 5 and 15 * 60 <= mins <= 23 * 60 + 30


def ist_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(IST).replace(tzinfo=None))


def _iso(ts) -> Optional[str]:
    if ts is None:
        return None
    try:
        if isinstance(ts, float) and not math.isfinite(ts):
            return None
        return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%S")
    except Exception:
        return None


def _ts(s) -> Optional[pd.Timestamp]:
    if s is None or (isinstance(s, float) and not math.isfinite(s)):
        return None
    try:
        return pd.Timestamp(s)
    except Exception:
        return None


def jsonable(x):
    """Make anything the advisor returns safe to put in JSON (no NaN, no numpy, no Timestamps)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (pd.Timestamp, datetime)):
        return _iso(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    return x


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", s.upper())[:14] or "SYM"


# --------------------------------------------------------------------------
# records
# --------------------------------------------------------------------------
def make_record(plan: dict, now) -> dict:
    """Turn the advisor's plan into a frozen journal record."""
    now = pd.Timestamp(now)
    tf = plan["tf"]
    anchor = pd.Timestamp(plan["anchor_time"])
    market = plan["entry_mode"] == "market"
    rec = {
        "id": f"{anchor:%Y%m%d%H%M}-{_slug(plan['symbol'])}-{tf}-{'L' if plan['side'] == 'long' else 'S'}",
        "symbol": plan["symbol"], "tf": tf, "side": plan["side"], "side_text": plan["side_text"],
        "kind": plan["kind"], "label": plan["label"], "entry_mode": plan["entry_mode"],
        "entry": float(plan["entry"]), "stop": float(plan["stop"]), "t1": float(plan["t1"]), "t2": float(plan["t2"]),
        "rr_t1": plan["rr_t1"], "rr_t2": plan["rr_t2"], "qty": int(plan["qty"]), "risk_amount": plan["risk_amount"],
        "capital_used": plan.get("capital_used"), "atr": plan["atr"], "score": plan["score"], "grade": plan["grade"],
        "issued_at": _iso(now), "anchor_time": _iso(anchor), "first_bar": _iso(AD.bar_end(anchor, tf)),
        "expires_at": _iso(plan["expires_at"]), "trigger_text": plan["trigger_text"],
        "stop_reason": plan["stop_reason"], "t1_reason": plan["t1_reason"], "t2_reason": plan["t2_reason"],
        "skip_beyond": plan.get("skip_beyond"), "zone_low": plan["zone_low"], "zone_high": plan["zone_high"],
        "scorecard": jsonable(plan["scorecard"]), "fno": jsonable(plan["fno"]),
        "state": "ACTIVE" if market else "PENDING", "outcome": None, "result": None, "cancel_reason": None,
        "fill_price": float(plan["entry"]) if market else None, "entry_time": _iso(now) if market else None,
        "entry_bar": None, "t1_hit": False, "t1_time": None, "t1_bar": None, "bars_held": 0,
        "exit_time": None, "exit_price": None, "pnl_per_share": None, "pnl_amount": None, "r_multiple": None,
        "last_price": float(plan["issued_price"]), "last_seen": None, "cursor": None, "updated_at": _iso(now),
        "source": "live", "rev": 1, "created_at": _iso(ist_now()),
        "execute": bool(plan.get("execute", True)), "parts": jsonable(plan.get("parts")), "data": jsonable(plan.get("data")),
        "scores": jsonable(plan.get("scores")), "vol_source": plan.get("vol_source", ""), "invalid": plan.get("invalid", ""),
        "chain": jsonable(plan.get("chain")),
    }
    return jsonable(rec)


def make_suggestion_record(plan: dict, now) -> dict:
    """A SUGGESTION (80 - 89 marks): recorded, shown in the Suggestion Box, never executed, never followed."""
    now = pd.Timestamp(now)
    rec = make_record(dict(plan, entry_mode="limit"), now)
    rec.update(
        state="CLOSED", outcome="SUGGESTION", result="NOT_ENTERED", fill_price=None, entry_time=None, exit_time=_iso(now),
        pnl_per_share=0.0, pnl_amount=0.0, r_multiple=0.0, execute=False,
        cancel_reason="Suggestion only - %s marks; execution needs %s." % (SC._m(plan["score"]), SC._m(plan.get("execute_at", SC.DEFAULTS["execute"]))),
        id=rec["id"] + "-SG",
    )
    return jsonable(rec)


def make_btst_record(plan: dict, now) -> dict:
    """A BTST call: bought at the close price (3:15 - 3:30 PM), followed through the next trading morning."""
    now = pd.Timestamp(now)
    rec = make_record(dict(plan, entry_mode="market"), now)
    day = BT.next_trading_day(now)
    cut = day + pd.Timedelta(hours=BT.EXIT_HM[0], minutes=BT.EXIT_HM[1])
    rec.update(
        id=f"{now:%Y%m%d}-{_slug(plan['symbol'])}-BTST-{'L' if plan['side'] == 'long' else 'S'}",
        kind="btst", tf="15m", entry_mode="market", first_bar=_iso(day), expires_at=_iso(cut), exit_by=_iso(cut),
        label=plan.get("label") or "BTST", anchor_time=_iso(now.normalize() + pd.Timedelta(hours=15, minutes=15)),
    )
    return jsonable(rec)


def _sign(rec: dict) -> int:
    return 1 if rec["side"] == "long" else -1


def _settle(rec: dict) -> None:
    e, x, sg = rec["fill_price"], rec["exit_price"], _sign(rec)
    if rec["t1_hit"]:
        pps = T1_BOOK * sg * (rec["t1"] - e) + (1.0 - T1_BOOK) * sg * (x - e)
    else:
        pps = sg * (x - e)
    risk = abs(e - rec["stop"]) or 1e-9
    r = pps / risk
    rec["pnl_per_share"] = round(pps, 2)
    rec["pnl_amount"] = round(pps * rec["qty"], 2)
    rec["r_multiple"] = round(r, 2)
    rec["result"] = "WIN" if r > 0.05 else "LOSS" if r < -0.05 else "FLAT"


def _close(rec: dict, outcome: str, price: Optional[float], ts, reason: Optional[str] = None) -> bool:
    rec["state"] = "CLOSED"
    rec["outcome"] = outcome
    rec["exit_time"] = _iso(ts)
    rec["cancel_reason"] = reason
    if rec.get("fill_price") is not None and price is not None:
        rec["exit_price"] = float(price)
        _settle(rec)
    else:
        rec.update(exit_price=None, result="NOT_ENTERED", pnl_per_share=0.0, pnl_amount=0.0, r_multiple=0.0)
    return True


def open_pnl(rec: dict) -> Optional[float]:
    """Running profit / loss of a call that is still active (booked half + the rest at the last price)."""
    if rec.get("state") != "ACTIVE" or rec.get("fill_price") is None or rec.get("last_price") is None:
        return None
    e, last, sg = rec["fill_price"], rec["last_price"], _sign(rec)
    if rec["t1_hit"]:
        pps = T1_BOOK * sg * (rec["t1"] - e) + (1.0 - T1_BOOK) * sg * (last - e)
    else:
        pps = sg * (last - e)
    return round(pps * rec["qty"], 2)


def _step(rec: dict, ts: pd.Timestamp, row, done: bool) -> bool:
    """Apply ONE candle to a call. Returns True when the call has just finished."""
    tf, sg = rec["tf"], _sign(rec)
    o, h, l, c = (float(row[k]) for k in ("Open", "High", "Low", "Close"))
    stop, t1, t2 = rec["stop"], rec["t1"], rec["t2"]
    intraday = tf in AD.INTRADAY
    sq = AD._at(ts, AD.SQUARE_OFF)

    if rec["state"] == "PENDING":
        exp = _ts(rec["expires_at"])
        if exp is not None and ts >= exp:
            return _close(rec, "EXPIRED", None, exp, "The order was not filled in time.")
        if intraday and ts >= sq:
            return _close(rec, "EXPIRED", None, ts, "Not filled before the 3:15 PM cut-off.")
        entry = rec["entry"]
        if (sg > 0 and o <= stop) or (sg < 0 and o >= stop):
            return _close(rec, "CANCELLED", None, ts, "Price gapped beyond the stop-loss before the order could fill.")
        if done and ((sg > 0 and c < stop) or (sg < 0 and c > stop)):
            return _close(rec, "CANCELLED", None, ts, "Price closed beyond the stop-loss before the order filled.")
        filled = (l <= entry) if sg > 0 else (h >= entry)
        if not filled:
            if (sg > 0 and h >= t1) or (sg < 0 and l <= t1):
                return _close(rec, "CANCELLED", None, ts, "Price reached Target 1 without filling the order - missed.")
            return False
        fill = min(entry, o) if sg > 0 else max(entry, o)
        rec.update(state="ACTIVE", fill_price=float(fill), entry_time=_iso(ts), entry_bar=_iso(ts))
        if (sg > 0 and l <= stop) or (sg < 0 and h >= stop):          # filled and stopped in the same candle
            px = min(stop, o) if sg > 0 else max(stop, o)
            return _close(rec, "STOP", px, ts)
        return False

    # ---- ACTIVE ----------------------------------------------------------
    entry_day = (_ts(rec["entry_time"]) or ts).normalize()
    if intraday and ts.normalize() > entry_day:                     # a missing 3:15 candle: leave at the last seen price
        return _close(rec, "SESSION_END", rec.get("last_price") or c, _ts(rec.get("last_seen")) or ts)
    if intraday and ts >= sq:
        return _close(rec, "SESSION_END", o, ts)
    if rec.get("entry_bar") == _iso(ts):                            # the candle that filled the order: stop check only
        if (sg > 0 and l <= stop) or (sg < 0 and h >= stop):
            return _close(rec, "STOP", min(stop, o) if sg > 0 else max(stop, o), ts)
        return False
    if rec["t1_hit"]:
        if rec.get("t1_bar") == _iso(ts):                           # T1 came in this very candle: order inside it unknown
            return False
        fill = rec["fill_price"]
        if (sg > 0 and l <= fill) or (sg < 0 and h >= fill):
            return _close(rec, "TARGET1_BE", fill, ts)
        if (sg > 0 and h >= t2) or (sg < 0 and l <= t2):
            return _close(rec, "TARGET2", t2, ts)
    else:
        if (sg > 0 and l <= stop) or (sg < 0 and h >= stop):
            gap = (sg > 0 and o < stop) or (sg < 0 and o > stop)
            return _close(rec, "STOP", o if gap else stop, ts)
        if (sg > 0 and h >= t1) or (sg < 0 and l <= t1):
            rec.update(t1_hit=True, t1_time=_iso(ts), t1_bar=_iso(ts))
            return False
    if tf == "1d" and done and rec["bars_held"] >= DAILY_HOLD_BARS:
        return _close(rec, "TIME_STOP", c, ts)
    return False


def _btst_step(rec: dict, ts: pd.Timestamp, row, done: bool) -> bool:
    """One 15-minute candle of the NEXT morning applied to a BTST call. True when the call has just finished."""
    sg = _sign(rec)
    o, h, l, c = (float(row[k]) for k in ("Open", "High", "Low", "Close"))
    stop, t1, t2 = rec["stop"], rec["t1"], rec["t2"]
    cut = ts.normalize() + pd.Timedelta(hours=BT.EXIT_HM[0], minutes=BT.EXIT_HM[1])
    if ts >= cut:                                                   # the candle that ends the morning is missing: leave at its open
        return _close(rec, "TIME_STOP", o, ts)
    if rec["t1_hit"]:
        if rec.get("t1_bar") != _iso(ts):
            fill = rec["fill_price"]
            if (sg > 0 and l <= fill) or (sg < 0 and h >= fill):
                return _close(rec, "TARGET1_BE", fill, ts)
            if (sg > 0 and h >= t2) or (sg < 0 and l <= t2):
                return _close(rec, "TARGET2", t2, ts)
    else:
        if (sg > 0 and l <= stop) or (sg < 0 and h >= stop):
            gap = (sg > 0 and o < stop) or (sg < 0 and o > stop)    # a gap through the stop fills at the open, not at the stop
            return _close(rec, "STOP", o if gap else stop, ts)
        if (sg > 0 and h >= t1) or (sg < 0 and l <= t1):
            rec.update(t1_hit=True, t1_time=_iso(ts), t1_bar=_iso(ts))
    if done and ts + pd.Timedelta(minutes=15) >= cut:
        return _close(rec, "TIME_STOP", c, cut)
    return False


def track_btst(rec: dict, bars: Optional[pd.DataFrame], now) -> dict:
    if rec["state"] == "CLOSED":
        return rec
    now = pd.Timestamp(now)
    if bars is not None and len(bars):
        first, cursor = _ts(rec["first_bar"]), _ts(rec.get("cursor"))
        for ts, row in bars.iterrows():
            ts = pd.Timestamp(ts)
            if first is not None and ts < first:
                continue
            if cursor is not None and ts <= cursor:
                continue
            done = AD.bar_end(ts, "15m") <= now
            rec["last_price"] = float(row["Close"])
            rec["last_seen"] = _iso(ts)
            finished = _btst_step(rec, ts, row, done)
            if done:
                rec["cursor"] = _iso(ts)
                rec["bars_held"] = int(rec.get("bars_held", 0)) + 1
            if finished:
                break
    issued = _ts(rec.get("issued_at")) or now
    if rec["state"] == "ACTIVE" and now - issued > pd.Timedelta(days=5):     # no candles for days (holiday run / data gap): stop following
        _close(rec, "TIME_STOP", rec.get("last_price") or rec["fill_price"], now)
    rec["updated_at"] = _iso(now)
    return rec


def track(rec: dict, bars: Optional[pd.DataFrame], now) -> dict:
    """Advance a call with the latest candles (the last one may still be forming). Safe to call repeatedly."""
    if rec["state"] == "CLOSED":
        return rec
    if rec.get("kind") == "btst":
        return track_btst(rec, bars, now)
    now = pd.Timestamp(now)
    tf = rec["tf"]
    if bars is not None and len(bars):
        first = _ts(rec["first_bar"])
        cursor = _ts(rec.get("cursor"))
        issued = _ts(rec["issued_at"])
        for ts, row in bars.iterrows():
            ts = pd.Timestamp(ts)
            if first is not None and ts < first:
                continue
            if cursor is not None and ts <= cursor:
                continue
            done = AD.bar_end(ts, tf) <= now
            # the candle that was already running when the call was issued only counts once it has closed,
            # and then only by its close (its earlier highs / lows happened before the call existed)
            if issued is not None and ts <= issued < AD.bar_end(ts, tf) and tf in AD.INTRADAY \
                    or (tf == "1d" and issued is not None and ts.normalize() == issued.normalize()):
                if not done:
                    continue
                cl = float(row["Close"])
                row = {"Open": cl, "High": cl, "Low": cl, "Close": cl}
            rec["last_price"] = float(row["Close"])
            rec["last_seen"] = _iso(ts)
            finished = _step(rec, ts, row, done)
            if done:
                rec["cursor"] = _iso(ts)
                if rec["state"] == "ACTIVE":
                    rec["bars_held"] = int(rec.get("bars_held", 0)) + 1
            if finished:
                break
    if rec["state"] == "PENDING":
        exp = _ts(rec["expires_at"])
        if exp is not None and now >= exp:
            _close(rec, "EXPIRED", None, exp, "The order was not filled in time.")
    elif rec["state"] == "ACTIVE" and tf in AD.INTRADAY:
        entry_day = (_ts(rec["entry_time"]) or now).normalize()
        if now.normalize() > entry_day or now >= AD._at(now, AD.SQUARE_OFF) + pd.Timedelta(minutes=20):
            if bars is not None and len(bars) and rec.get("last_price") is not None:
                _close(rec, "SESSION_END", rec["last_price"], _ts(rec.get("last_seen")) or now)
    rec["updated_at"] = _iso(now)
    return rec


def _describe_btst(rec: dict, now: pd.Timestamp) -> dict:
    st, oc = rec["state"], rec.get("outcome")
    side = rec["side_text"]
    cut = _ts(rec.get("exit_by"))
    by = f"{cut:%a %d %b} {cut.hour % 12 or 12}:{cut.minute:02d} {'AM' if cut.hour < 12 else 'PM'}" if cut is not None else "10:30 AM tomorrow"
    if st == "ACTIVE":
        pnl = open_pnl(rec)
        if rec["t1_hit"]:
            return {"badge": "TARGET 1 HIT - RUNNING", "tone": "win", "side": side, "window_open": False,
                    "detail": f"Half booked at {rec['t1']:,.2f}; the rest is protected at the entry price. Exit by {by}. Running P&L Rs {pnl:,.0f}."}
        if rec.get("last_seen") and _ts(rec["last_seen"]).normalize() > (_ts(rec["issued_at"]) or now).normalize():
            return {"badge": "MORNING TRADE", "tone": "info", "side": side, "window_open": False,
                    "detail": f"Bought at {rec['fill_price']:,.2f}. Exit by {by} or at the stop / targets. Running P&L Rs {pnl:,.0f}."}
        return {"badge": "HOLDING OVERNIGHT", "tone": "info", "side": side, "window_open": False,
                "detail": f"Bought at the close, {rec['fill_price']:,.2f}. Exit by {by}, or earlier at the stop-loss / targets."}
    if oc == "SUGGESTION":
        return {"badge": "BTST SUGGESTION", "tone": "info", "side": side, "window_open": False,
                "detail": rec.get("cancel_reason") or "BTST suggestion only - below the execution marks."}
    if oc == "TIME_STOP":
        tone = "win" if (rec.get("pnl_amount") or 0) > 0 else "loss" if (rec.get("pnl_amount") or 0) < 0 else "neutral"
        return {"badge": "MORNING EXIT", "tone": tone, "side": side, "window_open": False,
                "detail": f"Closed at the morning exit, {rec['exit_price']:,.2f}. Net Rs {rec['pnl_amount']:,.0f}."}
    out = describe(dict(rec, kind="setup"), now)
    out["window_open"] = False
    return out


def describe(rec: dict, now=None) -> dict:
    """Plain-language status for the UI: badge text, tone, detail line, and whether the entry window is open."""
    now = pd.Timestamp(now) if now is not None else ist_now()
    st, oc = rec["state"], rec.get("outcome")
    side = rec["side_text"]
    window = False
    if rec.get("kind") == "btst":
        return _describe_btst(rec, now)
    if st == "PENDING":
        badge, tone = "WAITING FOR ENTRY", "wait"
        detail = (f"{'Buy' if rec['side'] == 'long' else 'Sell'} limit order at {rec['entry']:,.2f} - "
                  f"valid till {AD._hm(rec['expires_at'])}.")
    elif st == "ACTIVE":
        pnl = open_pnl(rec)
        if rec["t1_hit"]:
            badge, tone = "TARGET 1 HIT - RUNNING", "win"
            detail = f"Half booked at {rec['t1']:,.2f}; stop for the rest is at the entry price. Running P&L Rs {pnl:,.0f}."
        else:
            badge, tone = "ACTIVE", "info"
            detail = f"Entered at {rec['fill_price']:,.2f}. Running P&L Rs {pnl:,.0f}."
        if rec["entry_mode"] == "market" and not rec["t1_hit"]:
            ex = _ts(rec["expires_at"])
            window = ex is not None and now <= ex and rec.get("last_price") is not None and \
                _sign(rec) * (rec["last_price"] - rec["entry"]) <= AD.LIMITS["live_tol_atr"] * rec["atr"]
    else:
        if oc == "TARGET2":
            badge, tone, detail = "TARGET 2 HIT", "win", f"Both targets reached. Net Rs {rec['pnl_amount']:,.0f}."
        elif oc == "TARGET1_BE":
            badge, tone, detail = "TARGET 1 HIT", "win", f"Half booked at {rec['t1']:,.2f}, rest back at the entry. Net Rs {rec['pnl_amount']:,.0f}."
        elif oc == "STOP":
            badge, tone, detail = "STOP-LOSS HIT", "loss", f"Stopped at {rec['exit_price']:,.2f}. Net Rs {rec['pnl_amount']:,.0f}."
        elif oc in ("SESSION_END", "TIME_STOP"):
            word = "3:15 PM square-off" if oc == "SESSION_END" else "time limit"
            badge = "TARGET 1 HIT - CLOSED" if rec["t1_hit"] else "CLOSED AT " + ("SQUARE-OFF" if oc == "SESSION_END" else "TIME LIMIT")
            tone = "win" if rec["pnl_amount"] > 0 else "loss" if rec["pnl_amount"] < 0 else "neutral"
            detail = f"Closed at the {word}, {rec['exit_price']:,.2f}. Net Rs {rec['pnl_amount']:,.0f}."
        elif oc == "SUGGESTION":
            badge, tone, detail = "SUGGESTION ONLY", "info", rec.get("cancel_reason") or "Suggestion only - below the execution marks."
        elif oc == "EXPIRED":
            badge, tone, detail = "NOT TRIGGERED", "neutral", rec.get("cancel_reason") or "The order was not filled in time."
        else:
            badge, tone, detail = "CANCELLED", "neutral", rec.get("cancel_reason") or "The idea was cancelled."
    return {"badge": badge, "tone": tone, "detail": detail, "window_open": window, "side": side}


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def issued_date(rec: dict):
    t = _ts(rec.get("issued_at"))
    return t.date() if t is not None else None


def date_options(records: List[dict]) -> list:
    return sorted({issued_date(r) for r in records if issued_date(r)}, reverse=True)


def day_stats(records: List[dict], day) -> dict:
    rows = [r for r in records if issued_date(r) == day]
    entered = [r for r in rows if r.get("fill_price") is not None]
    closed = [r for r in entered if r["state"] == "CLOSED"]
    wins = [r for r in closed if r["result"] == "WIN"]
    losses = [r for r in closed if r["result"] == "LOSS"]
    flats = [r for r in closed if r["result"] == "FLAT"]
    running = [r for r in entered if r["state"] == "ACTIVE"]
    pending = [r for r in rows if r["state"] == "PENDING"]
    missed = [r for r in rows if r["state"] == "CLOSED" and r.get("fill_price") is None]
    realised = float(sum(r["pnl_amount"] or 0.0 for r in closed))
    unreal = float(sum(open_pnl(r) or 0.0 for r in running))
    gp = float(sum(r["pnl_amount"] for r in wins))
    gl = float(sum(r["pnl_amount"] for r in losses))
    return {
        "date": day, "suggestions": len(rows), "trades": len(entered), "closed": len(closed), "wins": len(wins),
        "losses": len(losses), "flats": len(flats), "running": len(running), "pending": len(pending),
        "not_entered": len(missed), "realised": realised, "unrealised": unreal, "gross_profit": gp, "gross_loss": gl,
        "win_rate": (100.0 * len(wins) / len(closed)) if closed else None,
        "avg_r": (float(np.mean([r["r_multiple"] for r in closed])) if closed else None),
        "buy_calls": sum(1 for r in rows if r["side"] == "long"), "sell_calls": sum(1 for r in rows if r["side"] == "short"),
    }


# --------------------------------------------------------------------------
# performance numbers (win rate, profit factor, max drawdown, expectancy)
# --------------------------------------------------------------------------
def _exit_key(r: dict) -> str:
    return r.get("exit_time") or r.get("updated_at") or r.get("issued_at") or ""


def performance(records: List[dict], capital: Optional[float] = None) -> dict:
    """
    Numbers for the FINISHED trades in `records` (calls that were entered and have closed).
      win rate       = winning trades / finished trades
      profit factor  = money won on winners / money lost on losers   (above 1 = made money overall)
      expectancy     = average profit or loss per trade, in rupees and in R (1R = the risk taken on that trade)
      max drawdown   = the biggest fall from a peak of the running profit curve (starting at zero)
    """
    trades = [r for r in records if r.get("state") == "CLOSED" and r.get("fill_price") is not None
              and r.get("pnl_amount") is not None]
    trades.sort(key=_exit_key)
    n = len(trades)
    out = {"trades": n, "wins": 0, "losses": 0, "flats": 0, "win_rate": None, "gross_profit": 0.0, "gross_loss": 0.0,
           "net": 0.0, "profit_factor": None, "pf_note": "no finished trades yet", "expectancy": None,
           "expectancy_r": None, "avg_win": None, "avg_loss": None, "payoff": None, "max_dd": 0.0, "max_dd_pct": None,
           "best": None, "worst": None, "max_losing_streak": 0, "curve": [], "curve_times": []}
    if n == 0:
        return out
    pnl = [float(r["pnl_amount"]) for r in trades]
    wins = [r for r in trades if r.get("result") == "WIN"]
    losses = [r for r in trades if r.get("result") == "LOSS"]
    out.update(wins=len(wins), losses=len(losses), flats=n - len(wins) - len(losses))
    out["win_rate"] = 100.0 * len(wins) / n
    gp = float(sum(p for p in pnl if p > 0))
    gl = float(sum(p for p in pnl if p < 0))
    out.update(gross_profit=gp, gross_loss=gl, net=float(sum(pnl)))
    if gl < 0:
        out["profit_factor"], out["pf_note"] = gp / abs(gl), ""
    elif gp > 0:
        out["profit_factor"], out["pf_note"] = float("inf"), "no losing trade yet"
    else:
        out["pf_note"] = "no winning or losing money yet"
    out["expectancy"] = float(np.mean(pnl))
    rs = [float(r["r_multiple"]) for r in trades if r.get("r_multiple") is not None]
    out["expectancy_r"] = float(np.mean(rs)) if rs else None
    wp = [float(r["pnl_amount"]) for r in wins]
    lp = [float(r["pnl_amount"]) for r in losses]
    out["avg_win"] = float(np.mean(wp)) if wp else None
    out["avg_loss"] = float(np.mean(lp)) if lp else None
    if wp and lp and np.mean(lp) < 0:
        out["payoff"] = float(np.mean(wp) / abs(np.mean(lp)))
    out["best"], out["worst"] = float(max(pnl)), float(min(pnl))
    eq, peak, dd, streak, worst_streak = 0.0, 0.0, 0.0, 0, 0
    curve, times = [], []
    for r, p in zip(trades, pnl):
        eq += p
        peak = max(peak, eq)
        dd = max(dd, peak - eq)
        curve.append(round(eq, 2))
        times.append(_exit_key(r))
        if r.get("result") == "LOSS":
            streak += 1
            worst_streak = max(worst_streak, streak)
        else:
            streak = 0
    out.update(max_dd=float(dd), curve=curve, curve_times=times, max_losing_streak=worst_streak)
    if capital and capital > 0:
        out["max_dd_pct"] = 100.0 * dd / float(capital)
    return out


def by_symbol(records: List[dict]) -> List[dict]:
    """Per-symbol table for the back-test: trades, win rate and net profit."""
    rows: Dict[str, List[dict]] = {}
    for r in records:
        if r.get("state") == "CLOSED" and r.get("fill_price") is not None and r.get("pnl_amount") is not None:
            rows.setdefault(r["symbol"], []).append(r)
    out = []
    for sym, rs in rows.items():
        w = sum(1 for r in rs if r.get("result") == "WIN")
        out.append({"symbol": sym, "trades": len(rs), "win_rate": 100.0 * w / len(rs),
                    "net": float(sum(r["pnl_amount"] for r in rs))})
    out.sort(key=lambda d: d["net"], reverse=True)
    return out


# --------------------------------------------------------------------------
# summaries for one day: the table of suggestions, and the end-of-day report
# --------------------------------------------------------------------------
def _hhmm(t) -> str:
    t = _ts(t)
    return f"{t:%H:%M}" if t is not None else "-"


def held_minutes(rec: dict, now=None) -> Optional[float]:
    a = _ts(rec.get("entry_time"))
    if a is None:
        return None
    b = _ts(rec.get("exit_time")) if rec.get("state") == "CLOSED" else (pd.Timestamp(now) if now is not None else ist_now())
    if b is None:
        return None
    return max(0.0, (b - a).total_seconds() / 60.0)


def held_text(mins: Optional[float]) -> str:
    if mins is None:
        return "-"
    m = int(round(mins))
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def status_word(rec: dict) -> str:
    st, oc = rec.get("state"), rec.get("outcome")
    if st == "PENDING":
        return "Waiting"
    if st == "ACTIVE":
        if rec.get("kind") == "btst" and not rec.get("t1_hit"):
            return "Holding overnight"
        return "Active (T1 hit)" if rec.get("t1_hit") else "Active"
    if rec.get("fill_price") is None:
        return "Suggestion only" if oc == "SUGGESTION" else "Not triggered" if oc == "EXPIRED" else "Cancelled"
    if rec.get("kind") == "btst" and oc == "TIME_STOP":
        return "Morning exit"
    return {"TARGET2": "Target 2", "TARGET1_BE": "Target 1", "STOP": "Stop-loss", "SESSION_END": "Square-off",
            "TIME_STOP": "Time limit"}.get(oc or "", "Closed")


def trade_rows(records: List[dict], now=None) -> List[dict]:
    """One row per suggestion: when it came, the levels, when it was executed, when it closed, and the result."""
    now = pd.Timestamp(now) if now is not None else ist_now()
    out = []
    for r in sorted(records, key=lambda x: x.get("issued_at") or ""):
        pnl = r["pnl_amount"] if r.get("state") == "CLOSED" else open_pnl(r)
        closed = r.get("state") == "CLOSED"
        out.append({
            "Suggested": _hhmm(r.get("issued_at")), "Symbol": r["symbol"], "TF": r["tf"],
            "Side": "BUY" if r["side"] == "long" else "SELL", "Entry": r["entry"], "Stop-loss": r["stop"],
            "Target 1": r["t1"], "Target 2": r["t2"], "Qty": r["qty"], "Status": status_word(r),
            "Executed": _hhmm(r.get("entry_time")) if r.get("fill_price") is not None else "-",
            "Exec price": r.get("fill_price"),
            "Closed": _hhmm(r.get("exit_time")) if (closed and r.get("fill_price") is not None) else "-",
            "Exit price": r.get("exit_price") if closed else None,
            "Held": held_text(held_minutes(r, now)) if r.get("fill_price") is not None else "-",
            "P&L (Rs)": (round(float(pnl), 2) if pnl is not None and r.get("fill_price") is not None else None),
            "R": r.get("r_multiple") if closed and r.get("fill_price") is not None else None,
        })
    return out


def _grp(trades: List[dict], keyfn) -> List[dict]:
    buckets: Dict[str, List[dict]] = {}
    for r in trades:
        buckets.setdefault(str(keyfn(r)), []).append(r)
    rows = []
    for k in sorted(buckets):
        rs = buckets[k]
        w = sum(1 for r in rs if r.get("result") == "WIN")
        l = sum(1 for r in rs if r.get("result") == "LOSS")
        rows.append({"Group": k, "Trades": len(rs), "Won": w, "Lost": l, "Win rate %": round(100.0 * w / len(rs), 1),
                     "Net P&L (Rs)": round(float(sum(r["pnl_amount"] for r in rs)), 2)})
    return rows


def day_report(records: List[dict], day, capital: Optional[float] = None, now=None) -> dict:
    """Everything for the end-of-day report of one date (suggestions issued on that date)."""
    now = pd.Timestamp(now) if now is not None else ist_now()
    rows = [r for r in records if issued_date(r) == day]
    base = day_stats(records, day)
    closed = [r for r in rows if r.get("state") == "CLOSED" and r.get("fill_price") is not None and r.get("pnl_amount") is not None]
    perf = performance(closed, capital)
    running = [r for r in rows if r.get("state") == "ACTIVE" and r.get("fill_price") is not None]
    held = [held_minutes(r, now) for r in closed]
    held = [h for h in held if h is not None]
    exits: Dict[str, int] = {}
    for r in closed:
        key = status_word(r)
        exits[key] = exits.get(key, 0) + 1
    out = {
        "day": day, "stats": base, "perf": perf, "rows": trade_rows(rows, now),
        "open_pnl": float(sum(open_pnl(r) or 0.0 for r in running)), "running": len(running),
        "waiting": sum(1 for r in rows if r.get("state") == "PENDING"),
        "avg_hold_min": (float(np.mean(held)) if held else None),
        "total_r": float(sum(float(r.get("r_multiple") or 0.0) for r in closed)),
        "exits": exits,
        "by_side": _grp(closed, lambda r: "BUY" if r["side"] == "long" else "SELL"),
        "by_tf": _grp(closed, lambda r: r["tf"]),
        "by_hour": _grp(closed, lambda r: f"{(_ts(r.get('entry_time')) or _ts(r['issued_at'])).hour:02d}:00 - "
                                         f"{(_ts(r.get('entry_time')) or _ts(r['issued_at'])).hour:02d}:59"),
        "by_symbol": _grp(closed, lambda r: r["symbol"]),
        "best": (max(closed, key=lambda r: r["pnl_amount"]) if closed else None),
        "worst": (min(closed, key=lambda r: r["pnl_amount"]) if closed else None),
    }
    return out


def day_report_text(rep: dict) -> str:
    """The same report as plain text, for copying or downloading."""
    st, pf, day = rep["stats"], rep["perf"], rep["day"]

    def m(x):
        return "-" if x is None else f"Rs {x:,.0f}"
    lines = [f"MARKET LENS - END OF DAY REPORT - {day:%A, %d %b %Y}", "=" * 56,
             f"Suggestions {st['suggestions']} ({st['buy_calls']} buy side, {st['sell_calls']} sell side)",
             f"Executed {st['trades']} | not triggered {st['not_entered']} | still waiting {rep['waiting']} | still running {rep['running']}",
             f"Closed {pf['trades']}: won {pf['wins']}, lost {pf['losses']}, flat {pf['flats']}",
             f"Win rate {'-' if pf['win_rate'] is None else format(pf['win_rate'], '.0f') + '%'}",
             f"Net P&L (closed) {m(pf['net'])} | running P&L {m(rep['open_pnl'])}",
             f"Gross profit {m(pf['gross_profit'])} | gross loss {m(pf['gross_loss'])}",
             "Profit factor " + ("-" if pf["profit_factor"] is None else "n/a (no loss)" if pf["profit_factor"] == float("inf")
                                 else f"{pf['profit_factor']:.2f}"),
             f"Expectancy per trade {m(pf['expectancy'])}" + ("" if pf["expectancy_r"] is None else f" ({pf['expectancy_r']:+.2f} R)"),
             f"Average win {m(pf['avg_win'])} | average loss {m(pf['avg_loss'])}",
             f"Best trade {m(pf['best'])} | worst trade {m(pf['worst'])}",
             f"Max drawdown {m(pf['max_dd'])}" + ("" if pf["max_dd_pct"] is None else f" ({pf['max_dd_pct']:.1f}% of capital)"),
             f"Total R {rep['total_r']:+.2f} | average holding time {held_text(rep['avg_hold_min'])}",
             "Exits: " + (", ".join(f"{k} {v}" for k, v in rep["exits"].items()) or "none"), "", "TRADES", "-" * 56]
    for r in rep["rows"]:
        lines.append(f"{r['Suggested']} {r['Symbol']} {r['TF']} {r['Side']} entry {r['Entry']:,.2f} SL {r['Stop-loss']:,.2f} "
                     f"T1 {r['Target 1']:,.2f} | {r['Status']} | in {r['Executed']} out {r['Closed']} | "
                     f"P&L {'-' if r['P&L (Rs)'] is None else format(r['P&L (Rs)'], ',.0f')}")
    lines += ["", "Educational use only. Not investment advice."]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# storage back-ends
#   LocalStore  : a file next to the app. Free Streamlit apps lose it when they restart / redeploy.
#   GithubStore : one file on a separate branch (default "data") of your own GitHub repo. Survives restarts, and the
#                 background job and the web app can both use it.
# --------------------------------------------------------------------------
class StoreError(Exception):
    pass


class StoreConflict(StoreError):
    pass


UNCHANGED = object()


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class LocalStore:
    kind = "local"
    persistent = False

    def __init__(self, path: str):
        self.path = path

    def read(self, only_if_changed: bool = False):
        if not os.path.exists(self.path):
            return None
        with open(self.path, "r", encoding="utf-8") as fh:
            return fh.read()

    def write(self, text: str, message: str = "") -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, self.path)

    def describe(self) -> str:
        return "this server only (lost when the free app restarts)"


class GithubStore:
    kind = "github"
    persistent = True

    def __init__(self, token: str, repo: str, branch: str = "data", path: str = "journal.json",
                 api: str = "https://api.github.com", timeout: float = 25.0):
        self.token, self.repo, self.branch, self.path = token.strip(), repo.strip().strip("/"), branch, path
        self.api, self.timeout = api.rstrip("/"), timeout
        self._sha: Optional[str] = None
        self._etag: Optional[str] = None
        self._lock = threading.RLock()

    # -- plumbing -------------------------------------------------------------
    def _headers(self, extra: Optional[dict] = None) -> dict:
        h = {"Authorization": f"Bearer {self.token}", "X-GitHub-Api-Version": "2022-11-28",
             "User-Agent": "market-lens", "Accept": "application/vnd.github+json"}
        if extra:
            h.update(extra)
        return h

    def _req(self, method: str, url: str, body: Optional[dict] = None, headers: Optional[dict] = None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        hdrs = self._headers(headers)
        if data is not None:
            hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as e:
            try:
                payload = e.read()
            except Exception:
                payload = b""
            return e.code, e.headers, payload
        except Exception as exc:
            raise StoreError(f"network problem talking to GitHub: {exc}")

    def _file_url(self) -> str:
        return f"{self.api}/repos/{self.repo}/contents/{urllib.parse.quote(self.path)}"

    @staticmethod
    def _msg(payload: bytes) -> str:
        try:
            return str(json.loads(payload.decode("utf-8")).get("message", ""))[:200]
        except Exception:
            return payload[:120].decode("utf-8", "replace")

    # -- read / write ---------------------------------------------------------
    def read(self, only_if_changed: bool = False):
        with self._lock:
            hdrs = {"Accept": "application/vnd.github.raw+json"}
            if only_if_changed and self._etag:
                hdrs["If-None-Match"] = self._etag
            url = self._file_url() + "?ref=" + urllib.parse.quote(self.branch, safe="")
            status, rh, payload = self._req("GET", url, headers=hdrs)
            if status == 304:
                return UNCHANGED
            if status == 404:
                self._sha = self._etag = None
                return None
            if status == 401 or status == 403:
                raise StoreError(f"GitHub refused the token ({status}): {self._msg(payload)}. Check the token and its "
                                 "'Contents: read and write' permission for this repository.")
            if status != 200:
                raise StoreError(f"GitHub read failed ({status}): {self._msg(payload)}")
            self._etag = rh.get("ETag")
            self._sha = git_blob_sha(payload)
            return payload.decode("utf-8")

    def _ensure_branch(self) -> None:
        status, _, payload = self._req("GET", f"{self.api}/repos/{self.repo}")
        if status != 200:
            raise StoreError(f"cannot read the repository ({status}): {self._msg(payload)}")
        default = json.loads(payload.decode("utf-8")).get("default_branch", "main")
        status, _, payload = self._req("GET", f"{self.api}/repos/{self.repo}/git/ref/heads/{urllib.parse.quote(default)}")
        if status != 200:
            raise StoreError(f"cannot read branch {default} ({status}): {self._msg(payload)}")
        sha = json.loads(payload.decode("utf-8"))["object"]["sha"]
        status, _, payload = self._req("POST", f"{self.api}/repos/{self.repo}/git/refs",
                                       {"ref": f"refs/heads/{self.branch}", "sha": sha})
        if status not in (200, 201) and "already exists" not in self._msg(payload).lower():
            raise StoreError(f"cannot create branch {self.branch} ({status}): {self._msg(payload)}")

    def write(self, text: str, message: str = "Market Lens data") -> None:
        with self._lock:
            for attempt in (0, 1):
                body = {"message": message, "content": base64.b64encode(text.encode("utf-8")).decode("ascii"),
                        "branch": self.branch}
                if self._sha:
                    body["sha"] = self._sha
                status, _, payload = self._req("PUT", self._file_url(), body)
                if status in (200, 201):
                    try:
                        self._sha = json.loads(payload.decode("utf-8"))["content"]["sha"]
                    except Exception:
                        self._sha = git_blob_sha(text.encode("utf-8"))
                    self._etag = None
                    return
                msg = self._msg(payload)
                if status == 409 or (status == 422 and "sha" in msg.lower()):
                    raise StoreConflict(msg or "the file changed on GitHub meanwhile")
                if attempt == 0 and status in (404, 422) and ("branch" in msg.lower() or "not found" in msg.lower()):
                    self._ensure_branch()
                    self._sha = None
                    continue
                if status in (401, 403):
                    raise StoreError(f"GitHub refused the token ({status}): {msg}. The token needs 'Contents: read and "
                                     "write' permission for this repository.")
                raise StoreError(f"GitHub write failed ({status}): {msg}")

    def describe(self) -> str:
        return f"GitHub ({self.repo}, branch {self.branch})"


# --------------------------------------------------------------------------
# the journal (thread-safe; local file cache + optional GitHub copy)
# --------------------------------------------------------------------------
PUSH_EVERY_S = 600            # unimportant changes (a price tick on a running call) are pushed at most this often
SYNC_EVERY_S = 20


def default_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (os.path.join(here, "data"), os.path.join(tempfile.gettempdir(), "marketlens")):
        try:
            os.makedirs(base, exist_ok=True)
            probe = os.path.join(base, ".w")
            with open(probe, "w") as fh:
                fh.write("1")
            os.remove(probe)
            return os.path.join(base, "journal.json")
        except Exception:
            continue
    return os.path.join(tempfile.gettempdir(), "marketlens_journal.json")


def _rank(r: dict):
    return (1 if r.get("state") == "CLOSED" else 0, int(r.get("rev") or 0), r.get("updated_at") or "")


def _sig(r: dict):
    return (r.get("state"), r.get("t1_hit"), r.get("fill_price"), r.get("exit_price"), r.get("cursor"),
            r.get("outcome"), r.get("bars_held"))


class Journal:
    """
    All calls, plus the watch-list and settings (so a restart loses nothing).
    With `remote` set, every important change (new call, entry, target / stop-loss hit, erase, settings) is also saved to
    GitHub, and changes made by the background job are merged in. Two copies of one call are merged like this: a finished
    call beats an unfinished one, otherwise the one with the higher revision wins.
    """

    def __init__(self, path: Optional[str] = None, remote=None, persist_local: bool = True):
        self.path = path or default_path()
        self.remote = remote
        self.persist_local = persist_local
        self._lock = threading.RLock()
        self._net_lock = threading.Lock()
        self._recs: Dict[str, dict] = {}
        self.watchlist: Optional[List[str]] = None
        self.settings: dict = {}
        self.meta_rev = 0
        self.cleared_at: Optional[str] = None
        self.job_heartbeat: Optional[str] = None
        self.load_error: Optional[str] = None
        self.sync_error: Optional[str] = None
        self.push_error: Optional[str] = None
        self._dirty = False
        self._last_push = 0.0
        self._last_sync = 0.0
        self.last_remote_ok: Optional[str] = None
        self.limits = {"max_open": 0, "day_stop": 0, "same_side": 0}          # the strategy alone decides - no caps, no stop-after-losses
        self._load_local()
        if self.remote is not None:
            self.sync(force=True)

    # -- storage ------------------------------------------------------------
    def _load_local(self) -> None:
        if not self.persist_local:
            return
        with self._lock:
            try:
                if os.path.exists(self.path):
                    with open(self.path, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                    self._merge(data)
            except Exception as exc:
                self.load_error = f"Could not read the journal file ({exc}). Starting empty."
                self._recs = {}

    def _payload(self) -> dict:
        return {"version": 2, "calls": list(self._recs.values()), "cleared_at": self.cleared_at,
                "watchlist": self.watchlist, "settings": self.settings, "meta_rev": self.meta_rev,
                "job_heartbeat": self.job_heartbeat}

    def _save(self) -> None:
        if not self.persist_local:
            return
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self._payload(), fh)
            os.replace(tmp, self.path)
        except Exception as exc:
            self.load_error = f"Could not save the journal ({exc})."

    def _merge(self, data: dict) -> bool:
        """Fold another copy (file, GitHub, backup) into memory. Returns True if anything changed."""
        changed = False
        with self._lock:
            cl = data.get("cleared_at")
            if cl and (self.cleared_at is None or cl > self.cleared_at):
                self.cleared_at = cl
                for rid in [k for k, r in self._recs.items() if (r.get("created_at") or r.get("issued_at") or "") <= cl]:
                    del self._recs[rid]
                    changed = True
            for r in data.get("calls", []) or []:
                if not (isinstance(r, dict) and "id" in r and "symbol" in r):
                    continue
                if self.cleared_at and (r.get("created_at") or r.get("issued_at") or "") <= self.cleared_at:
                    continue
                cur = self._recs.get(r["id"])
                if cur is None or _rank(r) > _rank(cur):
                    self._recs[r["id"]] = r
                    changed = True
            if int(data.get("meta_rev") or 0) > self.meta_rev:
                self.meta_rev = int(data["meta_rev"])
                self.watchlist = data.get("watchlist")
                self.settings = dict(data.get("settings") or {})
                changed = True
            hb = data.get("job_heartbeat")
            if hb and (self.job_heartbeat is None or hb > self.job_heartbeat):
                self.job_heartbeat = hb
                changed = True
        return changed

    # -- GitHub sync --------------------------------------------------------
    def sync(self, force: bool = False, max_age: float = SYNC_EVERY_S) -> bool:
        """Pull changes made elsewhere (the background job, another phone). Cheap: GitHub answers 'not modified'."""
        if self.remote is None:
            return False
        if not force and time.time() - self._last_sync < max_age:
            return False
        self._last_sync = time.time()
        seed = False
        with self._net_lock:
            try:
                text = self.remote.read(only_if_changed=not force)
            except Exception as exc:
                self.sync_error = str(exc)
                return False
            self.sync_error = None
            self.last_remote_ok = _iso(ist_now())
            if text is UNCHANGED:
                return False
            changed = False
            if text:
                try:
                    changed = self._merge(json.loads(text))
                except Exception as exc:
                    self.sync_error = f"GitHub copy is not readable ({exc})."
                    return False
            else:
                seed = bool(self._recs or self.settings or self.watchlist is not None)
        if changed:
            with self._lock:
                self._save()
        if seed:                                   # first run with GitHub: upload what we already have
            self._dirty = True
            self.push()
        return changed

    def push(self) -> bool:
        """Save everything to GitHub now (merging with whatever is there first)."""
        if self.remote is None:
            return True
        with self._net_lock:
            for _ in range(4):
                try:
                    text = self.remote.read()
                    if text:
                        try:
                            self._merge(json.loads(text))
                        except Exception:
                            pass
                    with self._lock:
                        body = json.dumps(self._payload())
                    self.remote.write(body, "Market Lens data " + _iso(ist_now()))
                    self._dirty = False
                    self._last_push = time.time()
                    self.push_error = None
                    self.last_remote_ok = _iso(ist_now())
                    with self._lock:
                        self._save()
                    return True
                except StoreConflict:
                    time.sleep(0.4)
                    continue
                except Exception as exc:
                    self.push_error = str(exc)
                    return False
            self.push_error = "GitHub kept changing while saving - will retry."
            return False

    def _after_change(self, important: bool) -> None:
        if self.remote is None:
            return
        self._dirty = True
        if important or time.time() - self._last_push >= PUSH_EVERY_S:
            self.push()

    def flush(self) -> None:
        """Push anything unsaved (the background job calls this before it exits)."""
        if self.remote is not None and self._dirty:
            self.push()

    def storage_status(self) -> dict:
        return {"kind": self.remote.kind if self.remote else "local",
                "persistent": bool(self.remote and getattr(self.remote, "persistent", False)),
                "where": self.remote.describe() if self.remote else "this server only (lost when the free app restarts)",
                "sync_error": self.sync_error, "push_error": self.push_error, "unsaved": self._dirty,
                "last_ok": self.last_remote_ok, "job_heartbeat": self.job_heartbeat}

    def job_alive(self, within_min: float = 25.0) -> bool:
        """True when the background job (GitHub Actions) has run recently - the web app then does not scan twice."""
        hb = _ts(self.job_heartbeat)
        if hb is None:
            return False
        return (ist_now() - hb).total_seconds() <= within_min * 60.0

    def beat(self, push: bool = True) -> None:
        """The background job says 'I ran just now'."""
        with self._lock:
            self.job_heartbeat = _iso(ist_now())
            self._save()
        if push:
            self._after_change(True)
        else:
            self._dirty = self.remote is not None

    # -- reads --------------------------------------------------------------
    def all(self) -> List[dict]:
        self.sync()
        with self._lock:
            recs = [json.loads(json.dumps(r)) for r in self._recs.values()]
        recs.sort(key=lambda r: r["issued_at"], reverse=True)
        return recs

    def get(self, rid: str) -> Optional[dict]:
        with self._lock:
            r = self._recs.get(rid)
            return json.loads(json.dumps(r)) if r else None

    def open_records(self) -> List[dict]:
        self.sync()
        with self._lock:
            recs = [json.loads(json.dumps(r)) for r in self._recs.values() if r["state"] in OPEN_STATES]
        recs.sort(key=lambda r: r["issued_at"], reverse=True)
        return recs

    def open_for(self, symbol: str) -> Optional[dict]:
        """The running INTRADAY call for this symbol (an overnight BTST call has its own tab and does not lock the Trade tab)."""
        for r in self.open_records():
            if r["symbol"].upper() == symbol.upper() and r.get("kind") != "btst":
                return r
        return None

    def btst_records(self) -> List[dict]:
        self.sync()
        with self._lock:
            recs = [json.loads(json.dumps(r)) for r in self._recs.values() if r.get("kind") == "btst"]
        recs.sort(key=lambda r: r["issued_at"], reverse=True)
        return recs

    def intraday_records(self) -> List[dict]:
        return [r for r in self.all() if r.get("kind") != "btst"]

    def issue_btst(self, plan: dict, now, cap: int = 0, source: str = "live", suggestion: bool = False) -> Optional[dict]:
        """
        Freeze an end-of-day BTST record. suggestion=True records a BTST SUGGESTION (80-89 marks: shown, never followed);
        otherwise it is a call (90+ marks) that is followed through the next morning. cap = max calls per day (0 = no cap).
        One record per symbol per day - except that a suggestion may later be upgraded to a call. None if nothing was added.
        """
        self.sync()
        now = pd.Timestamp(now)
        with self._lock:
            rec = make_btst_record(plan, now)
            rec["source"] = source
            if suggestion:
                rec.update(state="CLOSED", outcome="SUGGESTION", result="NOT_ENTERED", fill_price=None, entry_time=None,
                           exit_time=_iso(now), pnl_per_share=0.0, pnl_amount=0.0, r_multiple=0.0, execute=False,
                           cancel_reason="BTST suggestion only - %s marks; execution needs %s." % (
                               SC._m(plan["score"]), SC._m(plan.get("execute_at", SC.DEFAULTS["execute"]))),
                           id=rec["id"] + "-SG")
            today = [r for r in self._recs.values() if r.get("kind") == "btst" and _ts(r.get("issued_at")) is not None
                     and _ts(r["issued_at"]).date() == now.date()]
            calls_today = [r for r in today if r.get("outcome") != "SUGGESTION"]
            if not suggestion and cap and len(calls_today) >= cap:
                return None
            if rec["id"] in self._recs:
                return None
            if suggestion and any(r["symbol"] == rec["symbol"] for r in today):
                return None
            if not suggestion and any(r["symbol"] == rec["symbol"] for r in calls_today):
                return None
            if not suggestion and any(r.get("kind") == "btst" and r["symbol"] == rec["symbol"] and r["state"] in OPEN_STATES
                                      for r in self._recs.values()):
                return None
            self._recs[rec["id"]] = rec
            self._save()
            out = json.loads(json.dumps(rec))
        self._after_change(True)
        return out

    def latest_for(self, symbol: str, tf: str) -> Optional[dict]:
        self.sync()
        best = None
        with self._lock:
            for r in self._recs.values():
                if r["symbol"].upper() == symbol.upper() and r["tf"] == tf and (best is None or r["issued_at"] > best["issued_at"]):
                    best = r
            return json.loads(json.dumps(best)) if best else None

    # -- the rules that keep calls from piling up ---------------------------
    def set_limits(self, **kw) -> None:
        """Kept so older saved settings do no harm: every limit stays OFF (0). There is no "stop after N losses" rule."""
        for k in self.limits:
            self.limits[k] = 0

    def day_stops(self, now, side: Optional[str] = None) -> int:
        """Stop-losses that were hit on `now`'s date (entered intraday calls only; overnight BTST calls are not counted)."""
        day = pd.Timestamp(now).date()
        n = 0
        with self._lock:
            for r in self._recs.values():
                if r.get("kind") == "btst" or (side and r.get("side") != side):
                    continue
                if r.get("outcome") == "STOP" and r.get("fill_price") is not None:
                    t = _ts(r.get("exit_time"))
                    if t is not None and t.date() == day and t <= pd.Timestamp(now):
                        n += 1
        return n

    def side_reason(self, side: str, now=None) -> Optional[str]:
        """No side limits any more: whatever meets the strategy is suggested. (Kept so older callers still work.)"""
        return None

    def block_reason(self, symbol: str, tf: str, now) -> Optional[str]:
        """The only block: one running call per symbol - its levels stay locked until it finishes."""
        cur = self.open_for(symbol)
        if cur is not None:
            return (f"A {cur['side_text']} call for {symbol} ({cur['tf']}, issued {AD._hm(cur['issued_at'])}) is already "
                    "running - its levels are locked until it finishes.")
        return None

    # -- writes -------------------------------------------------------------
    def issue(self, plan: dict, now, source: str = "live") -> Optional[dict]:
        """Freeze a new call. Returns the record, or None if the rules say no (or it already exists)."""
        self.sync()
        with self._lock:
            reason = self.block_reason(plan["symbol"], plan["tf"], now) or self.side_reason(plan["side"], now)
            if reason:
                return None
            rec = make_record(plan, now)
            rec["source"] = source
            for r in self._recs.values():
                if r["symbol"] == rec["symbol"] and r["tf"] == rec["tf"] and r["anchor_time"] == rec["anchor_time"] \
                        and r["side"] == rec["side"]:
                    return None                                   # the same candle already produced this call
            self._recs[rec["id"]] = rec
            self._save()
            out = json.loads(json.dumps(rec))
        self._after_change(True)
        return out

    def issue_suggestion(self, plan: dict, now, source: str = "live", gap_bars: int = SUGGEST_GAP_BARS) -> Optional[dict]:
        """Record a SUGGESTION (80-89 marks). None if the same symbol / side already has a record in the last few candles."""
        self.sync()
        now = pd.Timestamp(now)
        with self._lock:
            rec = make_suggestion_record(plan, now)
            rec["source"] = source
            if rec["id"] in self._recs:
                return None
            mins = max(1, int(gap_bars)) * AD.INTERVAL_MIN.get(plan["tf"], 15)
            for r in self._recs.values():
                if r["symbol"] == rec["symbol"] and r["tf"] == rec["tf"] and r["side"] == rec["side"] and r.get("kind") == rec.get("kind"):
                    t = _ts(r.get("anchor_time"))
                    if t is not None and abs((pd.Timestamp(rec["anchor_time"]) - t).total_seconds()) / 60.0 < mins:
                        return None
            self._recs[rec["id"]] = rec
            self._save()
            out = json.loads(json.dumps(rec))
        self._after_change(True)
        return out

    def update(self, rec: dict) -> None:
        important = False
        with self._lock:
            old = self._recs.get(rec["id"])
            if old is None:
                return
            new = jsonable(rec)
            if _sig(new) != _sig(old):
                new["rev"] = int(old.get("rev") or 0) + 1
                important = (new.get("state"), new.get("t1_hit"), new.get("outcome")) != \
                            (old.get("state"), old.get("t1_hit"), old.get("outcome"))
            else:
                new["rev"] = int(old.get("rev") or 0)
            self._recs[rec["id"]] = new
            self._save()
        self._after_change(important)

    def add_many(self, records: List[dict]) -> int:
        """Bulk insert finished back-test records (already settled)."""
        n = 0
        with self._lock:
            for r in records:
                if r["id"] not in self._recs:
                    self._recs[r["id"]] = r
                    n += 1
            self._save()
        self._after_change(True)
        return n

    def replace_all(self, records: List[dict]) -> int:
        """Throw away everything and keep exactly `records` (used for the saved back-test result). The erase marker and the
        new records are stamped so the new ones survive the merge with GitHub."""
        now = ist_now()
        stamp = _iso(now + pd.Timedelta(seconds=2))
        with self._lock:
            self._recs = {}
            self.cleared_at = _iso(now)
            for r in records:
                r = json.loads(json.dumps(r))
                r["created_at"] = stamp
                self._recs[r["id"]] = r
            self._save()
        self._after_change(True)
        return len(records)

    def cancel(self, rid: str, now) -> Optional[dict]:
        """The user drops a call (e.g. never took it). It stops counting as a trade."""
        with self._lock:
            r = self._recs.get(rid)
            if not r or r["state"] == "CLOSED":
                return r
            if r.get("fill_price") is not None:
                _close(r, "CANCELLED", r.get("last_price"), now, "Closed by you at the last price.")
                r["result"] = "WIN" if (r["pnl_amount"] or 0) > 0 else "LOSS" if (r["pnl_amount"] or 0) < 0 else "FLAT"
            else:
                _close(r, "CANCELLED", None, now, "Dropped by you before it filled.")
            r["rev"] = int(r.get("rev") or 0) + 1
            r["updated_at"] = _iso(ist_now())
            self._save()
            out = json.loads(json.dumps(r))
        self._after_change(True)
        return out

    def export_text(self) -> str:
        with self._lock:
            return json.dumps(self._payload(), indent=1)

    def import_text(self, text: str) -> int:
        data = json.loads(text)
        added = 0
        with self._lock:
            for r in data.get("calls", []):
                if isinstance(r, dict) and "id" in r and "symbol" in r and r["id"] not in self._recs:
                    r.setdefault("created_at", r.get("issued_at"))
                    r.setdefault("rev", 1)
                    self._recs[r["id"]] = r
                    added += 1
            if added:
                self._save()
        if added:
            self._after_change(True)
        return added

    def clear(self) -> None:
        """Erase every call (and tell GitHub, so the erase sticks)."""
        with self._lock:
            self._recs = {}
            self.cleared_at = _iso(ist_now())
            self._save()
        self._after_change(True)

    # -- watch-list and settings (kept with the calls, so they survive restarts too) -------------
    def get_watchlist(self) -> Optional[List[str]]:
        self.sync()
        with self._lock:
            return list(self.watchlist) if self.watchlist is not None else None

    def set_watchlist(self, symbols: List[str]) -> None:
        clean, seen = [], set()
        for s in symbols:
            s = str(s).strip().upper()
            if s and s not in seen:
                seen.add(s)
                clean.append(s)
        with self._lock:
            if self.watchlist == clean:
                return
            self.watchlist = clean
            self.meta_rev += 1
            self._save()
        self._after_change(True)

    def get_settings(self) -> dict:
        self.sync()
        with self._lock:
            return dict(self.settings)

    def update_settings(self, **kw) -> bool:
        with self._lock:
            cur = dict(self.settings)
            cur.update({k: jsonable(v) for k, v in kw.items()})
            if cur == self.settings:
                return False
            self.settings = cur
            self.meta_rev += 1
            self._save()
        self._after_change(True)
        return True


# --------------------------------------------------------------------------
# scanner
# --------------------------------------------------------------------------
class Scanner:
    """
    Walks the watch-list after every candle close and records the calls that pass ALL checks.
    `fetch(symbol, tf)` must return a cleaned OHLCV frame (last candle may still be forming).
    `prefetch(symbols, tfs)` is optional - it lets the app download many symbols in one request.
    """

    def __init__(self, journal: Journal, fetch: Callable[[str, str], pd.DataFrame],
                 prefetch: Optional[Callable[[List[str], List[str]], None]] = None):
        self.journal = journal
        self.fetch = fetch
        self.prefetch = prefetch
        self.cfg = {"enabled": True, "symbols": [], "tfs": ["15m"], "capital": 100000.0, "risk_pct": 1.0,
                    "min_score": AD.MIN_SCORE, "fast": False, "btst_on": True, "btst_score": BT.MIN_SCORE,
                    "btst_cost": 0.25, "btst_max": BT.MAX_PER_DAY,
                    "chain_required": True, "chain_max_age": CH.DEFAULTS["chain_max_age"]}
        self.status = {"last_scan": None, "scanned": 0, "issued_last": 0, "error": None, "scans": 0,
                       "last_track": None, "running": False}
        self._cfg_lock = threading.Lock()
        self._scan_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._last_boundary: Optional[pd.Timestamp] = None
        self._last_track: Optional[pd.Timestamp] = None
        self.source = "live"                  # "backtest" when the back-tester drives this scanner

    def configure(self, **kw) -> None:
        with self._cfg_lock:
            self.cfg.update(kw)

    def _cfg(self) -> dict:
        with self._cfg_lock:
            return dict(self.cfg)

    # -- tracking -----------------------------------------------------------
    def update_open(self, now) -> int:
        n = 0
        for rec in self.journal.open_records():
            try:
                bars = self.fetch(rec["symbol"], rec["tf"])
                track(rec, bars, now)
                self.journal.update(rec)
                n += 1
            except Exception as exc:
                self.status["error"] = f"tracking {rec['symbol']}: {exc}"
        self._last_track = pd.Timestamp(now)
        self.status["last_track"] = self._last_track
        return n

    def track_if_stale(self, now, max_age_s: float = 75.0) -> int:
        """Called by the page: refresh running calls unless the background thread just did it."""
        now = pd.Timestamp(now)
        if self._last_track is not None and (now - self._last_track).total_seconds() < max_age_s:
            return 0
        if not self.journal.open_records():
            return 0
        return self.update_open(now)

    # -- scanning -----------------------------------------------------------
    def _frames(self, sym: str, tf: str) -> Dict[str, pd.DataFrame]:
        """The candles the strategy reads: this timeframe + daily, and (Nifty / Bank Nifty only) an index-ETF volume PROXY."""
        out = {k: self.fetch(sym, k) for k in {tf, "1d"}}
        px = SC.PROXY.get(sym.upper())
        if px:
            try:
                out["_proxy"] = self.fetch(px, tf)
            except Exception:
                pass
        return out

    def _params(self, cfg: dict) -> dict:
        suggest = float(cfg.get("suggest_at", SC.DEFAULTS["suggest"]))
        execute = float(cfg.get("execute_at", SC.DEFAULTS["execute"]))
        suggest = max(50.0, min(100.0, suggest))
        execute = max(suggest, min(100.0, execute))
        return {"suggest": suggest, "execute": execute, "first_entry": cfg.get("first_entry") or SC.DEFAULTS["first_entry"]}

    def _chain_params(self, sym: str, tf: str, frames: dict, settings: dict, now, cfg: dict) -> dict:
        """NIFTY 50 / BANK NIFTY only: the uploaded option-chain file (the latest one). Stocks and the back-test get {} - unchanged."""
        if self.source != "live":
            return {}
        try:
            spot = float(frames[tf]["Close"].iloc[-1])
        except Exception:
            spot = None
        return CH.params_for(sym, settings, now, spot, bool(cfg.get("chain_required", True)), cfg.get("chain_max_age"))

    def _prefetch_list(self, symbols: List[str], tfs: List[str], out: dict) -> None:
        if self.prefetch is None:
            return
        want = list(symbols) + [SC.PROXY[x.upper()] for x in symbols if x.upper() in SC.PROXY]
        try:
            self.prefetch(want, sorted(set(tfs) | {"1d"}))
        except Exception as exc:
            out["errors"].append(f"prefetch: {exc}")

    def scan_once(self, now=None) -> dict:
        now = pd.Timestamp(now) if now is not None else ist_now()
        cfg = self._cfg()
        out = {"time": now, "tracked": 0, "scanned": 0, "issued": [], "suggested": [], "errors": []}
        if not self._scan_lock.acquire(blocking=False):
            out["errors"].append("A scan is already running.")
            return out
        try:
            self.status["running"] = True
            self.journal.sync()
            out["tracked"] = self.update_open(now)
            if cfg.get("btst_on", True) and cfg["symbols"] and btst_time(now):
                self._scan_btst(now, cfg, out)          # end of the day, no time window: BTST suggestions / calls from the same four-part strategy
            elif AD.session_open(now) and cfg["symbols"] and cfg["tfs"]:
                tfs = [t for t in cfg["tfs"] if t in SC.INTRADAY]
                params = self._params(cfg)
                self._prefetch_list(list(cfg["symbols"]), tfs, out)
                calls, ideas = [], []
                settings = self.journal.get_settings() if self.source == "live" else {}
                for tf in tfs:
                    for sym in cfg["symbols"]:
                        if self.journal.block_reason(sym, tf, now):
                            continue
                        try:
                            frames = self._frames(sym, tf)
                            res = SC.evaluate(sym, tf, frames, None, now, cfg["capital"], cfg["risk_pct"], None, None,
                                              params=dict(params, **self._chain_params(sym, tf, frames, settings, now, cfg)))
                            out["scanned"] += 1
                        except Exception as exc:
                            out["errors"].append(f"{sym} {tf}: {exc}")
                            continue
                        if res["action"] in ("ENTER_NOW", "PLACE_LIMIT") and res.get("plan"):
                            calls.append(res)
                        elif res["action"] == "SUGGEST" and res.get("plan"):
                            ideas.append(res)
                for res in sorted(calls, key=lambda r: r["score"], reverse=True):
                    rec = self.journal.issue(res["plan"], now, self.source)
                    if rec is not None:
                        out["issued"].append(rec)
                for res in sorted(ideas, key=lambda r: r["score"], reverse=True):
                    rec = self.journal.issue_suggestion(res["plan"], now, self.source)
                    if rec is not None:
                        out["suggested"].append(rec)
            self.status.update(last_scan=now, scanned=out["scanned"], issued_last=len(out["issued"]) + len(out["suggested"]),
                               scans=self.status["scans"] + 1, error=(out["errors"][0] if out["errors"] else None))
        except Exception as exc:
            self.status["error"] = f"{exc}"
            out["errors"].append(traceback.format_exc(limit=2))
        finally:
            self.status["running"] = False
            self._scan_lock.release()
        try:
            self.journal.flush()
        except Exception as exc:
            out["errors"].append(f"saving: {exc}")
        return out

    # -- BTST: end of the day, any time after 3:00 PM (no window) --------------------------------------------
    def _scan_btst(self, now: pd.Timestamp, cfg: dict, out: dict) -> None:
        cap = int(cfg.get("btst_max", 0) or 0)                   # 0 = no cap: whatever meets the strategy is recorded
        params = self._params(cfg)
        recs = self.journal.btst_records()
        have = {r["symbol"] for r in recs if _ts(r["issued_at"]) is not None and _ts(r["issued_at"]).date() == now.date()}
        todo = [s for s in dict.fromkeys(cfg["symbols"]) if s not in have]
        if not todo:
            return
        self._prefetch_list(todo, ["15m"], out)
        scanned = passed = 0
        issued, sugg, near = [], [], []
        for sym in todo:
            try:
                res = SC.evaluate(sym, "15m", self._frames(sym, "15m"), None, now, cfg["capital"], cfg["risk_pct"], None, None,
                                  params=params, mode="btst")
                scanned += 1
            except Exception as exc:
                out["errors"].append(f"BTST {sym}: {exc}")
                continue
            if res["action"] in ("ENTER_NOW", "PLACE_LIMIT") and res.get("plan"):
                passed += 1
                rec = self.journal.issue_btst(res["plan"], now, cap, self.source)
                if rec is not None:
                    issued.append(rec)
            elif res["action"] == "SUGGEST" and res.get("plan"):
                passed += 1
                rec = self.journal.issue_btst(res["plan"], now, cap, self.source, suggestion=True)
                if rec is not None:
                    sugg.append(rec)
            elif res.get("parts") and math.isfinite(res.get("score", float("nan"))) and res["score"] >= params["suggest"] - 10:
                near.append("%s %s %.0f" % (sym, "BUY" if res.get("side") == "long" else "SELL", res["score"]))
        out["scanned"] += scanned
        out["issued"].extend(issued)
        out["suggested"].extend(sugg)
        out["btst"] = {"scanned": scanned, "passed": passed}
        summary = {"date": f"{now:%Y-%m-%d}", "time": f"{now:%H:%M}", "scanned": scanned, "passed": passed,
                   "issued": [r["symbol"] + (" PE" if r["side"] == "short" else "") for r in issued],
                   "suggested": [r["symbol"] + (" PE" if r["side"] == "short" else "") for r in sugg], "near": near[:8]}
        try:
            self.journal.update_settings(btst_last=summary)
        except Exception as exc:
            out["errors"].append(f"btst summary: {exc}")

    # -- background thread --------------------------------------------------
    def _loop(self) -> None:
        while not self._stop.is_set():
            wait = 30.0
            try:
                now = ist_now()
                cfg = self._cfg()
                if cfg["enabled"] and self.journal.job_alive():
                    self.journal.sync(max_age=0)        # the background job is doing the scanning - just stay in step
                    wait = 60.0
                elif cfg["enabled"]:
                    if AD.session_open(now) or (cfg.get("btst_on", True) and btst_time(now)):
                        boundary = now.floor("5min" if AD.session_open(now) or (now.hour * 60 + now.minute) <= 16 * 60 + 30 else "30min")
                        due = self._last_boundary is None or boundary > self._last_boundary
                        if due and (now - boundary).total_seconds() >= 20:
                            self._last_boundary = boundary
                            self.scan_once(now)
                        elif self._last_track is None or (now - self._last_track).total_seconds() >= 60:
                            self.update_open(now)
                    else:
                        wait = 120.0
                        if self.journal.open_records() and (self._last_track is None
                                                           or (now - self._last_track).total_seconds() >= 300):
                            self.update_open(now)
            except Exception as exc:
                self.status["error"] = f"{exc}"
            self._stop.wait(wait)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="marketlens-scanner", daemon=True)
        self._thread.start()

    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()
