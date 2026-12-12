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

import json
import math
import os
import re
import tempfile
import threading
import traceback
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import advisor as AD

IST = timezone(timedelta(hours=5, minutes=30))
T1_BOOK = 0.5                 # share of the position sold at Target 1
COOLDOWN_BARS = 3             # bars to wait after a stop-loss before the same symbol/timeframe can be suggested again
MAX_OPEN = 6                  # calls running at the same time, across all symbols
DAILY_HOLD_BARS = 15          # time-stop for daily-timeframe calls

OPEN_STATES = ("PENDING", "ACTIVE")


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
        "id": f"{now:%Y%m%d%H%M%S}-{_slug(plan['symbol'])}-{tf}",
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
    }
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


def track(rec: dict, bars: Optional[pd.DataFrame], now) -> dict:
    """Advance a call with the latest candles (the last one may still be forming). Safe to call repeatedly."""
    if rec["state"] == "CLOSED":
        return rec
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


def describe(rec: dict, now=None) -> dict:
    """Plain-language status for the UI: badge text, tone, detail line, and whether the entry window is open."""
    now = pd.Timestamp(now) if now is not None else ist_now()
    st, oc = rec["state"], rec.get("outcome")
    side = rec["side_text"]
    window = False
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
# the journal (JSON file, thread-safe)
# --------------------------------------------------------------------------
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


class Journal:
    def __init__(self, path: Optional[str] = None):
        self.path = path or default_path()
        self._lock = threading.RLock()
        self._recs: Dict[str, dict] = {}
        self.load_error: Optional[str] = None
        self._load()

    # -- storage ------------------------------------------------------------
    def _load(self) -> None:
        with self._lock:
            try:
                if os.path.exists(self.path):
                    with open(self.path, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                    self._recs = {r["id"]: r for r in data.get("calls", []) if isinstance(r, dict) and "id" in r}
            except Exception as exc:
                self.load_error = f"Could not read the journal file ({exc}). Starting empty."
                self._recs = {}

    def _save(self) -> None:
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"version": 1, "calls": list(self._recs.values())}, fh)
            os.replace(tmp, self.path)
        except Exception as exc:
            self.load_error = f"Could not save the journal ({exc})."

    # -- reads --------------------------------------------------------------
    def all(self) -> List[dict]:
        with self._lock:
            recs = [json.loads(json.dumps(r)) for r in self._recs.values()]
        recs.sort(key=lambda r: r["issued_at"], reverse=True)
        return recs

    def get(self, rid: str) -> Optional[dict]:
        with self._lock:
            r = self._recs.get(rid)
            return json.loads(json.dumps(r)) if r else None

    def open_records(self) -> List[dict]:
        return [r for r in self.all() if r["state"] in OPEN_STATES]

    def open_for(self, symbol: str) -> Optional[dict]:
        for r in self.open_records():
            if r["symbol"].upper() == symbol.upper():
                return r
        return None

    def latest_for(self, symbol: str, tf: str) -> Optional[dict]:
        for r in self.all():
            if r["symbol"].upper() == symbol.upper() and r["tf"] == tf:
                return r
        return None

    # -- the rules that keep calls from piling up ---------------------------
    def block_reason(self, symbol: str, tf: str, now) -> Optional[str]:
        now = pd.Timestamp(now)
        cur = self.open_for(symbol)
        if cur is not None:
            return (f"A {cur['side_text']} call for {symbol} ({cur['tf']}, issued {AD._hm(cur['issued_at'])}) is already "
                    "running - its levels are locked until it finishes.")
        recent = self.latest_for(symbol, tf)
        if recent is not None and recent["state"] == "CLOSED" and recent.get("outcome") == "STOP":
            wait_until = _ts(recent["exit_time"]) + pd.Timedelta(minutes=COOLDOWN_BARS * AD.INTERVAL_MIN.get(tf, 1440))
            if now < wait_until:
                return f"Cooling off after a stop-loss on {symbol}: a new idea is allowed after {AD._hm(wait_until)}."
        if len(self.open_records()) >= MAX_OPEN:
            return f"{MAX_OPEN} calls are already running - finish some before taking more."
        return None

    # -- writes -------------------------------------------------------------
    def issue(self, plan: dict, now) -> Optional[dict]:
        """Freeze a new call. Returns the record, or None if the rules say no (or it already exists)."""
        with self._lock:
            reason = self.block_reason(plan["symbol"], plan["tf"], now)
            if reason:
                return None
            rec = make_record(plan, now)
            for r in self._recs.values():
                if r["symbol"] == rec["symbol"] and r["tf"] == rec["tf"] and r["anchor_time"] == rec["anchor_time"] \
                        and r["side"] == rec["side"]:
                    return None                                   # the same candle already produced this call
            self._recs[rec["id"]] = rec
            self._save()
            return json.loads(json.dumps(rec))

    def update(self, rec: dict) -> None:
        with self._lock:
            if rec["id"] in self._recs:
                self._recs[rec["id"]] = jsonable(rec)
                self._save()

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
            self._save()
            return json.loads(json.dumps(r))

    def export_text(self) -> str:
        with self._lock:
            return json.dumps({"version": 1, "calls": list(self._recs.values())}, indent=1)

    def import_text(self, text: str) -> int:
        data = json.loads(text)
        added = 0
        with self._lock:
            for r in data.get("calls", []):
                if isinstance(r, dict) and "id" in r and "symbol" in r and r["id"] not in self._recs:
                    self._recs[r["id"]] = r
                    added += 1
            if added:
                self._save()
        return added

    def clear(self) -> None:
        with self._lock:
            self._recs = {}
            self._save()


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
                    "min_score": AD.MIN_SCORE}
        self.status = {"last_scan": None, "scanned": 0, "issued_last": 0, "error": None, "scans": 0,
                       "last_track": None, "running": False}
        self._cfg_lock = threading.Lock()
        self._scan_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._last_boundary: Optional[pd.Timestamp] = None
        self._last_track: Optional[pd.Timestamp] = None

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
        keys = {tf, "1d"} | set(AD.HTF.get(tf, []))
        return {k: self.fetch(sym, k) for k in keys}

    def scan_once(self, now=None) -> dict:
        now = pd.Timestamp(now) if now is not None else ist_now()
        cfg = self._cfg()
        out = {"time": now, "tracked": 0, "scanned": 0, "issued": [], "errors": []}
        if not self._scan_lock.acquire(blocking=False):
            out["errors"].append("A scan is already running.")
            return out
        try:
            self.status["running"] = True
            out["tracked"] = self.update_open(now)
            if AD.session_open(now) and cfg["symbols"] and cfg["tfs"]:
                tfs = [t for t in cfg["tfs"] if t in AD.TRADE_TFS]
                if self.prefetch is not None:
                    try:
                        self.prefetch(list(cfg["symbols"]), sorted({*tfs, "1d", *[h for t in tfs for h in AD.HTF.get(t, [])]}))
                    except Exception as exc:
                        out["errors"].append(f"prefetch: {exc}")
                bench = {}
                for k in sorted({AD.MARKET_TF.get(t, "1d") for t in tfs} | {"1d"}):
                    try:
                        bench[k] = self.fetch("NIFTY 50", k)
                    except Exception as exc:
                        out["errors"].append(f"Nifty {k}: {exc}")
                found = []
                for tf in tfs:
                    for sym in cfg["symbols"]:
                        if self.journal.block_reason(sym, tf, now):
                            continue
                        try:
                            res = AD.evaluate(sym, tf, self._frames(sym, tf), bench, now, cfg["capital"], cfg["risk_pct"],
                                              None, cfg["min_score"])
                            out["scanned"] += 1
                        except Exception as exc:
                            out["errors"].append(f"{sym} {tf}: {exc}")
                            continue
                        if res["action"] in ("ENTER_NOW", "PLACE_LIMIT") and res.get("plan"):
                            found.append(res)
                found.sort(key=lambda r: (r["action"] == "ENTER_NOW", r["score"]), reverse=True)
                for res in found:
                    rec = self.journal.issue(res["plan"], now)
                    if rec is not None:
                        out["issued"].append(rec)
            self.status.update(last_scan=now, scanned=out["scanned"], issued_last=len(out["issued"]),
                               scans=self.status["scans"] + 1, error=(out["errors"][0] if out["errors"] else None))
        except Exception as exc:
            self.status["error"] = f"{exc}"
            out["errors"].append(traceback.format_exc(limit=2))
        finally:
            self.status["running"] = False
            self._scan_lock.release()
        return out

    # -- background thread --------------------------------------------------
    def _loop(self) -> None:
        while not self._stop.is_set():
            wait = 30.0
            try:
                now = ist_now()
                cfg = self._cfg()
                if cfg["enabled"]:
                    if AD.session_open(now):
                        boundary = now.floor("5min")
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
