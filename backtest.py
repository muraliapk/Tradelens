"""
Market Lens - back-test.

It replays the REAL live scanner over past candles, one step at a time, exactly as if it had been running then:
  * at every step the scanner only sees candles that had already CLOSED at that moment (no peeking at the future),
  * the same checks, scorecard, sizing, one-call-per-symbol / cool-off / max-open rules and the same result accounting
    (50% at target 1, stop moves to entry, 3:15 PM square-off, stop-first when one candle touches both) are used,
  * every call that passes is recorded, then followed candle by candle until it ends.
So the numbers are comparable with the live journal. What it cannot do: it does not know news, results days or circuit
limits, uses current Nifty-50 names (survivorship), and deducts no brokerage, taxes or slippage. Yahoo only keeps ~60 days
of 5-minute and 15-minute candles, so those timeframes cover about two months; 1-hour and daily cover six months or more.
A good back-test is no promise of future profit - and tuning the rules until the back-test looks good only fools you.
"""
from __future__ import annotations

import threading
import time
import traceback
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

import advisor as AD
import journal as J

STEP_MIN = 15                                   # intraday ideas are checked every 15 minutes
OHLCV = ["Open", "High", "Low", "Close", "Volume"]
_CLOSE = pd.Timedelta(hours=AD.CLOSE_T[0], minutes=AD.CLOSE_T[1])


def bar_ends(index, tf: str) -> np.ndarray:
    """When each candle finishes (vectorised twin of advisor.bar_end)."""
    idx = pd.DatetimeIndex(index)
    if tf in AD.INTERVAL_MIN:
        end = idx + pd.Timedelta(minutes=AD.INTERVAL_MIN[tf])
        close = idx.normalize() + _CLOSE
        return np.where(idx < close, np.minimum(end.values, close.values), end.values)
    if tf == "1d":
        return (idx.normalize() + _CLOSE).values
    if tf == "1wk":
        monday = idx.normalize() - pd.to_timedelta(idx.weekday, unit="D")
        return (monday + pd.Timedelta(days=4) + _CLOSE).values
    return (idx + pd.Timedelta(days=1)).values


class HistoryFeed:
    """Serves candles 'as of' a past moment: only candles that had already closed, so nothing from the future leaks in."""

    def __init__(self, hist: Dict[str, Dict[str, pd.DataFrame]]):
        self.hist = hist
        self.now: Optional[pd.Timestamp] = None
        self._ends: Dict[tuple, np.ndarray] = {}
        self._empty = pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([]), dtype=float)

    def set_time(self, now) -> None:
        self.now = pd.Timestamp(now)

    def fetch(self, symbol: str, tf: str) -> pd.DataFrame:
        df = self.hist.get(symbol, {}).get(tf)
        if df is None or len(df) == 0 or self.now is None:
            return self._empty
        key = (symbol, tf)
        ends = self._ends.get(key)
        if ends is None:
            ends = bar_ends(df.index, tf)
            self._ends[key] = ends
        n = int(np.searchsorted(ends, np.datetime64(self.now), side="right"))
        out = df.iloc[:n]
        if tf == "1d":
            # a daily call is decided at the open: today's candle is "forming" - only its opening price is known yet
            today = self.now.normalize()
            pos = int(df.index.searchsorted(today))
            if pos < len(df) and df.index[pos] == today and pos >= n:
                o = float(df["Open"].iloc[pos])
                row = pd.DataFrame({"Open": [o], "High": [o], "Low": [o], "Close": [o], "Volume": [0.0]},
                                   index=pd.DatetimeIndex([today]))
                out = pd.concat([out, row])
        return out


def needed_frames(tfs: List[str]) -> List[str]:
    need = set()
    for t in tfs:
        need |= {t, "1d", *AD.HTF.get(t, []), AD.MARKET_TF.get(t, "1d")}
    return sorted(need, key=lambda x: ["5m", "15m", "1h", "1d", "1wk"].index(x) if x in ("5m", "15m", "1h", "1d", "1wk") else 9)


def step_times(tf: str, day: pd.Timestamp) -> List[pd.Timestamp]:
    """The moments (just after a candle closes) at which the scanner looks at this timeframe on one day."""
    d = day.normalize()
    first = AD._at(d, AD.FIRST_ENTRY) + pd.Timedelta(seconds=20)
    if tf == "1d":
        return [first]
    last = AD._at(d, AD.LAST_ENTRY[tf])
    step = 60 if tf == "1h" else STEP_MIN
    out, t = [], AD._at(d, AD.OPEN_T) + pd.Timedelta(minutes=step if tf == "1h" else 15)
    while t + pd.Timedelta(seconds=20) <= last:
        if t + pd.Timedelta(seconds=20) >= first:
            out.append(t + pd.Timedelta(seconds=20))
        t += pd.Timedelta(minutes=step)
    return out


def run_backtest(hist: Dict[str, Dict[str, pd.DataFrame]], symbols: List[str], tfs: List[str], start, end,
                 capital: float = 100000.0, risk_pct: float = 1.0, min_score: float = AD.MIN_SCORE,
                 progress: Optional[Callable[[int, int, str], None]] = None,
                 should_stop: Optional[Callable[[], bool]] = None, fast: bool = True) -> dict:
    """Replay [start, end]. `hist[symbol][tf]` holds the full candle history; "NIFTY 50" must be in `hist`.
    fast=True skips the heavy maths on sideways stretches (they can never give a call) - same calls, much quicker."""
    t0 = time.time()
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    tfs = [t for t in tfs if t in AD.TRADE_TFS]
    feed = HistoryFeed(hist)
    jr = J.Journal(persist_local=False)
    sc = J.Scanner(jr, feed.fetch)
    sc.source = "backtest"
    sc.configure(symbols=list(symbols), capital=float(capital), risk_pct=float(risk_pct), min_score=float(min_score),
                 fast=fast)
    cal = hist.get("NIFTY 50", {}).get("1d")
    if cal is None or len(cal) == 0:
        raise ValueError("No Nifty daily candles - needed as the market reference.")
    days = [d for d in cal.index.normalize().unique() if start <= d <= end and d.weekday() < 5]
    plan: List[tuple] = []
    for d in days:
        slots: Dict[pd.Timestamp, List[str]] = {}
        for tf in tfs:
            for t in step_times(tf, d):
                slots.setdefault(t, []).append(tf)
        for t in sorted(slots):
            plan.append((d, t, slots[t]))
    total = len(plan)
    evaluated, errors, issued = 0, [], 0
    last_day = None
    for i, (d, t, due) in enumerate(plan):
        if should_stop is not None and should_stop():
            break
        if last_day is not None and d != last_day:
            feed.set_time(last_day + _CLOSE + pd.Timedelta(minutes=21))
            sc.update_open(feed.now)                              # follow running calls past the 3:15 square-off
        last_day = d
        feed.set_time(t)
        sc.cfg["tfs"] = due
        out = sc.scan_once(t)
        evaluated += out["scanned"]
        issued += len(out["issued"])
        for e in out["errors"]:
            if len(errors) < 8 and e not in errors:
                errors.append(e)
        if progress is not None and (i % 5 == 0 or i == total - 1):
            progress(i + 1, total, f"{d:%d %b %Y}: {issued} calls so far")
    if last_day is not None:
        feed.set_time(last_day + _CLOSE + pd.Timedelta(minutes=21))
        sc.update_open(feed.now)
        feed.set_time(last_day + pd.Timedelta(days=1, hours=9, minutes=16))
        sc.update_open(feed.now)                                  # a daily call is judged by the next day's candle
    records = jr.all()
    for r in records:
        r["source"] = "backtest"
    cov = {}
    for tf in tfs:
        firsts = [h[tf].index[0] for s, h in hist.items() if s in symbols and tf in h and len(h[tf])]
        lasts = [h[tf].index[-1] for s, h in hist.items() if s in symbols and tf in h and len(h[tf])]
        if firsts:
            cov[tf] = {"from": min(firsts).strftime("%Y-%m-%d"), "to": max(lasts).strftime("%Y-%m-%d")}
    return {"records": records, "evaluated": evaluated, "steps": total, "days": len(days), "errors": errors,
            "coverage": cov, "elapsed_s": round(time.time() - t0, 1), "stopped": bool(should_stop and should_stop()),
            "params": {"symbols": list(symbols), "tfs": tfs, "start": f"{start:%Y-%m-%d}", "end": f"{end:%Y-%m-%d}",
                       "capital": capital, "risk_pct": risk_pct, "min_score": min_score}}


class BacktestRunner:
    """Runs one back-test in a background thread (the page stays usable) and keeps its progress."""

    def __init__(self):
        self.status = {"state": "idle", "done": 0, "total": 0, "message": "", "started": None, "finished": None,
                       "error": None}
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.result: Optional[dict] = None

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self) -> None:
        self._stop.set()

    def start(self, loader: Callable[[List[str], str], Dict[str, pd.DataFrame]], params: dict,
              on_done: Optional[Callable[[dict], None]] = None) -> bool:
        """loader(symbols, tf) -> {symbol: candles}. params: symbols, tfs, months, capital, risk_pct, min_score."""
        if self.running():
            return False
        self._stop.clear()
        self.result = None
        self.status.update(state="loading", done=0, total=0, message="Downloading history from Yahoo…",
                           started=J.ist_now(), finished=None, error=None)
        self._thread = threading.Thread(target=self._run, args=(loader, dict(params), on_done), daemon=True,
                                        name="marketlens-backtest")
        self._thread.start()
        return True

    def _run(self, loader, p, on_done) -> None:
        try:
            symbols = list(p["symbols"])
            tfs = [t for t in p["tfs"] if t in AD.TRADE_TFS]
            need = needed_frames(tfs)
            hist: Dict[str, Dict[str, pd.DataFrame]] = {}
            for k, tf in enumerate(need):
                if self._stop.is_set():
                    break
                self.status["message"] = f"Downloading {tf} candles ({k + 1}/{len(need)})…"
                got = loader(symbols + ["NIFTY 50"], tf)
                for s, df in got.items():
                    hist.setdefault(s, {})[tf] = df
            if self._stop.is_set():
                self.status.update(state="stopped", message="Stopped.", finished=J.ist_now())
                return
            end = J.ist_now().normalize()
            start = end - pd.DateOffset(months=int(p.get("months", 6)))
            self.status.update(state="running", message="Replaying the scanner over the past candles…")

            def prog(done, total, msg):
                self.status.update(done=done, total=total, message=msg)

            res = run_backtest(hist, symbols, tfs, start, end, p.get("capital", 100000.0), p.get("risk_pct", 1.0),
                               p.get("min_score", AD.MIN_SCORE), prog, self._stop.is_set)
            res["missing"] = [s for s in symbols if s not in hist or not any(len(v) for v in hist[s].values())]
            self.result = res
            if on_done is not None:
                on_done(res)
            self.status.update(state="stopped" if res["stopped"] else "done", finished=J.ist_now(),
                               message=f"Finished: {len(res['records'])} calls in {res['elapsed_s']:.0f}s.")
        except Exception as exc:
            self.status.update(state="error", error=f"{exc}", finished=J.ist_now(), message="The back-test failed.")
            self.status["trace"] = traceback.format_exc(limit=3)
