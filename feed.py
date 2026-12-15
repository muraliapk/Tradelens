"""
Market Lens - data feed (Yahoo Finance through yfinance). No Streamlit in here, so the web app, the background job
and the back-tester all share the same code.

  * fetch / prefetch     : recent candles per symbol + timeframe, cached for a short time (thread-safe)
  * history_long         : the longest history Yahoo gives for a timeframe (used by the back-test)
  * performance_table    : Nifty, Bank Nifty and sector indices - today / 1 week / 1 month / 3 months
Yahoo data is free, can lag ~15 minutes and has limits (5m and 15m candles only go back ~60 days).
"""
from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional

import pandas as pd

import engine as E

try:                                    # the data layer must still import if yfinance is missing (tests)
    import yfinance as yf
except Exception:                       # pragma: no cover
    yf = None

# Nifty 50 as per NSE Indices (Dec 2025 list; NSE reviews it every March / September - edit the watch-list if it changes).
NIFTY50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO", "BAJFINANCE",
    "BAJAJFINSV", "BEL", "BHARTIARTL", "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDIGO",
    "INFY", "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT", "M&M", "MARUTI", "MAXHEALTH",
    "NESTLEIND", "NTPC", "ONGC", "POWERGRID", "RELIANCE", "SBILIFE", "SHRIRAMFIN", "SBIN",
    "SUNPHARMA", "TCS", "TATACONSUM", "TMPV", "TATASTEEL", "TECHM", "TITAN", "TRENT",
    "ULTRACEMCO", "BSE",
]
INDEX_MAP = {"NIFTY 50": "^NSEI", "BANK NIFTY": "^NSEBANK"}

# name -> Yahoo tickers to try, in order (index tickers on Yahoo change now and then, so every row has a fallback)
MARKET_INDICES = [
    ("Nifty 50", ["^NSEI"]),
    ("Bank Nifty", ["^NSEBANK"]),
    ("Nifty Financial Services", ["^CNXFIN", "NIFTY_FIN_SERVICE.NS"]),
    ("Nifty Midcap 50", ["^NSEMDCP50"]),
    ("India VIX (fear gauge)", ["^INDIAVIX"]),
]
SECTOR_INDICES = [
    ("IT", ["^CNXIT"]),
    ("Auto", ["^CNXAUTO"]),
    ("Pharma", ["^CNXPHARMA"]),
    ("FMCG", ["^CNXFMCG"]),
    ("Metal", ["^CNXMETAL"]),
    ("Energy", ["^CNXENERGY"]),
    ("Realty", ["^CNXREALTY"]),
    ("PSU Bank", ["^CNXPSUBANK"]),
    ("Media", ["^CNXMEDIA"]),
    ("Infrastructure", ["^CNXINFRA"]),
    ("PSE (public sector)", ["^CNXPSE"]),
    ("Services", ["^CNXSERVICE"]),
    ("Commodities", ["^CNXCMDT"]),
]

FRAME_SPECS = {"5m": ("1mo", "5m"), "15m": ("1mo", "15m"), "1h": ("6mo", "1h"), "1d": ("3y", "1d"), "1wk": ("5y", "1wk")}
TTL = {"5m": 45, "15m": 60, "1h": 150, "1d": 600, "1wk": 1800}       # seconds a download is reused
HIST_SPECS = {"5m": ("60d", "5m"), "15m": ("60d", "15m"), "1h": ("2y", "1h"), "1d": ("5y", "1d"), "1wk": ("10y", "1wk")}

_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()


def to_yf(sym: str) -> str:
    s = sym.strip().upper()
    if s in INDEX_MAP:
        return INDEX_MAP[s]
    if s.startswith("^") or s.endswith(".NS") or s.endswith(".BO"):
        return s
    return s + ".NS"


def _history(sym: str, period: str, interval: str) -> pd.DataFrame:
    for _ in range(2):
        try:
            raw = yf.Ticker(sym).history(period=period, interval=interval, auto_adjust=False)
            df = E.clean_ohlcv(raw)
            if len(df):
                return df
        except Exception:
            pass
        time.sleep(1.0)
    return E.clean_ohlcv(None)


def _cache_get(key):
    with _CACHE_LOCK:
        return _CACHE.get(key)


def _cache_put(key, df) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = (time.time(), df)
        if len(_CACHE) > 700:
            for k, _ in sorted(_CACHE.items(), key=lambda kv: kv[1][0])[:150]:
                _CACHE.pop(k, None)


def fetch(symbol: str, tf: str) -> pd.DataFrame:
    """Candles for one symbol / timeframe (the last candle may still be forming). Cached for a short time."""
    key = (symbol.upper().strip(), tf)
    hit = _cache_get(key)
    if hit is not None and time.time() - hit[0] < TTL.get(tf, 120):
        return hit[1]
    period, interval = FRAME_SPECS[tf]
    df = _history(to_yf(symbol), period, interval)
    if len(df) == 0 and hit is not None:
        return hit[1]                      # keep the old candles rather than nothing
    _cache_put(key, df)
    return df


def prefetch(symbols, tfs) -> None:
    """Download many symbols per timeframe in ONE request; anything that fails is fetched one by one later."""
    for tf in tfs:
        period, interval = FRAME_SPECS[tf]
        need = []
        for s in symbols:
            hit = _cache_get((s.upper().strip(), tf))
            if hit is None or time.time() - hit[0] >= TTL.get(tf, 120):
                need.append(s)
        if len(need) < 4:
            continue
        tickers = [to_yf(s) for s in need]
        try:
            raw = yf.download(tickers, period=period, interval=interval, group_by="ticker", auto_adjust=False,
                              threads=True, progress=False)
        except Exception:
            continue
        if raw is None or not isinstance(raw.columns, pd.MultiIndex):
            continue
        top = set(raw.columns.get_level_values(0))
        for s, t in zip(need, tickers):
            if t in top:
                df = E.clean_ohlcv(raw[t])
                if len(df) >= 30:
                    _cache_put((s.upper().strip(), tf), df)


def history_long(symbol: str, tf: str) -> pd.DataFrame:
    """The longest history Yahoo offers for this timeframe (5m / 15m ~60 days, 1h ~2 years, 1d 5 years). Not cached."""
    period, interval = HIST_SPECS[tf]
    return _history(to_yf(symbol), period, interval)


def history_many(symbols: List[str], tf: str) -> Dict[str, pd.DataFrame]:
    """history_long for many symbols: one bulk request first, single requests for whatever is missing."""
    out: Dict[str, pd.DataFrame] = {}
    period, interval = HIST_SPECS[tf]
    syms = [s for s in symbols]
    if len(syms) >= 4 and yf is not None:
        tickers = [to_yf(s) for s in syms]
        try:
            raw = yf.download(tickers, period=period, interval=interval, group_by="ticker", auto_adjust=False,
                              threads=True, progress=False)
            if raw is not None and isinstance(raw.columns, pd.MultiIndex):
                top = set(raw.columns.get_level_values(0))
                for s, t in zip(syms, tickers):
                    if t in top:
                        df = E.clean_ohlcv(raw[t])
                        if len(df) >= 30:
                            out[s] = df
        except Exception:
            pass
    for s in syms:
        if s not in out:
            df = history_long(s, tf)
            if len(df):
                out[s] = df
    return out


SCAN_SCOPES = {"both": "Nifty, Bank Nifty, Nifty 50 stocks + my watchlist",
               "nifty50": "Nifty, Bank Nifty + Nifty 50 stocks", "watchlist": "My watchlist only"}
SCAN_INDICES = ["NIFTY 50", "BANK NIFTY"]          # index F&O: scanned first, on the index's own levels


def scan_universe(scope, watchlist) -> List[str]:
    """Which symbols the scanner (web app and background job) looks at. Never empty - falls back to the Nifty 50."""
    wl = [str(s).strip().upper() for s in (watchlist or []) if str(s).strip()]
    scope = scope if scope in SCAN_SCOPES else "both"
    if scope == "nifty50":
        base = SCAN_INDICES + list(NIFTY50)
    elif scope == "watchlist":
        base = wl or (SCAN_INDICES + list(NIFTY50))
    else:
        base = SCAN_INDICES + list(NIFTY50) + wl
    out, seen = [], set()
    for sym in base:
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out


# --------------------------------------------------------------------------
# market overview: indices and sectors
# --------------------------------------------------------------------------
def _pct(close: pd.Series, back: int) -> Optional[float]:
    if len(close) <= back:
        return None
    a, b = float(close.iloc[-1]), float(close.iloc[-1 - back])
    return (a / b - 1.0) * 100.0 if b else None


def performance_table(groups) -> pd.DataFrame:
    """groups: [(name, [tickers...])]. Columns: Name, Price, Day %, 1W %, 1M %, 3M %, Source (ticker used)."""
    rows = []
    tickers = [t[0] for _, t in groups]
    bulk: Dict[str, pd.DataFrame] = {}
    if yf is not None and len(tickers) >= 2:
        try:
            raw = yf.download(tickers, period="6mo", interval="1d", group_by="ticker", auto_adjust=False,
                              threads=True, progress=False)
            if raw is not None and isinstance(raw.columns, pd.MultiIndex):
                top = set(raw.columns.get_level_values(0))
                for t in tickers:
                    if t in top:
                        d = E.clean_ohlcv(raw[t])
                        if len(d) > 5:
                            bulk[t] = d
        except Exception:
            bulk = {}
    for name, cands in groups:
        df, used = None, None
        for t in cands:
            d = bulk.get(t) if t == cands[0] else None
            if d is None:
                try:
                    d = _history(t, "6mo", "1d")
                except Exception:
                    d = None
            if d is not None and len(d) > 5:
                df, used = d, t
                break
        if df is None:
            rows.append({"Name": name, "Price": None, "Day %": None, "1W %": None, "1M %": None, "3M %": None,
                         "Source": "no data from Yahoo"})
            continue
        c = df["Close"].astype(float)
        rows.append({"Name": name, "Price": float(c.iloc[-1]), "Day %": _pct(c, 1), "1W %": _pct(c, 5),
                     "1M %": _pct(c, 21), "3M %": _pct(c, 63), "Source": used})
    return pd.DataFrame(rows)
