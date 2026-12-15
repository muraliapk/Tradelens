"""
Market Lens - pre-open and market-mood data. No Streamlit in here.

What it puts together (every part is optional - if a source is not reachable the rest still shows):
  * global cues      : US, Asian, crude and rupee moves overnight, turned into one simple mood
  * history          : on days when the S&P 500 moved like it did last night, how did the Nifty actually open and close?
  * NSE pre-open     : the exchange's own pre-open table (best effort - NSE often refuses requests from cloud servers)
  * news             : latest market headlines with a keyword-based tone and the usual sensitivity of each topic
  * opening reaction : after 9:15 - gap, first candle, whether the gap is holding, how heavy volume is vs a normal day
Yahoo Finance has NO pre-open order book and no index volume, so "volume building up" is measured on the ten
biggest Nifty stocks after the market opens. Nothing here predicts anything; it only describes.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional
from urllib.parse import quote_plus

import numpy as np
import pandas as pd

import feed as FD

try:
    import requests
except Exception:                         # pragma: no cover
    requests = None

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36")

# name, Yahoo ticker, weight, +1 = good for India when it rises / -1 = bad for India when it rises
GLOBAL_CUES = [
    ("S&P 500", "^GSPC", 0.28, 1), ("Nasdaq", "^IXIC", 0.18, 1), ("Dow Jones", "^DJI", 0.08, 1),
    ("Nikkei 225 (Japan)", "^N225", 0.10, 1), ("Hang Seng (Hong Kong)", "^HSI", 0.10, 1),
    ("Shanghai (China)", "000001.SS", 0.06, 1), ("Brent crude oil", "BZ=F", 0.12, -1),
    ("US dollar vs rupee", "INR=X", 0.08, -1),
]
OTHER_CUES = [("Gold", "GC=F"), ("US 10-year yield", "^TNX"), ("India VIX (fear gauge)", "^INDIAVIX")]
HEAVY = ["RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "ITC", "BHARTIARTL", "LT", "SBIN", "AXISBANK"]

NEWS_QUERIES = [
    "Nifty Sensex stock market India",
    "RBI OR SEBI OR Fed OR crude oil OR rupee India markets",
    "FII DII flows India stocks",
]
POS_WORDS = ["rally", "rallies", "surge", "surges", "jump", "jumps", "gain", "gains", "rise", "rises", "climb", "climbs",
             "record high", "upbeat", "boost", "strong", "buying", "inflow", "inflows", "rate cut", "optimism", "recovery",
             "recover", "soar", "soars", "bullish", "outperform", "beat", "beats", "upgrade", "positive", "higher"]
NEG_WORDS = ["fall", "falls", "drop", "drops", "slump", "plunge", "plunges", "tumble", "tumbles", "crash", "sell-off",
             "selloff", "weak", "fear", "fears", "outflow", "outflows", "rate hike", "war", "tension", "tensions", "tariff",
             "tariffs", "downgrade", "bearish", "loss", "losses", "slide", "slides", "sink", "sinks", "worry", "worries",
             "concern", "concerns", "uncertainty", "volatile", "volatility", "negative", "lower", "slowdown", "miss", "misses"]
REACT_HINTS = [
    (("rbi", "repo", "rate cut", "rate hike", "mpc"), "Interest-rate news: banks, NBFCs, realty and autos react first."),
    (("crude", "oil", "brent", "opec"), "Crude: oil marketing companies, paints, tyres and airlines move the opposite way to crude."),
    (("fed", "powell", "us inflation", "treasury", "yield"), "US rates: IT stocks and foreign-flow heavyweights follow US cues."),
    (("fii", "fpi", "dii", "foreign investors", "inflow", "outflow"), "Foreign flows: heavyweight banks and Reliance carry the index on these days."),
    (("tariff", "trade war", "export"), "Trade/tariff news: exporters (IT, pharma, textiles, auto parts) react most."),
    (("results", "earnings", "q1", "q2", "q3", "q4", "profit"), "Results: the stock gaps first, then its sector peers follow."),
    (("budget", "gst", "policy"), "Policy news: the affected sector moves sharply; the index reacts less."),
    (("rupee", "dollar", "inr"), "Rupee: a weaker rupee helps IT/pharma exporters and hurts importers and oil companies."),
]


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _f(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def phase(now) -> dict:
    """Where the trading day is, in plain words."""
    now = pd.Timestamp(now)
    mins = now.hour * 60 + now.minute
    if now.weekday() >= 5:
        return {"key": "weekend", "text": "Weekend - the market is closed."}
    if mins < 9 * 60:
        return {"key": "before", "text": "Before the pre-open session (it starts at 9:00 AM)."}
    if mins < 9 * 60 + 8:
        return {"key": "preopen", "text": "Pre-open session: orders are being collected (9:00 - 9:08 AM)."}
    if mins < 9 * 60 + 15:
        return {"key": "preopen2", "text": "Pre-open: opening prices are being matched (9:08 - 9:15 AM)."}
    if mins <= 15 * 60 + 30:
        return {"key": "open", "text": "Market is open."}
    return {"key": "closed", "text": "Market has closed for the day."}


def _http_get(url: str, timeout: float = 7.0) -> str:
    if requests is None:
        raise RuntimeError("the 'requests' package is not installed")
    r = requests.get(url, headers={"User-Agent": UA, "Accept": "application/rss+xml,application/xml,text/xml,*/*"},
                     timeout=timeout)
    r.raise_for_status()
    return r.text


# --------------------------------------------------------------------------
# 1. global cues -> one mood
# --------------------------------------------------------------------------
def mood_label(score: float) -> str:
    if score >= 35:
        return "Positive"
    if score >= 12:
        return "Mildly positive"
    if score > -12:
        return "Flat / mixed"
    if score > -35:
        return "Mildly negative"
    return "Negative"


def global_cues() -> dict:
    groups = [(n, [t]) for n, t, _, _ in GLOBAL_CUES] + [(n, [t]) for n, t in OTHER_CUES]
    tab = FD.performance_table(groups)
    num, den, used, missing = 0.0, 0.0, 0, []
    for n, t, w, sign in GLOBAL_CUES:
        row = tab[tab["Name"] == n]
        v = _f(row["Day %"].iloc[0]) if len(row) else None
        if v is None:
            missing.append(n)
            continue
        num += w * sign * max(-1.0, min(1.0, v / 1.5))
        den += w
        used += 1
    score = 100.0 * num / den if den > 0 else 0.0
    return {"table": tab, "score": float(score), "label": mood_label(score) if used else "No data", "used": used,
            "missing": missing}


# --------------------------------------------------------------------------
# 2. how the Nifty behaved on similar nights in the past
# --------------------------------------------------------------------------
BINS = [("S&P 500 fell more than 0.5%", lambda x: x < -0.5), ("S&P 500 within +/-0.5%", lambda x: -0.5 <= x <= 0.5),
        ("S&P 500 rose more than 0.5%", lambda x: x > 0.5)]


def history_reaction(us_ret_now: Optional[float]) -> dict:
    us = FD.history_long("^GSPC", "1d")
    nf = FD.history_long("NIFTY 50", "1d")
    if us is None or nf is None or len(us) < 150 or len(nf) < 150:
        return {"ok": False, "why": "Not enough history from Yahoo."}
    us_ret = us["Close"].astype(float).pct_change().dropna() * 100.0
    us_ret.index = pd.DatetimeIndex(us_ret.index).normalize()
    n = nf.copy()
    n.index = pd.DatetimeIndex(n.index).normalize()
    n["gap"] = (n["Open"] / n["Close"].shift(1) - 1.0) * 100.0
    n["day"] = (n["Close"] / n["Open"] - 1.0) * 100.0
    n = n.dropna(subset=["gap", "day"])
    pos = us_ret.index.searchsorted(n.index, side="left") - 1      # the last US session BEFORE each Nifty day
    ok = pos >= 0
    n = n[ok]
    n["us"] = us_ret.to_numpy()[pos[ok]]
    rows, current = [], None
    for i, (name, fn) in enumerate(BINS):
        sub = n[n["us"].apply(fn)]
        if len(sub) < 8:
            continue
        rows.append({"Last night": name, "Days": int(len(sub)),
                     "Nifty opened higher %": round(float((sub["gap"] > 0).mean() * 100.0), 0),
                     "Median opening gap %": round(float(sub["gap"].median()), 2),
                     "Closed above its open %": round(float((sub["day"] > 0).mean() * 100.0), 0),
                     "Median open-to-close %": round(float(sub["day"].median()), 2)})
        if us_ret_now is not None and fn(us_ret_now):
            current = len(rows) - 1
    return {"ok": bool(rows), "table": pd.DataFrame(rows), "current": current, "years": round(len(n) / 250.0, 1),
            "why": "" if rows else "Not enough comparable days."}


# --------------------------------------------------------------------------
# 3. NSE pre-open table (best effort)
# --------------------------------------------------------------------------
def _nse_get(key: str = "FO") -> dict:
    if requests is None:
        raise RuntimeError("the 'requests' package is not installed")
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept": "application/json,text/plain,*/*", "Accept-Language": "en-US,en;q=0.9",
                      "Referer": "https://www.nseindia.com/market-data/pre-open-market-cm-and-emerge-market"})
    s.get("https://www.nseindia.com", timeout=6)
    r = s.get(f"https://www.nseindia.com/api/market-data-pre-open?key={key}", timeout=6)
    if r.status_code != 200:
        raise RuntimeError(f"NSE answered {r.status_code}")
    return r.json()


def nse_preopen(key: str = "FO") -> dict:
    try:
        j = _nse_get(key)
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:140]}
    try:
        rows = []
        for it in (j.get("data") or []):
            md = it.get("metadata") or {}
            det = (it.get("detail") or {}).get("preOpenMarket") or {}
            sym = md.get("symbol")
            if not sym:
                continue
            rows.append({"Symbol": sym, "Indicative price": _f(det.get("IEP")) or _f(md.get("iep")) or _f(md.get("lastPrice")),
                         "Change %": _f(md.get("pChange")), "Prev close": _f(md.get("previousClose")),
                         "Matched quantity": _f(det.get("finalQuantity")) or _f(md.get("finalQuantity")),
                         "Buy qty (total)": _f(det.get("totalBuyQuantity")), "Sell qty (total)": _f(det.get("totalSellQuantity"))})
        df = pd.DataFrame(rows)
        if not len(df):
            return {"ok": False, "error": "NSE returned an empty table (it is filled only during 9:00 - 9:15 AM)."}
        return {"ok": True, "table": df, "advances": j.get("advances"), "declines": j.get("declines"),
                "unchanged": j.get("unchanged"), "time": j.get("timestamp")}
    except Exception as exc:
        return {"ok": False, "error": f"could not read NSE's reply ({exc})"}


# --------------------------------------------------------------------------
# 4. news
# --------------------------------------------------------------------------
def tone(title: str) -> int:
    t = " " + title.lower() + " "
    pos = sum(1 for w in POS_WORDS if (" " + w + " ") in t or (" " + w + ",") in t or (" " + w + ":") in t)
    neg = sum(1 for w in NEG_WORDS if (" " + w + " ") in t or (" " + w + ",") in t or (" " + w + ":") in t)
    return int(np.sign(pos - neg))


def react_hint(title: str) -> str:
    t = title.lower()
    for keys, text in REACT_HINTS:
        if any(re.search(r"\b" + re.escape(k) + r"\b", t) for k in keys):
            return text
    return ""


def news(max_items: int = 10) -> dict:
    items: List[dict] = []
    seen = set()
    errs = []
    for q in NEWS_QUERIES:
        url = f"https://news.google.com/rss/search?q={quote_plus(q + ' when:1d')}&hl=en-IN&gl=IN&ceid=IN:en"
        try:
            root = ET.fromstring(_http_get(url))
        except Exception as exc:
            errs.append(str(exc)[:100])
            continue
        for it in root.findall(".//item"):
            title = (it.findtext("title") or "").strip()
            if not title:
                continue
            key = re.sub(r"[^a-z0-9]", "", title.lower())[:60]
            if key in seen:
                continue
            seen.add(key)
            src = (it.findtext("source") or "").strip()
            head = title
            if " - " in title:
                head, tail = title.rsplit(" - ", 1)
                src = src or tail
            try:
                when = pd.Timestamp(parsedate_to_datetime(it.findtext("pubDate"))).tz_convert("Asia/Kolkata").tz_localize(None)
            except Exception:
                when = None
            items.append({"title": head.strip(), "source": src, "time": when, "link": (it.findtext("link") or "").strip(),
                          "tone": tone(head), "hint": react_hint(head)})
    items.sort(key=lambda d: (d["time"] is not None, d["time"] or pd.Timestamp(0)), reverse=True)
    items = items[:max_items]
    pos = sum(1 for d in items if d["tone"] > 0)
    neg = sum(1 for d in items if d["tone"] < 0)
    label = ("No headlines" if not items else "Mostly positive" if pos - neg >= 2 else "Mostly negative" if neg - pos >= 2
             else "Mixed / neutral")
    return {"items": items, "positive": pos, "negative": neg, "label": label,
            "error": ("; ".join(errs) if errs and not items else "")}


# --------------------------------------------------------------------------
# 5. what the market did after the open
# --------------------------------------------------------------------------
def opening_reaction(now) -> dict:
    now = pd.Timestamp(now)
    out = {"ok": False, "why": "", "reads": []}
    m15 = FD.fetch("NIFTY 50", "15m")
    d1 = FD.fetch("NIFTY 50", "1d")
    if m15 is None or len(m15) < 10 or d1 is None or len(d1) < 3:
        out["why"] = "Nifty candles are not available right now."
        return out
    day = now.normalize()
    today = m15[m15.index.normalize() == day]
    if len(today) == 0:
        out["why"] = "No candle from today yet - the reaction appears once the market opens at 9:15 AM."
        return out
    prev = d1[d1.index.normalize() < day]
    if len(prev) == 0:
        out["why"] = "No previous close."
        return out
    pc = float(prev["Close"].iloc[-1])
    o = float(today["Open"].iloc[0])
    last = float(today["Close"].iloc[-1])
    gap = (o / pc - 1.0) * 100.0
    first = today.iloc[0]
    fr = float(first["High"] - first["Low"])
    firsts = m15[m15.index.normalize() < day].groupby(m15.index[m15.index.normalize() < day].normalize()).head(1)
    avg_fr = float((firsts["High"] - firsts["Low"]).tail(10).mean()) if len(firsts) else float("nan")
    first_up = float(first["Close"]) > float(first["Open"])
    reads = []
    word = "gap-up" if gap > 0.15 else "gap-down" if gap < -0.15 else "flat"
    reads.append(f"The Nifty opened {gap:+.2f}% ({word}) at {o:,.2f} after closing at {pc:,.2f}.")
    if math.isfinite(avg_fr) and avg_fr > 0:
        reads.append(f"The first 15-minute candle was {'up' if first_up else 'down'} and {fr / avg_fr:.1f}x a normal opening candle's size.")
    if gap > 0.15:
        filled = float(today["Low"].min()) <= pc
        reads.append("The gap-up has been filled (price came back to yesterday's close)." if filled
                     else "The gap-up is holding - price has stayed above yesterday's close.")
    elif gap < -0.15:
        filled = float(today["High"].max()) >= pc
        reads.append("The gap-down has been filled (price climbed back to yesterday's close)." if filled
                     else "The gap-down is holding - price has stayed below yesterday's close.")
    reads.append(f"Now {last:,.2f}: {'above' if last > o else 'below' if last < o else 'at'} the day's open, "
                 f"{(last / pc - 1.0) * 100.0:+.2f}% on the day.")
    out.update(ok=True, gap=gap, open=o, prev_close=pc, last=last, reads=reads, first_up=first_up)
    return out


def volume_buildup(now, symbols: Optional[List[str]] = None) -> dict:
    """Volume so far today vs the average of the previous days up to the same time of day (ten big Nifty stocks)."""
    now = pd.Timestamp(now)
    day = now.normalize()
    rows = []
    for sym in (symbols or HEAVY):
        try:
            df = FD.fetch(sym, "15m")
        except Exception:
            continue
        if df is None or len(df) < 60:
            continue
        today = df[df.index.normalize() == day]
        if len(today) == 0:
            continue
        cut = today.index[-1].time()
        cum_t = float(today["Volume"].sum())
        prev = df[df.index.normalize() < day]
        sums = []
        for d, g in prev.groupby(prev.index.normalize()):
            sub = g[[ts.time() <= cut for ts in g.index]]
            if len(sub) >= max(1, int(0.8 * len(today))):
                sums.append(float(sub["Volume"].sum()))
        sums = sums[-10:]
        if not sums or np.mean(sums) <= 0:
            continue
        pc = float(prev["Close"].iloc[-1]) if len(prev) else float("nan")
        rows.append({"Stock": sym, "Volume vs normal (x)": round(cum_t / float(np.mean(sums)), 2),
                     "Day %": round((float(today["Close"].iloc[-1]) / pc - 1.0) * 100.0, 2) if pc == pc else None})
    if not rows:
        return {"ok": False, "why": "No volume data yet for today."}
    df = pd.DataFrame(rows)
    med = float(df["Volume vs normal (x)"].median())
    up = int((df["Day %"].fillna(0) > 0).sum())
    text = ("heavy" if med >= 1.3 else "above normal" if med >= 1.1 else "normal" if med >= 0.8 else "light")
    return {"ok": True, "table": df, "median": med, "label": text, "advancers": up, "of": len(df)}


# --------------------------------------------------------------------------
# everything together
# --------------------------------------------------------------------------
def expectation(cues: dict, hist: dict, nws: dict) -> List[str]:
    """A cautious, plain-language summary. It describes the mood; it does not predict the day."""
    lines = []
    if cues.get("used"):
        lines.append(f"Global cues are **{cues['label'].lower()}** (score {cues['score']:+.0f} on a -100 to +100 scale).")
    if hist.get("ok") and hist.get("current") is not None:
        r = hist["table"].iloc[hist["current"]]
        lines.append(f"On {int(r['Days'])} past days like last night ({r['Last night'].lower()}), the Nifty opened higher "
                     f"{r['Nifty opened higher %']:.0f}% of the time (median gap {r['Median opening gap %']:+.2f}%) and closed above "
                     f"its open {r['Closed above its open %']:.0f}% of the time.")
    if nws.get("items"):
        lines.append(f"News tone: **{nws['label'].lower()}** ({nws['positive']} positive, {nws['negative']} negative of "
                     f"{len(nws['items'])} headlines - read by keywords only).")
    score = cues.get("score", 0.0) if cues.get("used") else 0.0
    if nws.get("items"):
        score += 8.0 * (nws["positive"] - nws["negative"])
    lean = "a firm start" if score >= 30 else "a soft start" if score <= -30 else "a flat / mixed start"
    lines.append(f"Putting these together the mood points to **{lean}**. This is a description of the mood, not a forecast - "
                 "the first 30 minutes are noisy, which is why new calls start at 9:30.")
    return lines


def build(now) -> dict:
    """Collect every section in parallel. A failing source only blanks its own section."""
    now = pd.Timestamp(now)
    ph = phase(now)
    jobs = {"cues": global_cues, "news": news}
    if ph["key"] in ("preopen", "preopen2", "open"):
        jobs["nse"] = lambda: nse_preopen("FO")
    if ph["key"] in ("open", "closed"):
        jobs["reaction"] = lambda: opening_reaction(now)
        jobs["volume"] = lambda: volume_buildup(now)
    out: Dict[str, object] = {"phase": ph, "errors": {}, "built_at": now}
    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {k: pool.submit(fn) for k, fn in jobs.items()}
        for k, f in futs.items():
            try:
                out[k] = f.result(timeout=60)
            except Exception as exc:
                out[k] = None
                out["errors"][k] = str(exc)[:140]
    cues = out.get("cues") or {"used": 0, "score": 0.0, "label": "No data", "table": pd.DataFrame(), "missing": []}
    us_now = None
    try:
        tab = cues["table"]
        row = tab[tab["Name"] == "S&P 500"]
        us_now = _f(row["Day %"].iloc[0]) if len(row) else None
    except Exception:
        pass
    try:
        out["history"] = history_reaction(us_now)
    except Exception as exc:
        out["history"] = {"ok": False, "why": str(exc)[:140]}
    out["summary"] = expectation(cues, out["history"], out.get("news") or {})
    return out
