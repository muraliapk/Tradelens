"""
Market Lens - big-player context for the Market tab. No Streamlit in here.

What is REAL and what is an ESTIMATE:
  * fii_dii()         the latest FII / DII buy, sell and net values that NSE publishes (usually the previous trading day, in
                      the evening). NSE often refuses cloud servers, so this can be empty - nothing is invented then.
  * time_profile()    an ESTIMATE of WHEN big players are usually active: the share of a day's volume that trades in each
                      30-minute window (10 Nifty heavyweights, last ~60 days) and the estimated buyer / seller lean of that
                      volume. It is market-wide volume behaviour, NOT FII / DII data - nobody publishes those trades live.
  * record_news()     keeps the major news of each day (news that touches a topic known to move the market).
Yahoo Finance has no FII / DII flow, no bid / ask and no trade-by-trade data.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import feed as FD
import preopen as PO
import vp_engine as VP

try:
    import requests
except Exception:                         # pragma: no cover
    requests = None

NSE_HOME = "https://www.nseindia.com"
NSE_FIIDII = "https://www.nseindia.com/api/fiidiiTradeReact"
KEEP_DAYS = 30
MAX_PER_DAY = 12


def _num(x) -> Optional[float]:
    try:
        v = float(str(x).replace(",", "").strip())
        return v if np.isfinite(v) else None
    except Exception:
        return None


def parse_fii_dii(data) -> List[dict]:
    """Rows from NSE's JSON: [{category, date, buyValue, sellValue, netValue}] (Rs crore)."""
    rows = []
    for d in data or []:
        if not isinstance(d, dict):
            continue
        buy, sell, net = _num(d.get("buyValue")), _num(d.get("sellValue")), _num(d.get("netValue"))
        if buy is None or sell is None:
            continue
        if net is None:
            net = buy - sell
        cat = str(d.get("category", "")).strip()
        rows.append({"category": cat, "who": "FII / FPI" if "FII" in cat.upper() or "FPI" in cat.upper() else "DII" if "DII" in cat.upper() else cat,
                     "date": str(d.get("date", "")).strip(), "buy": buy, "sell": sell, "net": net})
    return rows


def fii_dii() -> dict:
    """{'ok', 'rows', 'date', 'error'} - the latest figures NSE publishes. Best effort; never invented."""
    if requests is None:
        return {"ok": False, "rows": [], "error": "the requests library is not available"}
    try:
        s = requests.Session()
        s.headers.update({"User-Agent": PO.UA, "Accept": "application/json,text/plain,*/*", "Accept-Language": "en-US,en;q=0.9",
                          "Referer": NSE_HOME + "/"})
        s.get(NSE_HOME, timeout=6)
        r = s.get(NSE_FIIDII, timeout=7)
        r.raise_for_status()
        rows = parse_fii_dii(r.json())
    except Exception as exc:
        return {"ok": False, "rows": [], "error": str(exc)[:160]}
    if not rows:
        return {"ok": False, "rows": [], "error": "NSE returned no figures"}
    return {"ok": True, "rows": rows, "date": rows[0]["date"], "error": ""}


def flow_read(rows: List[dict]) -> List[str]:
    """Plain lines about the published figures (what happened, not a forecast)."""
    out = []
    by = {r["who"]: r for r in rows}
    for who in ("FII / FPI", "DII"):
        r = by.get(who)
        if r:
            out.append("%s were net %s of Rs %s crore (bought %s, sold %s)." % (
                who, "BUYERS" if r["net"] > 0 else "SELLERS" if r["net"] < 0 else "flat", format(abs(r["net"]), ",.0f"),
                format(r["buy"], ",.0f"), format(r["sell"], ",.0f")))
    f, d = by.get("FII / FPI"), by.get("DII")
    if f and d:
        if f["net"] < 0 < d["net"]:
            out.append("Foreign money sold while domestic institutions bought - domestic buying cushioned the fall.")
        elif f["net"] > 0 > d["net"]:
            out.append("Foreign money bought while domestic institutions sold.")
        elif f["net"] > 0 and d["net"] > 0:
            out.append("Both foreign and domestic institutions were net buyers - broad support.")
        elif f["net"] < 0 and d["net"] < 0:
            out.append("Both foreign and domestic institutions were net sellers - broad selling pressure.")
    return out


# --------------------------------------------------------------------------
# when are big players usually active? (ESTIMATE from volume by time of day)
# --------------------------------------------------------------------------
def slot_label(ts: pd.Timestamp, minutes: int = 30) -> str:
    m = (ts.hour * 60 + ts.minute - (9 * 60 + 15)) // minutes * minutes + 9 * 60 + 15
    a, b = m, m + minutes
    return "%02d:%02d-%02d:%02d" % (a // 60, a % 60, min(b, 15 * 60 + 30) // 60, min(b, 15 * 60 + 30) % 60)


def time_profile(hist: Dict[str, pd.DataFrame], minutes: int = 30) -> dict:
    """hist: {symbol: 15-minute candles}. Returns {'ok', 'table' (DataFrame), 'days', 'stocks', 'why'}."""
    parts = []
    used = []
    for sym, df in (hist or {}).items():
        if df is None or len(df) < 200:
            continue
        try:
            tbl = VP.candle_table(VP.prepare(df))
        except Exception:
            continue
        if not VP.arrays(tbl)["vol_ok"]:
            continue
        t = pd.DataFrame({"day": tbl.index.normalize(), "slot": [slot_label(x, minutes) for x in tbl.index], "v": tbl["v"].to_numpy(float),
                          "d": tbl["est_delta"].to_numpy(float), "r": np.sign(tbl["c"].to_numpy(float) - tbl["o"].to_numpy(float))})
        tot = t.groupby("day")["v"].transform("sum")
        t = t[tot > 0].copy()
        t["share"] = t["v"] / tot[tot > 0]
        g = t.groupby(["day", "slot"]).agg(v=("v", "sum"), d=("d", "sum"), share=("share", "sum")).reset_index()
        g["lean"] = np.where(g["v"] > 0, g["d"] / g["v"], 0.0)
        g["sym"] = sym
        parts.append(g)
        used.append(sym)
    if not parts:
        return {"ok": False, "table": None, "days": 0, "stocks": 0, "why": "No volume history could be downloaded."}
    al = pd.concat(parts)
    avg = al.groupby("slot")["share"].mean()
    thr = al.groupby("slot")["share"].transform("mean") * 1.3
    heavy = (al["share"] >= thr).groupby(al["slot"]).mean()
    lean = al.groupby("slot")["lean"].mean()
    tab = pd.DataFrame({"Window": avg.index, "Share of day's volume %": (avg.values * 100.0), "Heavy-volume days %": (heavy.reindex(avg.index).values * 100.0),
                        "Est. buyer lean %": (lean.reindex(avg.index).values * 100.0)}).sort_values("Window").reset_index(drop=True)
    return {"ok": True, "table": tab, "days": int(al["day"].nunique()), "stocks": len(used), "why": ""}


def timing_read(tab: Optional[pd.DataFrame]) -> List[str]:
    """Plain lines: when large orders most probably show up. An estimate - stated as one."""
    if tab is None or not len(tab):
        return []
    top = tab.sort_values("Share of day's volume %", ascending=False).head(3)
    out = []
    names = ", ".join("%s (%.0f%% of the day's volume)" % (r["Window"], r["Share of day's volume %"]) for _, r in top.iterrows())
    out.append("Most of a normal day's volume trades in: %s. Big players need that volume to get in or out without moving the price, "
               "so FII / DII-size entries and exits are most likely to show in these windows (an estimate)." % names)
    first, last = tab.iloc[0], tab.iloc[-1]
    out.append("Opening window %s: %.0f%% of the day's volume - orders built up overnight (global cues, news) are filled here. "
               "Closing window %s: %.0f%% - positions are squared up or carried, and index-linked funds trade at the close." % (
                   first["Window"], first["Share of day's volume %"], last["Window"], last["Share of day's volume %"]))
    lean = tab.loc[tab["Est. buyer lean %"].abs().idxmax()]
    out.append("The clearest buyer / seller lean (estimated from candle data) is in %s: %s %.0f%%." % (
        lean["Window"], "buyers" if lean["Est. buyer lean %"] > 0 else "sellers", abs(lean["Est. buyer lean %"])))
    return out


# --------------------------------------------------------------------------
# major news, recorded by date
# --------------------------------------------------------------------------
def major_items(items: List[dict]) -> List[dict]:
    """News that touches a topic known to move the market (it carries a rule-of-thumb hint) or has a strongly worded headline."""
    out = []
    for it in items or []:
        if it.get("hint") or abs(int(it.get("tone") or 0)) >= 1:
            out.append(it)
    return out


def record_news(log: Optional[dict], items: List[dict], now: pd.Timestamp) -> dict:
    """Add today's major news to the stored log {YYYY-MM-DD: [ {title, source, time, tone, hint, link} ]}; keep KEEP_DAYS days."""
    log = {k: list(v) for k, v in (log or {}).items()}
    day = "%s" % now.strftime("%Y-%m-%d")
    cur = log.get(day, [])
    seen = {x.get("title") for x in cur}
    for it in major_items(items):
        title = str(it.get("title") or "").strip()
        if not title or title in seen or len(cur) >= MAX_PER_DAY:
            continue
        seen.add(title)
        t = it.get("time")
        cur.append({"title": title, "source": str(it.get("source") or ""), "time": (pd.Timestamp(t).strftime("%Y-%m-%d %H:%M") if t is not None else ""),
                    "tone": int(it.get("tone") or 0), "hint": str(it.get("hint") or ""), "link": str(it.get("link") or ""),
                    "seen_at": now.strftime("%H:%M")})
    log[day] = cur
    keep = sorted(log.keys(), reverse=True)[:KEEP_DAYS]
    return {k: log[k] for k in keep}


LOADED = True        # last line - if it is missing, the file was cut off while copying
