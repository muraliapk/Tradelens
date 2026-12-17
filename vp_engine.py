"""
Market Lens - strategy engine, part 1: candle-based volume and price-based volume (volume profile).

Pure pandas / numpy. No network, no Streamlit. Works on any intraday OHLCV table.

What is REAL and what is an ESTIMATE
  * Real (taken straight from the candles): open, high, low, close, volume, candle body, wicks, relative volume.
  * ESTIMATE: who was buying and who was selling. Every trade has a buyer AND a seller, and Yahoo gives only the total
    volume of each candle - no bid / ask, no trade-by-trade "aggressor" data. So the buy / sell split here is a
    statistical guess (bulk-volume classification from the candle's price move and where it closed). Every number that
    comes from it is named "est." and must never be read as real order flow or real delta.
  * A green candle does NOT mean buyers won and a red candle does NOT mean sellers won: the estimate blends the size of
    the move, where the candle closed in its range, its wicks and its volume.
  * Indices (Nifty, Bank Nifty) have no volume on Yahoo. Then volume tools are switched off (price-only mode) unless a
    clearly labelled PROXY (an index ETF's volume) is attached with attach_proxy_volume().

Public API
    prepare(df)                          tidy OHLCV frame
    has_volume(df)                       True when most candles carry volume
    candle_table(df, params, volume_ok)  one row per candle: anatomy, relative volume, estimated pressure, plain-English read
    arrays(tbl)                          the same table as numpy arrays (fast path used by the other strategy modules)
    volume_profile_arr(A, a, b, ...)     volume by price over candles a..b: POC, value area, high / low volume nodes, est. buy / sell
    zone_stats(profile, lo, hi)          volume density and estimated buy share of one price zone
    attach_proxy_volume(df, proxy_df)    put an index ETF's volume on index candles (labelled PROXY)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

OHLCV = ["Open", "High", "Low", "Close", "Volume"]

DEFAULTS = {
    "atr_n": 14,
    "rvol_days": 20,          # relative volume = volume / average of the SAME time slot over this many earlier sessions
    "rvol_min_days": 3,
    "profile_sessions": 12,   # sessions of candles used for the price-volume distribution
    "bin_atr": 0.12,          # price-bin height in ATRs
    "value_area": 0.70,
    "hvn_pct": 65.0,          # a high-volume node must be above this percentile of the (smoothed) bin volumes
    "merge_atr": 0.5,         # nodes closer than this many ATRs are one node
    "wick_big": 0.55,         # wick share of the candle range that counts as a rejection wick
    "body_small": 0.35,
    "absorb_rvol": 1.5,       # high effort (volume) ...
    "absorb_rng_atr": 1.0,    # ... with little result (small range / body)
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _p(params: Optional[dict]) -> dict:
    out = dict(DEFAULTS)
    if params:
        out.update({k: v for k, v in params.items() if k in DEFAULTS})
    return out


def prepare(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """A tidy copy: float columns, sorted, no duplicate times, High/Low consistent with Open/Close, no timezone."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=OHLCV, dtype=float)
    out = df.copy()
    for c in OHLCV:
        if c not in out.columns:
            out[c] = 0.0 if c == "Volume" else np.nan
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out[OHLCV].dropna(subset=["Open", "High", "Low", "Close"]).copy()
    out["Volume"] = out["Volume"].fillna(0.0).clip(lower=0.0)
    out["High"] = out[["High", "Open", "Close"]].max(axis=1)
    out["Low"] = out[["Low", "Open", "Close"]].min(axis=1)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    return out


def has_volume(df: Optional[pd.DataFrame], min_share: float = 0.8) -> bool:
    return df is not None and len(df) > 0 and "Volume" in df and float((df["Volume"] > 0).mean()) > min_share


def atr_arr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    """Wilder ATR, causal (each value uses only candles up to itself)."""
    if len(c) == 0:
        return np.zeros(0)
    pc = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()


def attach_proxy_volume(df: pd.DataFrame, proxy: Optional[pd.DataFrame]):
    """Index candles + the volume of a stand-in (an index ETF) at the same times. Returns (frame, share of candles with
    volume). The result is a PROXY of market activity, not the index's own volume - callers must say so on screen."""
    out = prepare(df)
    if proxy is None or len(proxy) == 0 or len(out) == 0:
        return out, 0.0
    pv = prepare(proxy)["Volume"].reindex(out.index)
    out["Volume"] = pv.fillna(0.0).to_numpy()
    return out, float((out["Volume"] > 0).mean())


def _phi(z: np.ndarray) -> np.ndarray:
    """Logistic stand-in for the normal CDF (max error ~0.01) - enough for an estimate."""
    return 1.0 / (1.0 + np.exp(-1.702 * np.clip(z, -8, 8)))


# --------------------------------------------------------------------------
# candle-based volume: anatomy + relative volume + ESTIMATED pressure
# --------------------------------------------------------------------------
def candle_table(df: pd.DataFrame, params: Optional[dict] = None, volume_ok: Optional[bool] = None) -> pd.DataFrame:
    """
    One row per candle (nothing here looks at later candles):
      o h l c v          the candle itself
      body_pct           body as a share of the high-low range (0-1)
      up_wick, lo_wick   wick shares of the range (0-1)
      clv                close location: 0 = closed on the low, 1 = on the high
      atr, rng_atr       ATR(14) and the candle's range in ATRs
      rvol               volume / the average of the same time slot over earlier sessions (falls back to the last 20 candles)
      vol_ratio3         last 3 candles' volume / the 3 before (>1.2 expanding, <0.8 contracting)
      vol_state          expanding / contracting / steady
      buy_frac           ESTIMATED share of this candle's volume that was buyer-initiated (0-1)
      pressure           (buy_frac - 0.5) * 2  -> -1 .. +1, ESTIMATE
      est_buy, est_sell, est_delta, est_cum_delta   ESTIMATES in shares (cum_delta restarts each session)
      rej                +1 lower-wick rejection, -1 upper-wick rejection, 0 none
      absorb             +1 selling absorbed near a low, -1 buying absorbed near a high, 0 none
      read               one plain-English line about the candle
    """
    p = _p(params)
    d = prepare(df)
    n = len(d)
    cols = ["o", "h", "l", "c", "v", "body_pct", "up_wick", "lo_wick", "clv", "atr", "rng_atr", "rvol", "vol_ratio3",
            "vol_state", "buy_frac", "pressure", "est_buy", "est_sell", "est_delta", "est_cum_delta", "rej", "absorb", "read"]
    if n == 0:
        return pd.DataFrame(columns=cols)
    o, h, l, c, v = (d[k].to_numpy(float) for k in OHLCV)
    vol_ok = has_volume(d) if volume_ok is None else bool(volume_ok)
    rng = h - l
    safe = np.where(rng > 0, rng, np.nan)
    clv = np.nan_to_num((c - l) / safe, nan=0.5)
    body_pct = np.nan_to_num(np.abs(c - o) / safe, nan=0.0)
    up_wick = np.nan_to_num((h - np.maximum(o, c)) / safe, nan=0.0)
    lo_wick = np.nan_to_num((np.minimum(o, c) - l) / safe, nan=0.0)
    atr = atr_arr(h, l, c, p["atr_n"])
    atr_safe = np.where(atr > 0, atr, np.nan)
    rng_atr = np.nan_to_num(rng / atr_safe, nan=0.0)

    # relative volume (only EARLIER sessions are used for the baseline, so no look-ahead)
    if vol_ok:
        s = pd.Series(v, index=d.index)
        slot = np.asarray(d.index.strftime("%H:%M"))
        base_tod = s.groupby(slot).transform(
            lambda x: x.shift(1).rolling(p["rvol_days"], min_periods=p["rvol_min_days"]).mean())
        base_20 = s.shift(1).rolling(20, min_periods=5).mean()
        base = base_tod.where(base_tod > 0).fillna(base_20.where(base_20 > 0))
        rvol = (s / base).replace([np.inf, -np.inf], np.nan).to_numpy(float)
        m3 = s.rolling(3, min_periods=3).mean()
        prev3 = m3.shift(3)
        ratio3 = (m3 / prev3.where(prev3 > 0)).replace([np.inf, -np.inf], np.nan).to_numpy(float)
    else:
        rvol = np.full(n, np.nan)
        ratio3 = np.full(n, np.nan)
    vol_state = np.where(np.isnan(ratio3), "n/a", np.where(ratio3 > 1.2, "expanding", np.where(ratio3 < 0.8, "contracting", "steady")))

    # ESTIMATED buyer / seller split: how far the candle moved (in units of its usual move) blended with where it closed
    dp = c - o
    sig = pd.Series(dp).rolling(50, min_periods=10).std().to_numpy(float)
    sig = np.where(np.isfinite(sig) & (sig > 0), sig, np.where(atr > 0, 0.5 * atr, 1.0))
    buy_move = _phi(dp / sig)
    buy_frac = np.clip(0.4 * buy_move + 0.6 * clv, 0.0, 1.0)     # where it CLOSED matters more than its colour
    pressure = (buy_frac - 0.5) * 2.0
    vv = v if vol_ok else np.zeros(n)
    est_buy = vv * buy_frac
    est_sell = vv - est_buy
    est_delta = est_buy - est_sell
    day = np.asarray(d.index.normalize())
    cum = pd.Series(est_delta).groupby(day).cumsum().to_numpy(float)

    big, small = p["wick_big"], p["body_small"]
    rej = np.where((lo_wick >= big) & (clv >= 0.55) & (rng_atr >= 0.4), 1,
                   np.where((up_wick >= big) & (clv <= 0.45) & (rng_atr >= 0.4), -1, 0))
    rv_f = np.nan_to_num(rvol, nan=1.0)
    body_atr = np.nan_to_num(np.abs(c - o) / atr_safe, nan=0.0)
    effort = vol_ok & (rv_f >= p["absorb_rvol"]) & (rng_atr <= p["absorb_rng_atr"]) & (body_atr <= 0.5)
    absorb = np.where(effort & (clv >= 0.6), 1, np.where(effort & (clv <= 0.4), -1, 0))

    reads = []
    for i in range(n):
        reads.append(_read_text(vol_ok, o[i], c[i], rng_atr[i], body_pct[i], rvol[i], rej[i], absorb[i], pressure[i],
                                bool(effort[i])))
    out = pd.DataFrame({
        "o": o, "h": h, "l": l, "c": c, "v": v, "body_pct": body_pct, "up_wick": up_wick, "lo_wick": lo_wick, "clv": clv,
        "atr": atr, "rng_atr": rng_atr, "rvol": rvol, "vol_ratio3": ratio3, "vol_state": vol_state,
        "buy_frac": buy_frac, "pressure": pressure, "est_buy": est_buy, "est_sell": est_sell, "est_delta": est_delta,
        "est_cum_delta": cum, "rej": rej, "absorb": absorb, "read": reads}, index=d.index)
    out.attrs["volume_ok"] = vol_ok
    return out


def _read_text(vol_ok, o, c, rng_atr, body_pct, rvol, rej, absorb, pressure, effort) -> str:
    bull = c >= o
    if body_pct <= 0.12:
        shape = "Indecision candle"
    elif body_pct >= 0.6 and rng_atr >= 0.8:
        shape = "Wide bullish candle" if bull else "Wide bearish candle"
    elif rng_atr < 0.5:
        shape = "Small bullish candle" if bull else "Small bearish candle"
    else:
        shape = "Bullish candle" if bull else "Bearish candle"
    if not vol_ok:
        return shape + "; no volume data, so volume is not judged"
    if not math.isfinite(rvol):
        vtxt = "volume not comparable yet"
    elif rvol >= 1.8:
        vtxt = "very high volume (%.1fx normal)" % rvol
    elif rvol >= 1.3:
        vtxt = "high volume (%.1fx normal)" % rvol
    elif rvol < 0.7:
        vtxt = "low volume (%.1fx normal)" % rvol
    else:
        vtxt = "normal volume (%.1fx)" % rvol
    if absorb > 0:
        tail = "heavy effort but little progress near the low - selling looks absorbed by buyers (est.)"
    elif absorb < 0:
        tail = "heavy effort but little progress near the high - buying looks absorbed by sellers (est.)"
    elif effort:
        tail = "heavy effort, little result - a tug of war (est.)"
    elif rej > 0:
        tail = "long lower wick - lower prices were rejected"
    elif rej < 0:
        tail = "long upper wick - higher prices were rejected"
    elif pressure >= 0.35:
        tail = "buying pressure (est.)"
    elif pressure <= -0.35:
        tail = "selling pressure (est.)"
    else:
        tail = "no clear pressure either way (est.)"
    if math.isfinite(rvol) and rvol < 0.7 and body_pct >= 0.5:
        tail += "; a big move on thin volume has low conviction"
    return "%s, %s - %s" % (shape, vtxt, tail)


def arrays(tbl: pd.DataFrame) -> Dict[str, np.ndarray]:
    """The candle table as plain numpy arrays (the other strategy modules loop over these, which is much faster)."""
    idx = tbl.index
    A = {k: tbl[k].to_numpy(float) for k in ("o", "h", "l", "c", "v", "body_pct", "up_wick", "lo_wick", "clv", "atr",
                                              "rng_atr", "rvol", "buy_frac", "pressure", "est_delta", "est_cum_delta")}
    A["rej"] = tbl["rej"].to_numpy(int)
    A["absorb"] = tbl["absorb"].to_numpy(int)
    A["idx"] = idx
    A["day"] = (np.asarray(idx.year, dtype=np.int64) * 10000 + np.asarray(idx.month, dtype=np.int64) * 100
                + np.asarray(idx.day, dtype=np.int64)) if len(idx) else np.zeros(0, dtype=np.int64)     # yyyymmdd, sortable
    A["vol_ok"] = bool(tbl.attrs.get("volume_ok", False))
    A["n"] = len(tbl)
    return A


# --------------------------------------------------------------------------
# price-based volume: volume by price level
# --------------------------------------------------------------------------
def _empty_profile(vol_ok: bool) -> dict:
    return {"ok": False, "vol_ok": vol_ok, "edges": np.zeros(0), "mids": np.zeros(0), "total": np.zeros(0),
            "buy": np.zeros(0), "sell": np.zeros(0), "poc": float("nan"), "vah": float("nan"), "val": float("nan"),
            "hvn": [], "lvn": [], "bin": 0.0, "bars": 0, "median": 0.0}


def volume_profile_arr(A: Dict[str, np.ndarray], a: int, b: int, params: Optional[dict] = None,
                       vol_ok: Optional[bool] = None, atr_ref: Optional[float] = None) -> dict:
    """
    Volume by price over candles a..b (inclusive). Each candle's volume is spread over the prices it traded between its
    low and high, weighted toward its typical price (bell shape) - NOT evenly - because most of a candle's volume trades
    near where it closed. This is still an approximation (Yahoo has no trade-by-trade prices). The estimated buy / sell
    split of each candle is spread the same way, so every price bin gets an ESTIMATED buy and sell volume.
    Without volume data the profile counts each candle once ("time at price") and says so (vol_ok False).
    """
    p = _p(params)
    vol_ok = A.get("vol_ok", True) if vol_ok is None else bool(vol_ok)
    a, b = max(0, int(a)), min(int(b), A["n"] - 1)
    if b < a:
        return _empty_profile(vol_ok)
    h, l, c = A["h"][a:b + 1], A["l"][a:b + 1], A["c"][a:b + 1]
    v = A["v"][a:b + 1] if vol_ok else np.ones(b - a + 1)
    bf = A["buy_frac"][a:b + 1]
    lo, hi = float(l.min()), float(h.max())
    if not hi > lo:
        return _empty_profile(vol_ok)
    atr_ref = float(atr_ref if atr_ref else A["atr"][b])
    if not atr_ref > 0:
        atr_ref = (hi - lo) / 20.0
    bw = max(p["bin_atr"] * atr_ref, (hi - lo) / 160.0, 1e-9)
    nb = int(min(160, max(12, math.ceil((hi - lo) / bw))))
    edges = np.linspace(lo, hi, nb + 1)
    mids = (edges[:-1] + edges[1:]) / 2.0
    bw = float(edges[1] - edges[0])
    tot, buy = np.zeros(nb), np.zeros(nb)
    for j in range(len(h)):
        m = (mids >= l[j] - bw / 2.0) & (mids <= h[j] + bw / 2.0)
        if not m.any():
            m = np.zeros(nb, dtype=bool)
            m[int(np.clip(np.searchsorted(edges, c[j]) - 1, 0, nb - 1))] = True
        tp = (h[j] + l[j] + c[j]) / 3.0
        sg = max((h[j] - l[j]) * 0.35, bw)
        w = np.exp(-0.5 * ((mids[m] - tp) / sg) ** 2)
        s = float(w.sum())
        if s <= 0:
            continue
        w = w / s
        tot[m] += v[j] * w
        buy[m] += v[j] * bf[j] * w
    sell = tot - buy
    sm = np.convolve(tot, np.array([1.0, 2.0, 1.0]) / 4.0, mode="same")
    pos = sm[sm > 0]
    if len(pos) == 0:
        return _empty_profile(vol_ok)
    med = float(np.median(pos))
    poc_i = int(np.argmax(tot))
    total_vol = float(tot.sum())
    lo_i = hi_i = poc_i
    acc = float(tot[poc_i])
    while acc < p["value_area"] * total_vol and (lo_i > 0 or hi_i < nb - 1):
        up = tot[hi_i + 1] if hi_i < nb - 1 else -1.0
        dn = tot[lo_i - 1] if lo_i > 0 else -1.0
        if up >= dn:
            hi_i += 1
            acc += float(tot[hi_i])
        else:
            lo_i -= 1
            acc += float(tot[lo_i])
    thr = float(np.percentile(pos, p["hvn_pct"]))
    peaks: List[int] = []
    for k in range(nb):
        left = sm[k - 1] if k > 0 else -1.0
        right = sm[k + 1] if k < nb - 1 else -1.0
        if sm[k] > 0 and sm[k] >= left and sm[k] > right and sm[k] >= thr:
            peaks.append(k)
    merge_w = p["merge_atr"] * atr_ref
    merged: List[int] = []
    for k in peaks:
        if merged and (mids[k] - mids[merged[-1]]) < merge_w:
            if sm[k] > sm[merged[-1]]:
                merged[-1] = k
        else:
            merged.append(k)
    hvn = []
    max_half = max(1, int(round(0.6 * atr_ref / bw)))
    for k in merged:
        kl = kr = k
        while kl > 0 and sm[kl - 1] >= 0.6 * sm[k] and k - kl < max_half:
            kl -= 1
        while kr < nb - 1 and sm[kr + 1] >= 0.6 * sm[k] and kr - k < max_half:
            kr += 1
        hvn.append({"price": float(mids[k]), "lo": float(edges[kl]), "hi": float(edges[kr + 1]),
                    "vol": float(tot[kl:kr + 1].sum()), "rel": float(sm[k] / med) if med > 0 else 0.0})
    lvn = []
    for k in range(2, nb - 2):
        if sm[k] <= sm[k - 1] and sm[k] <= sm[k + 1] and sm[k] <= 0.5 * med and mids[k] > lo + 0.1 * (hi - lo) \
                and mids[k] < hi - 0.1 * (hi - lo):
            lvn.append(float(mids[k]))
    return {"ok": True, "vol_ok": vol_ok, "edges": edges, "mids": mids, "total": tot, "buy": buy, "sell": sell,
            "poc": float(mids[poc_i]), "vah": float(edges[hi_i + 1]), "val": float(edges[lo_i]), "hvn": hvn,
            "lvn": lvn[:8], "bin": bw, "bars": b - a + 1, "median": med, "a": a, "b": b}


def zone_stats(prof: dict, lo: float, hi: float) -> dict:
    """Volume density (1.0 = a typical busy price bin) and the ESTIMATED buy share of the volume inside [lo, hi]."""
    if not prof or not prof.get("ok"):
        return {"vol": 0.0, "density": 0.0, "buy_share": None, "sell_share": None, "share_of_total": 0.0}
    mids, tot = prof["mids"], prof["total"]
    m = (mids >= lo) & (mids <= hi)
    if not m.any():
        k = int(np.clip(np.searchsorted(prof["edges"], (lo + hi) / 2.0) - 1, 0, len(mids) - 1))
        m = np.zeros(len(mids), dtype=bool)
        m[k] = True
    vol = float(tot[m].sum())
    nz = tot[tot > 0]
    base = float(nz.mean()) if len(nz) else 0.0
    density = (vol / m.sum()) / base if base > 0 else 0.0
    share = float(prof["buy"][m].sum() / vol) if (vol > 0 and prof.get("vol_ok")) else None
    total = float(tot.sum())
    return {"vol": vol, "density": float(density), "buy_share": share, "sell_share": (1.0 - share) if share is not None else None,
            "share_of_total": vol / total if total > 0 else 0.0}


def session_start_index(A: Dict[str, np.ndarray], i: int, sessions: int) -> int:
    """First candle of the last `sessions` trading days ending at candle i."""
    if A["n"] == 0:
        return 0
    days = A["day"][: i + 1]
    uniq = np.unique(days)
    if len(uniq) <= sessions:
        return 0
    first_day = uniq[-sessions]
    return int(np.searchsorted(days, first_day, side="left"))


def profile_summary(prof: dict) -> List[dict]:
    """High-volume nodes as plain rows (for tables)."""
    rows = []
    if not prof or not prof.get("ok"):
        return rows
    for z in prof["hvn"]:
        st = zone_stats(prof, z["lo"], z["hi"])
        rows.append({"price": z["price"], "lo": z["lo"], "hi": z["hi"], "density": st["density"],
                     "buy_share_est": st["buy_share"]})
    return rows


LOADED = True        # last line - if it is missing, the file was cut off while copying
