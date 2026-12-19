"""
Market Lens - back-test of the four-part strategy, and the daily Watchlist ranking.

BACK-TEST - it replays scorer.py candle by candle over past candles, as it would have run live:
  * at every candle only candles that had already CLOSED are used (volume baselines, patterns, the day's four S&R lines and the
    marks all use data up to that candle - a test proves a replay on a cut-off history gives identical trades),
  * a signal made at the close of candle i is entered at the OPEN of candle i+1 (a price that has already printed cannot be
    traded). If that open is already more than 0.3 ATR beyond the entry, or past the stop, the trade is SKIPPED and counted,
  * 80+ marks = a suggestion, 90+ marks = an execution. Both are replayed, so you can see "if I had taken every suggestion" and
    "if I had taken only the executions" (and the BTST version: signal at the 3:15 candle, exit by 10:30 next morning),
  * half the quantity is booked at Target 1, the stop for the rest moves to the entry, the rest exits at Target 2 / the entry /
    the 3:15 PM square-off. If one candle touches both the stop and a target the STOP is assumed first,
  * costs: round-trip charges and slippage are deducted (assumptions, not your broker's real numbers).
What it cannot know: news, circuit limits, real fills, real buyer / seller volume (that part is an estimate). Yahoo keeps only
~60 days of 15-minute candles, so samples are small - treat the result as a sanity check, never as proof or a promise.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

import daylevels as DL
import scorer as SC
import vp_engine as VP

BT_DEFAULTS = {
    "capital": 100000.0, "risk_pct": 1.0,
    "cost_pct": 0.06,          # round-trip brokerage + taxes, % of the entry value (assumption)
    "slip_pct": 0.02,          # adverse slippage per market fill, % (assumption)
    "square_off": "15:15",
    "btst_exit": "10:30",
    "warmup_sessions": 5,      # the first sessions only build history (no signals)
}
MIN_SAMPLE = 30


def _hm(text: str) -> int:
    h, m = str(text).split(":")[:2]
    return int(h) * 60 + int(m)


# --------------------------------------------------------------------------
# market-condition labels (from candles up to the signal candle only)
# --------------------------------------------------------------------------
def condition_arrays(A: dict) -> dict:
    c = pd.Series(A["c"])
    ema20, ema50 = c.ewm(span=20, adjust=False).mean().to_numpy(), c.ewm(span=50, adjust=False).mean().to_numpy()
    step = c.diff().abs()
    path = step.rolling(20, min_periods=10).sum().to_numpy()
    net = (c - c.shift(20)).abs().to_numpy()
    er = np.where(path > 0, net / path, 0.0)
    return {"ema20": ema20, "ema50": ema50, "er": np.nan_to_num(er)}


def conditions_at(A: dict, K: dict, i: int, side: str) -> dict:
    er, up = K["er"][i], K["ema20"][i] > K["ema50"][i] and A["c"][i] > K["ema50"][i]
    dn = K["ema20"][i] < K["ema50"][i] and A["c"][i] < K["ema50"][i]
    trend = "Trending up" if (er >= 0.3 and up) else "Trending down" if (er >= 0.3 and dn) else "Sideways"
    hist = A["atr"][max(0, i - 100):i]
    pct = float((hist < A["atr"][i]).mean()) if len(hist) >= 20 else 0.5
    vol = "High volatility" if pct > 0.7 else ("Low volatility" if pct < 0.3 else "Normal volatility")
    t = A["idx"][i]
    mins = t.hour * 60 + t.minute
    part = "Morning (before 11:30)" if mins < 690 else ("Midday (11:30-13:30)" if mins < 810 else "Afternoon (after 13:30)")
    if trend == "Sideways":
        align = "No clear trend"
    elif (trend == "Trending up") == (side == "long"):
        align = "With the trend"
    else:
        align = "Against the trend"
    return {"trend": trend, "volatility": vol, "session": part, "alignment": align}


# --------------------------------------------------------------------------
# following one trade
# --------------------------------------------------------------------------
def _fill_exit(price: float, side: str, slip: float, market: bool) -> float:
    if not market:
        return price
    return price * (1.0 - slip) if side == "long" else price * (1.0 + slip)


def _simulate(A: dict, side: str, j: int, entry_fill: float, stop: float, t1: float, t2: float, bt: dict) -> dict:
    """Intraday: follow one trade from candle j (its entry candle) to its end. Returns the exit pieces."""
    n = A["n"]
    long = side == "long"
    slip = bt["slip_pct"] / 100.0
    sq = _hm(bt["square_off"])
    day0 = A["day"][j]
    cur_stop, qty_left, t1_done = stop, 1.0, False
    parts: List[dict] = []

    def take(frac, price, why, k, market):
        parts.append({"frac": frac, "price": _fill_exit(price, side, slip, market), "why": why, "idx": k})

    for k in range(j, n):
        o, h, l = A["o"][k], A["h"][k], A["l"][k]
        t = A["idx"][k]
        if A["day"][k] != day0:
            take(qty_left, A["c"][k - 1], "end of day", k - 1, True)
            qty_left = 0.0
            break
        if t.hour * 60 + t.minute >= sq:
            take(qty_left, o, "3:15 PM square-off", k, True)
            qty_left = 0.0
            break
        if (l <= cur_stop) if long else (h >= cur_stop):
            gap = (o <= cur_stop) if long else (o >= cur_stop)
            take(qty_left, o if gap else cur_stop, "stop-loss" if not t1_done else "stop moved to entry", k, True)
            qty_left = 0.0
            break
        if not t1_done and ((h >= t1) if long else (l <= t1)):
            take(0.5, t1, "Target 1", k, False)
            qty_left -= 0.5
            t1_done = True
            cur_stop = entry_fill
        if t1_done and ((h >= t2) if long else (l <= t2)):
            take(qty_left, t2, "Target 2", k, False)
            qty_left = 0.0
            break
    if qty_left > 1e-9:
        k = n - 1
        take(qty_left, A["c"][k], "history ended", k, True)
    return {"parts": parts, "last_idx": max(p_["idx"] for p_ in parts)}


def _simulate_overnight(A: dict, side: str, i: int, entry_fill: float, stop: float, t1: float, t2: float, bt: dict) -> Optional[dict]:
    """BTST: bought at the close of candle i, followed through the next trading day's candles until the morning exit time."""
    n = A["n"]
    long = side == "long"
    slip = bt["slip_pct"] / 100.0
    cut = _hm(bt["btst_exit"])
    nxt = [k for k in range(i + 1, n) if A["day"][k] > A["day"][i]]
    if not nxt:
        return None
    d1 = A["day"][nxt[0]]
    cur_stop, qty_left, t1_done = stop, 1.0, False
    parts: List[dict] = []

    def take(frac, price, why, k, market):
        parts.append({"frac": frac, "price": _fill_exit(price, side, slip, market), "why": why, "idx": k})

    for k in nxt:
        if A["day"][k] != d1:
            break
        o, h, l = A["o"][k], A["h"][k], A["l"][k]
        t = A["idx"][k]
        if t.hour * 60 + t.minute >= cut:
            take(qty_left, o, "morning exit", k, True)
            qty_left = 0.0
            break
        if (l <= cur_stop) if long else (h >= cur_stop):
            gap = (o <= cur_stop) if long else (o >= cur_stop)
            take(qty_left, o if gap else cur_stop, "stop-loss" if not t1_done else "stop moved to entry", k, True)
            qty_left = 0.0
            break
        if not t1_done and ((h >= t1) if long else (l <= t1)):
            take(0.5, t1, "Target 1", k, False)
            qty_left -= 0.5
            t1_done = True
            cur_stop = entry_fill
        if t1_done and ((h >= t2) if long else (l <= t2)):
            take(qty_left, t2, "Target 2", k, False)
            qty_left = 0.0
            break
    if qty_left > 1e-9:
        k = [m for m in nxt if A["day"][m] == d1][-1]
        take(qty_left, A["c"][k], "morning exit", k, True)
    return {"parts": parts, "last_idx": max(p_["idx"] for p_ in parts)}


# --------------------------------------------------------------------------
# decisions at every eligible candle (computed once, replayed for every threshold)
# --------------------------------------------------------------------------
def _frame_for(df: pd.DataFrame, symbol: str, proxy: Optional[pd.DataFrame]):
    full, src = SC._frame_with_volume(df, proxy, symbol)
    return full, src


def decisions(full: pd.DataFrame, ctx: dict, daily: Optional[pd.DataFrame], tf: str, symbol: str, bt: dict) -> List[dict]:
    """Every candle where the strategy reached the suggestion level, with its marks and plan (uses only data up to that candle)."""
    A, P = ctx["A"], ctx["P"]
    is_index = SC._is_index(symbol)
    step = pd.Timedelta(minutes=SC.TF_MIN[tf])
    days = np.unique(A["day"])
    first_m, last_m = SC._hm(P["first_entry"]), SC._hm(P["last_entry"])
    out: List[dict] = []
    for dnum in days[int(bt["warmup_sessions"]):]:
        ii = np.where(A["day"] == dnum)[0]
        if not len(ii):
            continue
        day0 = A["idx"][ii[0]].normalize()
        end = day0 + pd.Timedelta(hours=15, minutes=30)
        dly = daily[daily.index < day0] if daily is not None and len(daily) else None
        sr = DL.day_sr(full[full.index < end], tf, dly, end, is_index, params=P)
        if not sr.get("ok"):
            continue
        for i in ii:
            be = A["idx"][i] + step
            m = be.hour * 60 + be.minute
            if m < first_m or m > last_m:
                continue
            lv = DL.as_flat(DL.levels_at(sr, be))
            dec = SC.decide_at(ctx, int(i), lv, True, quick=True)
            if dec["action"] in ("EXECUTE", "SUGGEST") and dec["best"] is not None:
                b = dec["best"]
                out.append({"i": int(i), "marks": b["total"], "side": b["side"], "plan": b["plan"],
                            "trigger": b["trigger"]["name"] if b["trigger"] else "four-part setup",
                            "parts": [p["pts"] for p in b["parts"]], "execute": dec["action"] == "EXECUTE"})
    return out


def _btst_decisions(full: pd.DataFrame, ctx: dict, daily: Optional[pd.DataFrame], tf: str, symbol: str, bt: dict) -> List[dict]:
    """The end-of-day check on the last candle of each day (needs the next day's candles to follow the trade)."""
    A, P = ctx["A"], ctx["P"]
    is_index = SC._is_index(symbol)
    step = pd.Timedelta(minutes=SC.TF_MIN[tf])
    days = np.unique(A["day"])
    out: List[dict] = []
    for dnum in days[int(bt["warmup_sessions"]):-1]:
        ii = np.where(A["day"] == dnum)[0]
        if not len(ii):
            continue
        i = int(ii[-1])
        be = A["idx"][i] + step
        if be.hour * 60 + be.minute < 15 * 60 + 10:                  # the day's last candles are missing
            continue
        day0 = A["idx"][ii[0]].normalize()
        end = day0 + pd.Timedelta(hours=15, minutes=30)
        dly = daily[daily.index < day0] if daily is not None and len(daily) else None
        sr = DL.day_sr(full[full.index < end], tf, dly, end, is_index, params=P)
        if not sr.get("ok"):
            continue
        lv = DL.as_flat(DL.levels_at(sr, be))
        dec = SC.decide_at(ctx, i, lv, True, quick=True)
        if dec["action"] not in ("EXECUTE", "SUGGEST") or dec["best"] is None:
            continue
        b = dec["best"]
        sgn = 1 if b["side"] == "long" else -1
        pl, why = SC._overnight(dict(b["plan"]), sgn, dly, P)
        if why:
            continue
        out.append({"i": i, "marks": b["total"], "side": b["side"], "plan": pl, "trigger": b["trigger"]["name"] if b["trigger"] else "four-part setup",
                    "parts": [p["pts"] for p in b["parts"]], "execute": dec["action"] == "EXECUTE"})
    return out


# --------------------------------------------------------------------------
# replay the decisions as trades
# --------------------------------------------------------------------------
def _trade(symbol: str, kind: str, d: dict, A: dict, K: dict, fill: float, qty: float, sim: dict, j: int, bt: dict, risk_amt: float) -> dict:
    side = d["side"]
    gross = 0.0
    for p_ in sim["parts"]:
        gross += (p_["price"] - fill if side == "long" else fill - p_["price"]) * qty * p_["frac"]
    cost = qty * fill * bt["cost_pct"] / 100.0
    net = gross - cost
    last = sim["last_idx"]
    pl = d["plan"]
    cond = conditions_at(A, K, d["i"], side)
    t = {"symbol": symbol, "kind": kind, "side": side, "signal": "BUY" if side == "long" else "SELL", "level": d["trigger"],
         "signal_time": A["idx"][d["i"]], "entry_time": A["idx"][j], "entry": fill, "stop": pl["stop"], "t1": pl["t1"], "t2": pl["t2"],
         "planned_rr": pl["rr1"], "qty": qty, "exit_time": A["idx"][last],
         "exits": ", ".join("%.0f%% %s @ %.2f" % (100 * p_["frac"], p_["why"], p_["price"]) for p_ in sim["parts"]),
         "exit_reason": sim["parts"][-1]["why"], "gross": gross, "cost": cost, "net": net, "r": net / risk_amt, "bars": last - j + 1,
         "risk_amt": risk_amt, "marks": d["marks"], "band": "90+ (executed)" if d["execute"] else "80-89 (suggestion)"}
    t.update(cond)
    return t


def replay(symbol: str, ctx: dict, decs: List[dict], threshold: float, bt: dict, overnight: bool = False) -> dict:
    """Walk the decisions in time order; one trade at a time per symbol (like the live rule: one running call per symbol)."""
    A, P = ctx["A"], ctx["P"]
    K = condition_arrays(A)
    n = A["n"]
    risk_amt = bt["capital"] * bt["risk_pct"] / 100.0
    slip = bt["slip_pct"] / 100.0
    trades, signals = [], []
    busy_until = -1
    for d in decs:
        if d["marks"] < threshold:
            continue
        i = d["i"]
        if i <= busy_until:
            continue
        pl, side = d["plan"], d["side"]
        sig = {"symbol": symbol, "idx": i, "marks": d["marks"], "side": side, "executed": False, "skip": ""}
        signals.append(sig)
        atr = A["atr"][i]
        if overnight:
            fill = A["c"][i] * (1.0 + slip) if side == "long" else A["c"][i] * (1.0 - slip)
            per_unit = abs(fill - pl["stop"])
            if per_unit <= 0 or (side == "long" and fill <= pl["stop"]) or (side == "short" and fill >= pl["stop"]):
                sig["skip"] = "no risk distance"
                continue
            qty = risk_amt / per_unit
            sim = _simulate_overnight(A, side, i, fill, pl["stop"], pl["t1"], pl["t2"], bt)
            if sim is None:
                sig["skip"] = "no next-day candles"
                continue
            t = _trade(symbol, "BTST", d, A, K, fill, qty, sim, i, bt, risk_amt)
            t["entry_time"] = A["idx"][i]
            trades.append(t)
            sig["executed"] = True
            busy_until = sim["last_idx"]
            continue
        j = i + 1
        if j >= n or A["day"][j] != A["day"][i]:
            sig["skip"] = "no later candle today"
            continue
        o_next = A["o"][j]
        fill = o_next * (1.0 + slip) if side == "long" else o_next * (1.0 - slip)
        chase = P["chase_atr"] * atr
        if (side == "long" and (fill > pl["entry"] + chase or fill <= pl["stop"])) or \
                (side == "short" and (fill < pl["entry"] - chase or fill >= pl["stop"])):
            sig["skip"] = "next candle opened too far from the entry (%.2f) - not chasing" % o_next
            continue
        per_unit = abs(fill - pl["stop"])
        if per_unit <= 0:
            sig["skip"] = "no risk distance"
            continue
        qty = risk_amt / per_unit
        sim = _simulate(A, side, j, fill, pl["stop"], pl["t1"], pl["t2"], bt)
        trades.append(_trade(symbol, "Intraday", d, A, K, fill, qty, sim, j, bt, risk_amt))
        sig["executed"] = True
        busy_until = max(sim["last_idx"], i)
    return {"trades": trades, "signals": signals}


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def _pf(wins: float, losses: float):
    if losses > 0:
        return wins / losses
    return None if wins <= 0 else float("inf")


def summarize(trades: List[dict], n_signals: int, capital: float) -> dict:
    out = {"signals": n_signals, "trades": len(trades), "skipped": n_signals - len(trades)}
    if not trades:
        out.update({"wins": 0, "losses": 0, "flat": 0, "win_rate": None, "net": 0.0, "gross": 0.0, "costs": 0.0, "avg_win": None,
                    "avg_loss": None, "profit_factor": None, "expectancy_r": None, "max_dd": 0.0, "max_dd_pct": 0.0, "rr_realized": None,
                    "planned_rr": None, "best": None, "worst": None, "avg_bars": None, "small_sample": True, "exit_reasons": {}})
        return out
    net = np.array([t["net"] for t in trades])
    rr = np.array([t["r"] for t in trades])
    wins, losses = net[net > 0], net[net < 0]
    order = sorted(trades, key=lambda t: (t["exit_time"], t["entry_time"]))
    cum = np.cumsum([t["net"] for t in order])
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    dd = float((peak - cum).max()) if len(cum) else 0.0
    reasons: Dict[str, int] = {}
    for t in trades:
        reasons[t["exit_reason"]] = reasons.get(t["exit_reason"], 0) + 1
    avg_w = float(wins.mean()) if len(wins) else None
    avg_l = float(losses.mean()) if len(losses) else None
    out.update({
        "wins": int(len(wins)), "losses": int(len(losses)), "flat": int(len(net) - len(wins) - len(losses)),
        "win_rate": float(len(wins) / len(net)), "net": float(net.sum()), "gross": float(sum(t["gross"] for t in trades)),
        "costs": float(sum(t["cost"] for t in trades)), "avg_win": avg_w, "avg_loss": avg_l,
        "profit_factor": _pf(float(wins.sum()), float(-losses.sum())), "expectancy_r": float(rr.mean()), "max_dd": dd,
        "max_dd_pct": (100.0 * dd / capital) if capital else 0.0,
        "rr_realized": (avg_w / abs(avg_l)) if (avg_w is not None and avg_l) else None,
        "planned_rr": float(np.mean([t["planned_rr"] for t in trades if t["planned_rr"]])) if any(t["planned_rr"] for t in trades) else None,
        "best": float(net.max()), "worst": float(net.min()), "avg_bars": float(np.mean([t["bars"] for t in trades])),
        "small_sample": len(trades) < MIN_SAMPLE, "exit_reasons": reasons})
    return out


def by_group(trades: List[dict], key: str) -> List[dict]:
    groups: Dict[str, List[dict]] = {}
    for t in trades:
        groups.setdefault(str(t[key]), []).append(t)
    rows = []
    for g, ts in sorted(groups.items()):
        net = np.array([t["net"] for t in ts])
        w, l = net[net > 0], net[net < 0]
        rows.append({"Group": g, "Trades": len(ts), "Win rate %": 100.0 * len(w) / len(ts), "Net P&L": float(net.sum()),
                     "Profit factor": _pf(float(w.sum()), float(-l.sum())), "Avg R": float(np.mean([t["r"] for t in ts]))})
    return rows


# --------------------------------------------------------------------------
# the whole run
# --------------------------------------------------------------------------
def run(hist: Dict[str, pd.DataFrame], tf: str = "15m", params: Optional[dict] = None, bt: Optional[dict] = None,
        proxies: Optional[Dict[str, pd.DataFrame]] = None, dailies: Optional[Dict[str, pd.DataFrame]] = None, now=None,
        include_btst: bool = True, progress: Optional[Callable[[int, int, str], None]] = None) -> dict:
    """hist: {symbol: candles}. Returns the three results (suggestions 80+, executions 90+, BTST), tables and the assumptions."""
    bt = dict(BT_DEFAULTS, **(bt or {}))
    P = SC.params_with(params)
    syms = list(hist.keys())
    notes: List[str] = []
    all_sug: List[dict] = []
    all_exe: List[dict] = []
    all_btst: List[dict] = []
    sig_sug = sig_exe = sig_btst = 0
    per: List[dict] = []
    coverage: Dict[str, tuple] = {}
    for k, sym in enumerate(syms):
        if progress:
            progress(k, len(syms), "Replaying %s" % sym)
        df = VP.prepare(hist[sym])
        if now is not None and len(df) and SC.bar_end(df.index[-1], tf) > pd.Timestamp(now):
            df = df.iloc[:-1]
        if len(df) < 200:
            notes.append("%s: only %d candles - too few to replay." % (sym, len(df)))
            continue
        px = (proxies or {}).get(sym)
        full, src = _frame_for(df, sym, px)
        daily = (dailies or {}).get(sym)
        ctx = SC.prepare(full, tf, P, vol_source=src)
        if not ctx["vol_ok"]:
            notes.append("%s has no volume data - the volume parts earn too little, so it can never reach %s marks." % (sym, SC._m(P["suggest"])))
        A = ctx["A"]
        coverage[sym] = (str(A["idx"][0]), str(A["idx"][-1]))
        try:
            decs = decisions(full, ctx, daily, tf, sym, bt)
        except Exception as exc:
            notes.append("%s: could not be replayed (%s)" % (sym, exc))
            continue
        rs = replay(sym, ctx, decs, P["suggest"], bt)
        re_ = replay(sym, ctx, decs, P["execute"], bt)
        all_sug += rs["trades"]
        all_exe += re_["trades"]
        sig_sug += len(rs["signals"])
        sig_exe += len(re_["signals"])
        nb = 0
        if include_btst:
            try:
                bd = _btst_decisions(full, ctx, daily, tf, sym, bt)
                rb = replay(sym, ctx, bd, P["suggest"], bt, overnight=True)
                all_btst += rb["trades"]
                sig_btst += len(rb["signals"])
                nb = len(rb["trades"])
            except Exception as exc:
                notes.append("%s BTST: %s" % (sym, exc))
        s = summarize(rs["trades"], len(rs["signals"]), bt["capital"])
        per.append({"Symbol": sym, "Volume": ("real" if ctx["vol_ok"] and not src else (src or "none")), "Candles": A["n"],
                    "80+ signals": len(rs["signals"]), "80+ trades": s["trades"], "90+ trades": len(re_["trades"]), "BTST trades": nb,
                    "Win rate %": (100 * s["win_rate"]) if s["win_rate"] is not None else None, "Net P&L (80+)": s["net"],
                    "Profit factor": s["profit_factor"]})
    if progress:
        progress(len(syms), len(syms), "Done")
    cap = bt["capital"]
    res = {
        "suggest": summarize(all_sug, sig_sug, cap), "execute": summarize(all_exe, sig_exe, cap), "btst": summarize(all_btst, sig_btst, cap),
        "trades": all_sug, "trades_exec": all_exe, "trades_btst": all_btst, "per_symbol": per, "notes": notes,
        "by_band": by_group(all_sug, "band"), "by_trend": by_group(all_sug, "trend"), "by_volatility": by_group(all_sug, "volatility"),
        "by_session": by_group(all_sug, "session"), "by_alignment": by_group(all_sug, "alignment"), "by_side": by_group(all_sug, "signal"),
        "by_pattern": by_group(all_sug, "level"), "coverage": coverage, "params": {"bt": bt, "tf": tf, "suggest": P["suggest"], "execute": P["execute"]},
        "assumptions": [
            "%s marks and above = a suggestion, %s and above = an execution. Both are replayed from the same candles." % (SC._m(P["suggest"]), SC._m(P["execute"])),
            "A signal made at the close of a candle is entered at the OPEN of the next candle; it is skipped if that open is already %.1f ATR beyond the entry or past the stop." % P["chase_atr"],
            "Half the quantity is booked at Target 1, the stop for the rest moves to the entry; the rest exits at Target 2, at the entry, or at the %s square-off." % bt["square_off"],
            "BTST: the signal is the last (3:15) candle of the day; the stop is at least half a daily range away; the exit is by %s next morning, or at the stop / targets." % bt["btst_exit"],
            "If one candle touches both the stop and a target, the stop is assumed to come first.",
            "Costs deducted: %.2f%% of the entry value per round trip + %.2f%% slippage on every market fill - assumptions, not your broker's charges." % (bt["cost_pct"], bt["slip_pct"]),
            "Each trade risks %.1f%% of Rs %s (sized from the stop distance; no cap for margin or lot size). P&L is on the stock / index itself, not an option premium." % (bt["risk_pct"], format(int(cap), ",")),
            "Only candles that had closed at each moment were used - there is a test for that. One trade at a time per symbol.",
            "Buyer / seller dominance is an ESTIMATE from candle data. Indices use a labelled index-ETF volume proxy when it could be downloaded.",
            "Yahoo keeps about 60 days of 15-minute candles, so the sample is small; the first %d sessions only build history." % bt["warmup_sessions"],
            "The marks are rule-based weights, not probabilities, and were not tuned on this data. Nothing here is a promise of future profit; paper-trade before real money."]}
    return res


# --------------------------------------------------------------------------
# Watchlist: which symbols are closest to the strategy today
# --------------------------------------------------------------------------
def missing_points(res: dict, top: int = 3) -> List[str]:
    """The rows of the best side that are still short of marks, biggest gap first (what the symbol still needs)."""
    rows = []
    for p in (res.get("parts") or []):
        for r in p["rows"]:
            gap = r["max"] - r["pts"]
            if gap >= 0.35 * r["max"]:
                rows.append((gap, "%s: %s (%s/%d)" % (p["name"], r["what"], SC._m(r["pts"]), r["max"])))
    rows.sort(key=lambda x: -x[0])
    return [t for _, t in rows[:top]]


def rank_watchlist(frames: Dict[str, Dict[str, pd.DataFrame]], now, tf: str = "15m", capital: float = 100000.0, risk_pct: float = 1.0,
                   params: Optional[dict] = None, top: int = 10, floor: float = 50.0) -> List[dict]:
    """
    frames: {symbol: {tf: candles, '1d': daily, '_proxy': ...}}. Every symbol is scored with the SAME four-part marks at the latest
    closed candle. The list is the symbols closest to a suggestion today (changes as the market moves and every day).
    """
    P = SC.params_with(params)
    rows = []
    for sym, raw in frames.items():
        try:
            rd = SC.readiness(sym, tf, raw, now, capital, risk_pct, params)
        except Exception:
            continue
        if rd["score"] is None:
            continue
        res = rd["res"]
        lv = rd.get("levels") or {}
        act = res["action"]
        if act in ("ENTER_NOW", "PLACE_LIMIT"):
            status = "EXECUTION LEVEL"
        elif act == "SUGGEST":
            status = "SUGGESTION LEVEL"
        elif rd["score"] >= P["suggest"] - 10:
            status = "ALMOST"
        else:
            status = "WATCH"
        rows.append({
            "symbol": sym, "marks": float(rd["score"]), "side": rd["side"], "side_text": "BUY" if rd["side"] == "long" else "SELL",
            "scores": rd["scores"], "status": status, "price": rd["price"], "needs": missing_points(res),
            "parts": [(p["name"], p["pts"], p["max"]) for p in (res.get("parts") or [])],
            "S1": lv.get("S1")["price"] if lv.get("S1") else None, "R1": lv.get("R1")["price"] if lv.get("R1") else None,
            "vol_source": rd.get("vol_source") or ("real volume" if res.get("parts") else ""), "when": rd.get("when", ""), "action": act,
            "reason": ("The four parts add up to %s marks on the %s side." % (SC._m(rd["score"]), "buy" if rd["side"] == "long" else "sell")),
        })
    rows = [r for r in rows if r["marks"] >= floor]
    rows.sort(key=lambda r: -r["marks"])
    return rows[:top]


LOADED = True        # last line - if it is missing, the file was cut off while copying
