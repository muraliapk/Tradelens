"""
Market Lens - strategy back-test.

It replays the new strategy candle by candle over past candles, exactly as it would have run live:
  * at every candle it only sees candles that had already CLOSED (levels, volume baselines, patterns and decisions all
    use data up to that candle - there is a test that proves a replay on a cut-off history gives identical results),
  * a BUY / SELL signal made at the close of candle i is entered at the OPEN of candle i+1 (you cannot trade a price that
    has already printed). If that open is already more than `chase_atr` ATR beyond the entry, or on the wrong side of
    the stop, the trade is SKIPPED and counted as such,
  * results use the same accounting as the rest of Market Lens: half the quantity is booked at Target 1, the stop for the
    rest moves to the entry, the rest exits at Target 2, back at the entry, on the strategy's own EXIT signal, or at the
    3:15 PM square-off. If one candle touches both the stop and a target, the STOP is assumed first.
  * costs: `cost_pct` (brokerage + taxes, round trip, % of the entry value) and `slip_pct` (adverse slippage per market
    fill, %) are deducted. They are assumptions, not your broker's real charges - change them in the tab.
What it cannot know: news, circuit limits, your real fills. It trades the stock / index itself (not option premiums),
sizes every trade to risk `risk_pct` of capital with no cap for margin, and Yahoo keeps only ~60 days of 15-minute
candles, so the sample is small. A small sample cannot prove an edge - treat results as a sanity check, not a promise.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

import strategy as ST
import vp_engine as VP

BT_DEFAULTS = {
    "capital": 100000.0, "risk_pct": 1.0,
    "cost_pct": 0.06,          # round-trip brokerage + taxes, % of the entry value (assumption)
    "slip_pct": 0.02,          # adverse slippage per market fill, % (assumption)
    "square_off": "15:15",
    "exit_on_signal": True,    # leave early when the strategy itself says EXIT
}
MIN_SAMPLE = 30


def _hm(text: str) -> int:
    h, m = str(text).split(":")[:2]
    return int(h) * 60 + int(m)


# --------------------------------------------------------------------------
# market-condition labels (all computed from candles up to the signal candle only)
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
    if er >= 0.3 and up:
        trend = "Trending up"
    elif er >= 0.3 and dn:
        trend = "Trending down"
    else:
        trend = "Sideways"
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
# one symbol
# --------------------------------------------------------------------------
def _fill_exit(price: float, side: str, slip: float, market: bool) -> float:
    if not market:
        return price
    return price * (1.0 - slip) if side == "long" else price * (1.0 + slip)


def _simulate(ctx: dict, side: str, j: int, entry_fill: float, stop: float, t1: float, t2: float, bt: dict) -> dict:
    """Follow one trade from candle j (its entry candle) until it ends. Returns the pieces of the exit."""
    A = ctx["A"]
    n = A["n"]
    long = side == "long"
    slip = bt["slip_pct"] / 100.0
    sq = _hm(bt["square_off"])
    day0 = A["day"][j]
    cur_stop, qty_left, t1_done = stop, 1.0, False
    parts: List[dict] = []                                  # {"frac", "price", "why", "idx"}
    position = "long" if long else "short"

    def take(frac, price, why, k, market):
        parts.append({"frac": frac, "price": _fill_exit(price, side, slip, market), "why": why, "idx": k})

    for k in range(j, n):
        o, h, l, c = A["o"][k], A["h"][k], A["l"][k], A["c"][k]
        t = A["idx"][k]
        if A["day"][k] != day0:                              # safety: never carry past the day
            take(qty_left, A["c"][k - 1], "end of day", k - 1, True)
            qty_left = 0.0
            break
        if t.hour * 60 + t.minute >= sq:
            take(qty_left, o, "3:15 PM square-off", k, True)
            qty_left = 0.0
            break
        stop_hit = (l <= cur_stop) if long else (h >= cur_stop)
        if stop_hit:
            gap = (o <= cur_stop) if long else (o >= cur_stop)
            px = o if gap else cur_stop
            take(qty_left, px, "stop-loss" if not t1_done else "stop moved to entry", k, True)
            qty_left = 0.0
            break
        if not t1_done and ((h >= t1) if long else (l <= t1)):
            take(0.5, t1, "Target 1", k, False)
            qty_left -= 0.5
            t1_done = True
            cur_stop = entry_fill
            if ((l <= cur_stop) if long else (h >= cur_stop)) and not ((h >= t2) if long else (l <= t2)):
                pass                                          # the stop at entry is checked from the next candle
        if t1_done and ((h >= t2) if long else (l <= t2)):
            take(qty_left, t2, "Target 2", k, False)
            qty_left = 0.0
            break
        if bt["exit_on_signal"] and k < n - 1 and A["day"][k + 1] == day0:
            d = ST.decide(ctx, k, position)
            if d["signal"] == "EXIT":
                nxt_o = A["o"][k + 1]
                take(qty_left, nxt_o, "strategy EXIT signal", k + 1, True)
                qty_left = 0.0
                break
    if qty_left > 1e-9:
        k = n - 1
        take(qty_left, A["c"][k], "history ended", k, True)
    return {"parts": parts, "last_idx": max(p_["idx"] for p_ in parts)}


def backtest_symbol(df: pd.DataFrame, symbol: str, tf: str = "15m", params: Optional[dict] = None, bt: Optional[dict] = None,
                    volume_ok: Optional[bool] = None, volume_source: str = "") -> dict:
    bt = dict(BT_DEFAULTS, **(bt or {}))
    ctx = ST.build_context(df, tf, params, volume_ok, volume_source)
    A, trk, P = ctx["A"], ctx["track"], ctx["params"]
    res = {"symbol": symbol, "signals": [], "trades": [], "skipped": [], "ctx_ok": trk["ok"], "why": trk.get("why", ""),
           "candles": A["n"], "volume": ("real" if ctx["vol_ok"] and not volume_source else (volume_source or "none")),
           "first": str(A["idx"][0]) if A["n"] else "", "last": str(A["idx"][-1]) if A["n"] else "",
           "level_changes": 0}
    if not trk["ok"]:
        return res
    res["level_changes"] = sum(1 for e in trk["events"] if e["kind"] in ("update", "retired", "fill"))
    K = condition_arrays(A)
    n = A["n"]
    risk_amt = bt["capital"] * bt["risk_pct"] / 100.0
    slip = bt["slip_pct"] / 100.0
    i = trk["start"]
    while i < n - 1:
        d = ST.decide(ctx, i, "none")
        if d["signal"] not in ("BUY", "SELL"):
            i += 1
            continue
        side = "long" if d["signal"] == "BUY" else "short"
        sig = {"symbol": symbol, "idx": i, "signal_time": d["signal_time"], "signal": d["signal"], "side": side,
               "level": d["level"]["name"] if d["level"] else "", "entry": d["entry"], "stop": d["stop"],
               "t1": d["targets"][0], "t2": d["targets"][1], "rr": d["rr"], "executed": False, "skip": ""}
        res["signals"].append(sig)
        j = i + 1
        if A["day"][j] != A["day"][i]:
            sig["skip"] = "no later candle today"
            i += 1
            continue
        o_next, atr = A["o"][j], A["atr"][i]
        fill = o_next * (1.0 + slip) if side == "long" else o_next * (1.0 - slip)
        chase = P["chase_atr"] * atr
        if (side == "long" and (fill > d["entry"] + chase or fill <= d["stop"])) or \
                (side == "short" and (fill < d["entry"] - chase or fill >= d["stop"])):
            sig["skip"] = "next candle opened too far from the entry (%.2f) - not chasing" % o_next
            i += 1
            continue
        per_unit = abs(fill - d["stop"])
        if per_unit <= 0:
            sig["skip"] = "no risk distance"
            i += 1
            continue
        qty = risk_amt / per_unit
        sim = _simulate(ctx, side, j, fill, d["stop"], d["targets"][0], d["targets"][1], bt)
        gross = 0.0
        for p_ in sim["parts"]:
            gross += (p_["price"] - fill if side == "long" else fill - p_["price"]) * qty * p_["frac"]
        cost = qty * fill * bt["cost_pct"] / 100.0
        net = gross - cost
        last = sim["last_idx"]
        cond = conditions_at(A, K, i, side)
        trade = {"symbol": symbol, "side": side, "signal": d["signal"], "level": sig["level"], "signal_time": d["signal_time"],
                 "entry_time": A["idx"][j], "entry": fill, "stop": d["stop"], "t1": d["targets"][0], "t2": d["targets"][1],
                 "planned_rr": d["rr"], "qty": qty, "exit_time": A["idx"][last], "exits": ", ".join(
                     "%.0f%% %s @ %.2f" % (100 * p_["frac"], p_["why"], p_["price"]) for p_ in sim["parts"]),
                 "exit_reason": sim["parts"][-1]["why"], "gross": gross, "cost": cost, "net": net, "r": net / risk_amt,
                 "bars": last - j + 1, "risk_amt": risk_amt}
        trade.update(cond)
        res["trades"].append(trade)
        sig["executed"] = True
        i = max(last, i) + 1
    res["skipped"] = [s for s in res["signals"] if not s["executed"]]
    return res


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
        out.update({"wins": 0, "losses": 0, "flat": 0, "win_rate": None, "net": 0.0, "gross": 0.0, "costs": 0.0,
                    "avg_win": None, "avg_loss": None, "profit_factor": None, "expectancy_r": None, "max_dd": 0.0,
                    "max_dd_pct": 0.0, "rr_realized": None, "planned_rr": None, "best": None, "worst": None,
                    "avg_bars": None, "small_sample": True, "exit_reasons": {}})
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
        "profit_factor": _pf(float(wins.sum()), float(-losses.sum())), "expectancy_r": float(rr.mean()),
        "max_dd": dd, "max_dd_pct": (100.0 * dd / capital) if capital else 0.0,
        "rr_realized": (avg_w / abs(avg_l)) if (avg_w is not None and avg_l) else None,
        "planned_rr": float(np.mean([t["planned_rr"] for t in trades if t["planned_rr"]])) if any(t["planned_rr"] for t in trades) else None,
        "best": float(net.max()), "worst": float(net.min()), "avg_bars": float(np.mean([t["bars"] for t in trades])),
        "small_sample": len(trades) < MIN_SAMPLE, "exit_reasons": reasons})
    return out


def by_group(trades: List[dict], key: str) -> List[dict]:
    rows = []
    groups: Dict[str, List[dict]] = {}
    for t in trades:
        groups.setdefault(str(t[key]), []).append(t)
    for g, ts in sorted(groups.items()):
        net = np.array([t["net"] for t in ts])
        w, l = net[net > 0], net[net < 0]
        rows.append({"Group": g, "Trades": len(ts), "Win rate %": 100.0 * len(w) / len(ts), "Net P&L": float(net.sum()),
                     "Profit factor": _pf(float(w.sum()), float(-l.sum())), "Avg R": float(np.mean([t["r"] for t in ts]))})
    return rows


def run(hist: Dict[str, pd.DataFrame], tf: str = "15m", params: Optional[dict] = None, bt: Optional[dict] = None,
        proxies: Optional[Dict[str, pd.DataFrame]] = None, now=None, volume_alias: Optional[Dict[str, str]] = None,
        progress: Optional[Callable[[int, int, str], None]] = None) -> dict:
    """hist: {symbol: candles}. proxies: {symbol: candles of a stand-in (index ETF)} for symbols without volume.
    Returns trades, signals, summary, group tables, per-symbol table and the plain-English assumptions."""
    bt = dict(BT_DEFAULTS, **(bt or {}))
    P = ST.merged_params(params)
    per, trades, signals, notes = [], [], [], []
    syms = list(hist.keys())
    for k, sym in enumerate(syms):
        if progress:
            progress(k, len(syms), "Replaying %s" % sym)
        df = VP.prepare(hist[sym])
        if now is not None and len(df) and ST.bar_end(df.index[-1], tf) > pd.Timestamp(now):
            df = df.iloc[:-1]
        src = ""
        if not VP.has_volume(df) and proxies and sym in proxies:
            df, share = VP.attach_proxy_volume(df, proxies[sym])
            src = "PROXY (%s volume)" % (volume_alias or {}).get(sym, "index ETF")
            if share < 0.5:
                notes.append("%s: the proxy volume covered only %.0f%% of candles, so volume is treated as unavailable." % (sym, 100 * share))
                src = ""
        r = backtest_symbol(df, sym, tf, params, bt, None, src)
        per.append(r)
        trades += r["trades"]
        signals += r["signals"]
        if not r["ctx_ok"]:
            notes.append("%s: %s" % (sym, r["why"]))
        elif r["volume"] == "none" and P["require_volume"]:
            notes.append("%s has no volume data, so the strategy gives no signals for it (price-only mode is off)." % sym)
    if progress:
        progress(len(syms), len(syms), "Done")
    summ = summarize(trades, len(signals), bt["capital"])
    sym_rows = []
    for r in per:
        s = summarize(r["trades"], len(r["signals"]), bt["capital"])
        sym_rows.append({"Symbol": r["symbol"], "Volume": r["volume"], "Candles": r["candles"], "Signals": s["signals"],
                         "Trades": s["trades"], "Win rate %": (100 * s["win_rate"]) if s["win_rate"] is not None else None,
                         "Net P&L": s["net"], "Profit factor": s["profit_factor"], "Level changes": r["level_changes"]})
    assumptions = [
        "A signal made at the close of a candle is entered at the OPEN of the next candle; it is skipped if that open is already %.1f ATR beyond the entry." % P["chase_atr"],
        "Half the quantity is booked at Target 1, the stop for the rest moves to the entry; the rest exits at Target 2, at the entry, on the strategy's EXIT signal, or at the %s square-off." % bt["square_off"],
        "If one candle touches both the stop and a target, the stop is assumed to come first.",
        "Costs deducted: %.2f%% of the entry value per round trip + %.2f%% slippage on every market fill. These are assumptions - not your broker's real charges." % (bt["cost_pct"], bt["slip_pct"]),
        "Each trade risks %.1f%% of Rs %s (position sized from the stop distance; no cap for margin or lot size). P&L is on the stock / index itself, not an option premium." % (bt["risk_pct"], format(int(bt["capital"]), ",")),
        "Only candles that had closed at each moment were used (levels, volume baselines, patterns and decisions); there is a test for that.",
        "Buy / sell dominance in the volume parts is an ESTIMATE from candle data - real order-flow data is not available.",
        "Yahoo keeps about 60 days of 15-minute candles, so the sample is small; the first 5 sessions are used to build the first levels and give no signals.",
        "Nothing here is a promise of future profit. Results from a short, single period can be luck; paper-trade before using real money."]
    return {"trades": trades, "signals": signals, "summary": summ, "per_symbol": sym_rows, "notes": notes, "assumptions": assumptions,
            "by_trend": by_group(trades, "trend"), "by_volatility": by_group(trades, "volatility"),
            "by_session": by_group(trades, "session"), "by_alignment": by_group(trades, "alignment"),
            "by_side": by_group(trades, "signal"), "by_level": by_group(trades, "level"), "params": {"bt": bt, "tf": tf},
            "coverage": {r["symbol"]: (r["first"], r["last"]) for r in per}}


LOADED = True        # last line - if it is missing, the file was cut off while copying
