"""
Market Lens - BTST: buy near today's close, sell tomorrow morning (and its mirror: buy a PUT when the close is weak).

What this module does
  * Looks at every symbol ONCE a day, in the last 15 minutes of the session (3:15 - 3:30 PM IST).
  * Reads the whole day: where it closed in its range, volume against its normal level (projected to a full day),
    volume-spread reading of the daily candle and of the last hour, trend, RSI, ADX, breakout / breakdown of the
    20-day range, room to the next support / resistance, the Nifty, the stock's own history of this rule.
  * Every check is a plain pass / warn / fail row. A call exists only if nothing fails and the score clears the bar.
  * The result is a plan that journal.py freezes (kind = "btst") and follows into the next morning.

The rules are NOT calibrated on real data. Nothing here is advice. Pure functions - no network, no state.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import advisor as AD
import daystate as DS
import engine as E
import levels as LV

NAN = float("nan")
WINDOW_START = (15, 15)          # nothing is issued before this
WINDOW_END = (15, 30)            # ... or at / after the close
EXIT_HM = (10, 30)               # the call is closed at this time next morning if neither stop nor target came first
SIZE_SCALE = 0.75                # overnight gaps can jump past a stop, so the quantity is smaller than for an intraday call
MAX_PER_DAY = 3
MIN_SCORE = 70.0
MAX_STOP_PCT = 3.5               # a stop wider than this (percent of price) is too much to carry overnight
MAX_ATR_PCT = 4.5                # a stock this jumpy is not a BTST candidate
MIN_RR_T1 = 0.8

# typical share of the day's volume that has traded by each minute of the session (U-shaped; rough)
_VOL_PROFILE_X = [9 * 60 + 15, 10 * 60 + 15, 11 * 60 + 15, 12 * 60 + 15, 13 * 60 + 15, 14 * 60 + 15, 15 * 60 + 15, 15 * 60 + 30]
_VOL_PROFILE_Y = [0.02, 0.25, 0.42, 0.55, 0.66, 0.78, 0.94, 1.0]

SHORT_WEIGHTS = {"Close weakness": 20, "Volume surge": 20, "Breakdown": 20, "Trend": 15, "RSI zone": 10, "ADX": 10,
                 "Not extended": 5}


def _num(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _at(now: pd.Timestamp, hm) -> pd.Timestamp:
    return now.normalize() + pd.Timedelta(hours=hm[0], minutes=hm[1])


def in_window(now) -> bool:
    now = pd.Timestamp(now)
    return now.weekday() < 5 and _at(now, WINDOW_START) <= now < _at(now, WINDOW_END)


def window_state(now) -> str:
    """BEFORE / OPEN / AFTER for a trading day, WEEKEND otherwise."""
    now = pd.Timestamp(now)
    if now.weekday() >= 5:
        return "WEEKEND"
    if now < _at(now, WINDOW_START):
        return "BEFORE"
    if now < _at(now, WINDOW_END):
        return "OPEN"
    return "AFTER"


def volume_done_fraction(now) -> float:
    """Roughly how much of a normal day's volume has traded by `now` (1.0 after the close)."""
    now = pd.Timestamp(now)
    m = now.hour * 60 + now.minute
    if now.weekday() >= 5 or m >= 15 * 60 + 30 or m < 9 * 60 + 15:
        return 1.0 if (m >= 15 * 60 + 30 or now.weekday() >= 5) else 0.02
    return float(np.interp(m, _VOL_PROFILE_X, _VOL_PROFILE_Y))


def next_trading_day(now) -> pd.Timestamp:
    d = pd.Timestamp(now).normalize() + pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d


# --------------------------------------------------------------------------
# the mirror image of engine.btst_components: a weak close (for the PUT side)
# --------------------------------------------------------------------------
def components_short(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = (df[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    a = E.atr(df, 14)
    e20, e50 = E.ema(c, 20), E.ema(c, 50)
    r = E.rsi(c, 14)
    ax, pdi, mdi = E.adx(df, 14)
    rng = (h - l).where((h - l) > 0)
    clv = ((c - l) / rng).fillna(0.5)
    out = pd.DataFrame(index=df.index)
    out["Close weakness"] = ((0.4 - clv) / 0.35).clip(0, 1) * 20.0
    if E.has_volume(df):
        rvol = v / v.rolling(20).mean().shift(1)
        down = (c < c.shift(1)).astype(float) * 0.5 + 0.5          # volume counts fully only on a down day
        out["Volume surge"] = ((rvol - 0.8) / 0.8).clip(0, 1) * 20.0 * down
    else:
        out["Volume surge"] = 10.0
    pl = l.rolling(20).min().shift(1)
    above = c - pl
    brk = np.where(c < pl, 20.0, np.where(above < 0.5 * a, 10.0 * (1.0 - above / (0.5 * a)), 0.0))
    out["Breakdown"] = pd.Series(brk, index=df.index)
    out["Trend"] = pd.Series(np.select([(c < e20) & (e20 < e50), (c < e20)], [15.0, 8.0], default=0.0), index=df.index)
    out["RSI zone"] = pd.Series(np.interp(r.fillna(50.0), [20, 28, 45, 55], [0, 10, 10, 0]), index=df.index)
    out["ADX"] = pd.Series(np.select([(ax >= 20) & (mdi > pdi), (ax >= 15) & (mdi > pdi)], [10.0, 5.0], default=0.0),
                           index=df.index)
    z = (e20 - c) / a
    out["Not extended"] = 5.0 * ((3.5 - z) / 1.5).clip(0, 1)
    return out.fillna(0.0)


def components(df: pd.DataFrame, side: str) -> pd.DataFrame:
    if side == "long":
        return E.btst_components(df)
    return components_short(df)


def weights(side: str) -> dict:
    return E.BTST_WEIGHTS if side == "long" else SHORT_WEIGHTS


def backtest(df: pd.DataFrame, side: str, threshold: float = MIN_SCORE, cost_pct: float = 0.25) -> dict:
    """How the same rule behaved on this symbol: enter at the close, leave at the next open (no look-ahead)."""
    if side == "long":
        return E.btst_backtest(df, threshold, cost_pct)
    empty = {"n": 0, "win_rate": NAN, "avg": NAN, "avg_net": NAN, "worst": NAN, "best": NAN}
    if df is None or len(df) < 120:
        return empty
    score = components_short(df).sum(axis=1)
    score.iloc[:E.BTST_WARMUP] = np.nan
    r = -(df["Open"].shift(-1) / df["Close"] - 1.0) * 100.0
    sel = r[(score >= threshold) & r.notna()]
    if not sel.size:
        return empty
    return {"n": int(sel.size), "win_rate": float((sel > 0).mean() * 100.0), "avg": float(sel.mean()),
            "avg_net": float(sel.mean() - cost_pct), "worst": float(sel.min()), "best": float(sel.max())}


# --------------------------------------------------------------------------
# the market (Nifty) - one reading shared by every symbol
# --------------------------------------------------------------------------
def market_view(nifty_1d: Optional[pd.DataFrame], now) -> dict:
    """Nifty's daily trend (completed days) and how it is doing today."""
    out = {"available": False, "chg": NAN, "bias": NAN, "label": "unknown", "note": "Nifty data not available."}
    if nifty_1d is None or len(nifty_1d) < 60:
        return out
    now = pd.Timestamp(now)
    chg = NAN
    last_day = pd.Timestamp(nifty_1d.index[-1]).normalize()
    if last_day == now.normalize() and len(nifty_1d) >= 2:
        chg = (float(nifty_1d["Close"].iloc[-1]) / float(nifty_1d["Close"].iloc[-2]) - 1.0) * 100.0
    done = nifty_1d[nifty_1d.index.normalize() < now.normalize()] if last_day == now.normalize() else nifty_1d
    bias = NAN
    try:
        eng = E.analyze({"1d": done}, "1d")
        if eng.get("ok"):
            bias = float(eng["bias"]["score"])
    except Exception:
        pass
    label = E.dir_label(bias).lower() if _num(bias) else "unknown"
    today = f", {chg:+.2f}% today" if _num(chg) else ""
    return {"available": _num(bias) or _num(chg), "chg": chg, "bias": bias, "label": label,
            "note": f"Nifty daily trend is {label} ({bias:+.0f}){today}." if _num(bias) else f"Nifty{today}."}


def _row(aspect, status, note, pts=None, mx=None):
    return {"aspect": aspect, "status": status, "note": note, "pts": pts, "max": mx}


# --------------------------------------------------------------------------
# one symbol, one side
# --------------------------------------------------------------------------
def analyze(symbol: str, side: str, d1: Optional[pd.DataFrame], m15: Optional[pd.DataFrame], market: dict, now,
            capital: float = 100000.0, risk_pct: float = 1.0, threshold: float = MIN_SCORE, cost_pct: float = 0.25,
            check_levels: bool = True) -> dict:
    """
    Full check of one symbol for one side ("long" = buy a CALL / the stock, "short" = buy a PUT).
    Returns {symbol, side, score, passed, blockers, warnings, rows, plan, snap}. `plan` exists only if everything passes.
    """
    now = pd.Timestamp(now)
    sym = symbol.upper()
    is_index = sym in ("NIFTY 50", "BANK NIFTY") or sym.startswith("^")
    long_ = side == "long"
    res = {"symbol": symbol, "side": side, "score": NAN, "passed": False, "blockers": [], "warnings": [], "rows": [],
           "plan": None, "snap": None, "price": NAN, "day_chg": NAN}
    rows, blockers, warns = res["rows"], res["blockers"], res["warnings"]

    def fail(aspect, note):
        rows.append(_row(aspect, "fail", note))
        blockers.append(note)

    def warn(aspect, note):
        rows.append(_row(aspect, "warn", note))
        warns.append(note)

    def ok(aspect, note):
        rows.append(_row(aspect, "pass", note))

    if d1 is None or len(d1) < 80:
        fail("Data", "Not enough daily history to score this symbol.")
        return res
    if pd.Timestamp(d1.index[-1]).normalize() != now.normalize():
        fail("Data", "Today's daily candle is not available yet (Yahoo can lag) - cannot read today's close.")
        return res

    comp_all = components(d1, side)
    last = comp_all.iloc[-1]
    score = float(last.sum())
    res["score"] = score
    px = float(d1["Close"].iloc[-1])
    prev = float(d1["Close"].iloc[-2])
    hi, lo = float(d1["High"].iloc[-1]), float(d1["Low"].iloc[-1])
    a = E.fnum(E.atr(d1).iloc[-1])
    if not _num(a) or a <= 0 or px <= 0:
        fail("Data", "Price data is flat or invalid.")
        return res
    day_chg = (px / prev - 1.0) * 100.0
    res.update(price=px, day_chg=day_chg)
    rsi = E.fnum(E.rsi(d1["Close"]).iloc[-1])
    ax, pdi, mdi = E.adx(d1)
    adx_now = E.fnum(ax.iloc[-1])
    e20 = float(E.ema(d1["Close"], 20).iloc[-1])
    rng = hi - lo
    clv = (px - lo) / rng if rng > 0 else 0.5
    stretch = (px - e20) / a if long_ else (e20 - px) / a

    # --- score -----------------------------------------------------------------------------------------------------
    w = weights(side)
    for k, mx in w.items():
        rows.append(_row(k, "pass" if last[k] >= 0.6 * mx else "warn" if last[k] >= 0.3 * mx else "fail",
                         {"Close strength": f"Closed at {clv * 100:.0f}% of today's range (100% = on the high).",
                          "Close weakness": f"Closed at {clv * 100:.0f}% of today's range (0% = on the low).",
                          "Volume surge": "Today's volume against its 20-day average (higher is stronger).",
                          "Breakout": "Closing above the 20-day high (or just under it).",
                          "Breakdown": "Closing below the 20-day low (or just above it).",
                          "Trend": f"Price {'above' if long_ else 'below'} the 20- and 50-day averages.",
                          "RSI zone": f"RSI {rsi:.0f}: momentum in the useful zone, not exhausted.",
                          "ADX": f"ADX {adx_now:.0f}: strength of the trend ({'+DI above -DI' if long_ else '-DI above +DI'} counts).",
                          "Not extended": f"{stretch:.1f} ATR {'above' if long_ else 'below'} the 20-day average."}.get(k, ""),
                         round(float(last[k]), 1), float(mx)))
    if score < threshold:
        fail("Score", f"Score {score:.0f}/100 is below the bar of {threshold:.0f}.")
    else:
        ok("Score", f"Score {score:.0f}/100 (bar {threshold:.0f}).")
    # --- volume ----------------------------------------------------------------------------------------------------
    rvol = NAN
    has_vol = E.has_volume(d1)
    if has_vol and not is_index:
        base = E.fnum(d1["Volume"].iloc[-21:-1].mean())
        if _num(base) and base > 0:
            rvol = float(d1["Volume"].iloc[-1]) / base / volume_done_fraction(now)
        if _num(rvol) and rvol >= 1.0:
            ok("Volume", f"Volume is {rvol:.1f}x its 20-day average (projected to a full day).")
        elif _num(rvol):
            fail("Volume", f"Volume is only {rvol:.1f}x its 20-day average - no real participation behind the move.")
        else:
            warn("Volume", "Volume average could not be worked out.")
        vs = DS.vsa(d1)
        if vs["available"]:
            aligned = vs["score"] if long_ else -vs["score"]
            if aligned <= -35:
                fail("Volume vs candle size (daily)", f"{vs['summary']} This goes against a {'buy' if long_ else 'sell'} idea.")
            else:
                ok("Volume vs candle size (daily)", vs["summary"])
    else:
        rows.append(_row("Volume", "warn", "An index has no volume on Yahoo - the volume checks are skipped (price and breadth carry the call)."))
    # --- the last hour ---------------------------------------------------------------------------------------------
    m15_done = None
    if m15 is not None and len(m15):
        m15_done = AD.completed({"15m": m15}, now).get("15m")
        if m15_done is not None:
            m15_done = m15_done[m15_done.index.normalize() == now.normalize()]
    if m15_done is None or len(m15_done) < 6:
        warn("Last hour", "Intraday candles are not available - the last-hour check is skipped.")
    else:
        stale_min = (now - AD.bar_end(pd.Timestamp(m15_done.index[-1]), "15m")).total_seconds() / 60.0
        if stale_min > 40:
            warn("Last hour", f"The latest 15-minute candle is {stale_min:.0f} minutes old (Yahoo lag) - last-hour check is weaker.")
        v15 = DS.vsa(pd.concat([m15[m15.index.normalize() < now.normalize()].tail(30), m15_done]))
        last_hr = m15_done.tail(4)
        drift = (float(last_hr["Close"].iloc[-1]) - float(last_hr["Open"].iloc[0])) / a
        drift_al = drift if long_ else -drift
        if drift_al <= -0.35:
            fail("Last hour", f"Price moved {abs(drift):.1f} ATR the wrong way in the last hour - the close is fading.")
        elif v15["available"] and (v15["score"] if long_ else -v15["score"]) <= -35:
            fail("Last hour", f"{v15['summary']} Against this idea.")
        else:
            ok("Last hour", (v15["summary"] if v15["available"] else "No volume reading for the last hour.") +
               f" Last hour {'+' if drift >= 0 else '-'}{abs(drift):.1f} ATR.")
    # --- where it closed -------------------------------------------------------------------------------------------
    if long_:
        (ok if clv >= 0.65 else fail)("Close position", f"Closed in the {'top' if clv >= 0.65 else 'middle/lower part'} of today's range ({clv * 100:.0f}%)." +
                                      ("" if clv >= 0.65 else " A BTST buy needs a close in the top third."))
    else:
        (ok if clv <= 0.35 else fail)("Close position", f"Closed in the {'bottom' if clv <= 0.35 else 'middle/upper part'} of today's range ({clv * 100:.0f}%)." +
                                      ("" if clv <= 0.35 else " A sell idea needs a close in the bottom third."))
    sg = 1.0 if long_ else -1.0
    if sg * day_chg < -0.5:
        fail("Against the day", f"The stock is {day_chg:+.1f}% today - the idea fights the day's direction.")
    # --- trend -----------------------------------------------------------------------------------------------------
    tr_key = "Trend"
    if last[tr_key] < 8:
        fail("Trend", f"Price is not {'above' if long_ else 'below'} its 20-day average - no trend in this direction.")
    # --- the market ------------------------------------------------------------------------------------------------
    if not is_index:
        if market.get("available"):
            mchg, mbias = market.get("chg", NAN), market.get("bias", NAN)
            against_today = _num(mchg) and sg * mchg < -0.5
            against_trend = _num(mbias) and sg * mbias < -25 and not (_num(mchg) and sg * mchg > 0.3)
            if against_today or against_trend:
                fail("Nifty", f"{market['note']} That is against a {'buy' if long_ else 'sell'} idea overnight.")
            else:
                ok("Nifty", market["note"])
        else:
            warn("Nifty", "Nifty data not available - the market check is skipped.")
    # --- risk ------------------------------------------------------------------------------------------------------
    # the stop sits just beyond today's extreme, but never closer than 0.6 ATR (noise) or further than 1.0 ATR (too much to carry overnight)
    if long_:
        stop = px - min(max(px - lo + 0.1 * a, 0.6 * a), 1.0 * a)
        t1, t2 = px + 0.8 * a, px + 1.5 * a
    else:
        stop = px + min(max(hi - px + 0.1 * a, 0.6 * a), 1.0 * a)
        t1, t2 = px - 0.8 * a, px - 1.5 * a
    risk = abs(px - stop)
    rr1, rr2 = abs(t1 - px) / risk, abs(t2 - px) / risk
    stop_pct, atr_pct = risk / px * 100.0, a / px * 100.0
    if stop_pct > MAX_STOP_PCT or atr_pct > MAX_ATR_PCT:
        fail("Risk size", f"Stop is {stop_pct:.1f}% away and a normal day moves {atr_pct:.1f}% - too wild to hold overnight.")
    else:
        ok("Risk size", f"Stop {stop_pct:.1f}% away; a normal day moves {atr_pct:.1f}%.")
    if rr1 < MIN_RR_T1 - 1e-6:
        fail("Reward : risk", f"Target 1 pays only {rr1:.1f}x the risk (need {MIN_RR_T1:.1f}x+).")
    elif rr1 < 1.0:
        warn("Reward : risk", f"Target 1 pays {rr1:.1f}x, Target 2 {rr2:.1f}x the risk - a thin payoff for an overnight hold; "
                              "the second target and the half-booking rule carry the trade.")
    else:
        ok("Reward : risk", f"Target 1 pays {rr1:.1f}x, Target 2 {rr2:.1f}x the risk.")
    # --- exhaustion ------------------------------------------------------------------------------------------------
    if long_ and _num(rsi) and rsi > 78:
        fail("Exhaustion", f"RSI {rsi:.0f} is overheated - the move is stretched.")
    elif (not long_) and _num(rsi) and rsi < 22:
        fail("Exhaustion", f"RSI {rsi:.0f} is deeply oversold - a bounce is likely.")
    elif abs(day_chg) > 6 and sg * day_chg > 0:
        fail("Exhaustion", f"Already {day_chg:+.1f}% today - chasing risk.")
    elif stretch > 3:
        fail("Exhaustion", f"Stretched {stretch:.1f} ATR from the 20-day average.")
    # --- own history -----------------------------------------------------------------------------------------------
    bt = backtest(d1, side, threshold, cost_pct)
    if bt["n"] >= 8 and _num(bt["avg_net"]) and bt["avg_net"] < 0:
        fail("Past behaviour", f"On this symbol the same rule lost {abs(bt['avg_net']):.2f}% per trade on average after costs ({bt['n']} signals).")
    elif bt["n"]:
        ok("Past behaviour", f"{bt['n']} past signals: win rate {bt['win_rate']:.0f}%, average {bt['avg_net']:+.2f}% after costs"
           + (" (few signals - low reliability)." if bt["n"] < 8 else "."))
    else:
        warn("Past behaviour", "No past signals on this symbol - nothing to compare with.")
    # --- room to the next level (the slowest check, so only when everything else passed) ---------------------------------
    nlv = None
    if check_levels and not blockers:
        try:
            nlv = LV.nearest_levels(d1, "1d", forming=True)
        except Exception:
            nlv = None
        if nlv and nlv.get("ok"):
            if long_:
                room, z = nlv.get("room_atr", NAN), nlv.get("next_resistance")
                what = "resistance"
            else:
                room, z = nlv.get("support_gap_atr", NAN), nlv.get("next_support")
                what = "support"
            if z is not None and _num(room):
                edge = z["low"] if long_ else z["high"]
                if room < 0.5:
                    fail("Room to move", f"A {what} zone at {edge:,.2f} is only {room:.1f} ATR away - Target 1 would stall there.")
                else:
                    ok("Room to move", f"Next {what} at {edge:,.2f}, {room:.1f} ATR away.")
            else:
                ok("Room to move", f"No strong {what} zone close by.")
        else:
            warn("Room to move", "Support / resistance could not be worked out - skipped.")
    # --- size ------------------------------------------------------------------------------------------------------
    size = E.position_size(capital, risk_pct, px, stop, SIZE_SCALE)
    if is_index and risk > 0:
        units = int((capital * risk_pct / 100.0 * SIZE_SCALE) // risk)
        size = {"qty": units, "risk_amount": units * risk, "value": units * px, "capped": False}
    if size["qty"] < 1:
        fail("Position size", "Capital / risk settings are too small for even 1 unit at this stop distance.")
    else:
        ok("Position size", f"Quantity {size['qty']} keeps the loss near Rs {size['risk_amount']:,.0f} "
                            f"(quantity is {int(SIZE_SCALE * 100)}% of an intraday call - overnight gaps can jump past a stop).")

    res["snap"] = {"score": score, "rsi": rsi, "adx": adx_now, "rvol": rvol, "atr": a, "clv": clv, "day_chg": day_chg,
                   "stop": stop, "t1": t1, "t2": t2, "rr_t1": rr1, "rr_t2": rr2, "bt": bt, "stop_pct": stop_pct}
    if blockers:
        return res

    # ---- the plan (same shape as advisor plans, so journal.py can freeze it) -------------------------------------------
    word = "buy" if long_ else "sell"
    tomorrow = next_trading_day(now)
    exp = _at(now, WINDOW_END)
    fno = AD.fno_plan(symbol, side, px, stop, t1, t2, "1d", capital, risk_pct)
    if long_:
        what = (f"BTST: buy {symbol} near {px:,.2f} before the close. " if not is_index else f"BTST: buy the {fno['contract']} option before the close. ")
    else:
        what = (f"Overnight SELL idea on {symbol}: buy the {fno['contract']} option before the close "
                "(a stock cannot be sold overnight in the cash segment - use the PUT). ")
    trig = (what + f"Exit by {EXIT_HM[0]}:{EXIT_HM[1]:02d} AM on {tomorrow:%a %d %b}, or earlier at the stop-loss / targets. "
            f"The levels are on the {'index' if is_index else 'stock'}, not on the premium.")
    rows_card = [_row(r["aspect"], r["status"], r["note"], r["pts"], r["max"]) for r in rows]
    plan = {
        "symbol": symbol, "tf": "15m", "side": side, "side_text": "BUY" if long_ else "SELL", "kind": "btst",
        "label": "BTST - " + ("buy near the close" if long_ else "weak close, PUT idea"), "entry_mode": "market",
        "entry": px, "stop": stop, "t1": t1, "t2": t2, "rr_t1": round(rr1, 2), "rr_t2": round(rr2, 2),
        "risk_per_share": round(risk, 2), "qty": int(size["qty"]), "risk_amount": round(float(size["risk_amount"]), 2),
        "capital_used": round(float(size["value"]), 2), "atr": round(float(a), 4), "score": round(score, 1),
        "grade": E.btst_rating(score), "issued_price": px, "anchor_time": _at(now, WINDOW_START), "expires_at": exp,
        "trigger_text": trig, "skip_beyond": None,
        "stop_reason": f"{'Below' if long_ else 'Above'} today's {'low' if long_ else 'high'}, between 0.6 and 1.0 ATR from the entry.",
        "t1_reason": "0.8 ATR move - a normal morning drift.", "t2_reason": "1.5 ATR move.",
        "zone_low": min(px, stop), "zone_high": max(px, stop), "scorecard": rows_card, "fno": fno,
        "is_index": is_index,
    }
    res.update(passed=True, plan=plan)
    return res


# --------------------------------------------------------------------------
# the whole universe
# --------------------------------------------------------------------------
def scan(symbols: List[str], get_1d, get_15m, nifty_1d: Optional[pd.DataFrame], now, capital: float = 100000.0,
         risk_pct: float = 1.0, threshold: float = MIN_SCORE, cost_pct: float = 0.25, max_calls: int = MAX_PER_DAY) -> dict:
    """
    get_1d(sym) / get_15m(sym) return candle frames. Both sides are checked for every symbol.
    Returns {market, results (every check), calls (best plans, at most max_calls), near (best misses), scanned, errors}.
    """
    now = pd.Timestamp(now)
    market = market_view(nifty_1d, now)
    results, errors = [], []
    for sym in symbols:
        try:
            d1 = get_1d(sym)
            m15 = None
        except Exception as exc:
            errors.append(f"{sym}: {exc}")
            continue
        if d1 is None or len(d1) < 80:
            errors.append(f"{sym}: no daily data")
            continue
        try:
            m15 = get_15m(sym)
        except Exception:
            m15 = None
        sides = ["long", "short"]
        pre = {s: float(components(d1, s).iloc[-1].sum()) for s in sides}
        for s in sides:
            if pre[s] < threshold - 25:                    # nowhere near: not worth the slower checks
                results.append({"symbol": sym, "side": s, "score": pre[s], "passed": False, "plan": None,
                                "blockers": [f"Score {pre[s]:.0f}/100 is far below the bar of {threshold:.0f}."],
                                "warnings": [], "rows": [], "snap": None, "price": NAN, "day_chg": NAN})
                continue
            try:
                results.append(analyze(sym, s, d1, m15, market, now, capital, risk_pct, threshold, cost_pct))
            except Exception as exc:
                errors.append(f"{sym} {s}: {exc}")
    passed = [r for r in results if r["passed"]]
    passed.sort(key=lambda r: r["score"], reverse=True)
    near = [r for r in results if not r["passed"] and r["blockers"] and _num(r["score"])]
    near.sort(key=lambda r: r["score"], reverse=True)
    return {"time": now, "market": market, "results": results, "calls": passed[:max_calls], "passed": len(passed),
            "near": near[:6], "scanned": len({r["symbol"] for r in results}), "errors": errors}


def near_summary(res: dict) -> dict:
    """A small, JSON-safe line about a near miss, for the 'why nothing today' list."""
    return {"symbol": res["symbol"], "side": res["side"], "score": round(float(res["score"]), 0),
            "why": (res["blockers"][0] if res["blockers"] else "")[:140]}
