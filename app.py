"""
TrendLens - personal market analysis + BTST scanner (Streamlit).

Run locally:  streamlit run app.py
Data: Yahoo Finance via yfinance (free, can be ~15 min delayed, no guarantees).
All the analysis maths lives in engine.py.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import engine as E

st.set_page_config(page_title="TrendLens", page_icon="📈", layout="wide", initial_sidebar_state="collapsed")

IST = timezone(timedelta(hours=5, minutes=30))

# Nifty 50 as per NSE Indices: list of Dec 2025 with BSE replacing Wipro from 30 Sep 2026.
# NSE reviews it every March / September - edit the list in Settings if it changes.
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
FRAME_SPECS = {"1d": ("3y", "1d"), "1wk": ("5y", "1wk"), "1h": ("6mo", "1h"), "15m": ("1mo", "15m")}
REFRESH_SECS = 120


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def to_yf(sym: str) -> str:
    s = sym.strip().upper()
    if s in INDEX_MAP:
        return INDEX_MAP[s]
    if s.startswith("^") or s.endswith(".NS") or s.endswith(".BO"):
        return s
    return s + ".NS"


def fmt(x, nd=2, prefix="", suffix=""):
    return f"{prefix}{x:,.{nd}f}{suffix}" if E.isnum(x) else "n/a"


def market_status():
    now = datetime.now(IST)
    minutes = now.hour * 60 + now.minute
    is_open = now.weekday() < 5 and (9 * 60 + 15) <= minutes <= (15 * 60 + 30)
    btst_window = now.weekday() < 5 and (15 * 60) <= minutes <= (15 * 60 + 25)
    return now, is_open, btst_window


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


@st.cache_data(ttl=100, show_spinner=False)
def load_frames(yf_sym: str):
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {tf: pool.submit(_history, yf_sym, p, i) for tf, (p, i) in FRAME_SPECS.items()}
        return {tf: f.result() for tf, f in futs.items()}


@st.cache_data(ttl=300, show_spinner=False)
def load_bench():
    return _history("^NSEI", "3y", "1d")


@st.cache_data(ttl=180, show_spinner=False)
def load_universe(symbols: tuple):
    tickers = [to_yf(s) for s in symbols]
    raw = None
    try:
        raw = yf.download(tickers, period="3y", interval="1d", group_by="ticker",
                          auto_adjust=False, threads=True, progress=False)
    except Exception:
        raw = None
    data, failed = {}, []
    for sym, t in zip(symbols, tickers):
        df = None
        try:
            if raw is not None and isinstance(raw.columns, pd.MultiIndex) and t in raw.columns.get_level_values(0):
                df = E.clean_ohlcv(raw[t])
        except Exception:
            df = None
        if df is None or len(df) < 120:
            df = _history(t, "3y", "1d")
        if len(df) >= 120:
            data[sym] = df
        else:
            failed.append(sym)
    return data, failed


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------
def plot_chart(df: pd.DataFrame, res: dict, tf: str):
    n = {"1d": 130, "1wk": 104, "1h": 160, "15m": 160}.get(tf, 130)
    d = df.tail(n)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                 name="Price", showlegend=False))
    lengths = res.get("ema_lengths")
    if lengths:
        for length, color in zip(lengths, ("#f5a623", "#4a90e2", "#9b59b6")):
            e = E.ema(df["Close"], length).reindex(d.index)
            fig.add_trace(go.Scatter(x=d.index, y=e, mode="lines", name=f"EMA{length}",
                                     line=dict(width=1.2, color=color)))
    for z in res["zones"]["zones"]:
        color = "rgba(46,160,67,0.18)" if z["kind"] == "demand" else "rgba(220,53,69,0.18)"
        fig.add_hrect(y0=z["low"], y1=z["high"], fillcolor=color, line_width=0)
    plan = res.get("plan")
    if plan:
        for label, key, color in (("Entry", "entry", "#888"), ("Stop", "stop", "#dc3545"),
                                  ("T1", "t1", "#2ea043"), ("T2", "t2", "#2ea043")):
            fig.add_hline(y=plan[key], line_dash="dot", line_color=color,
                          annotation_text=f"{label} {plan[key]:.2f}", annotation_position="top left")
    breaks = [dict(bounds=["sat", "mon"])]
    if tf in ("1h", "15m"):
        breaks.append(dict(bounds=[15.5, 9.25], pattern="hour"))
    fig.update_xaxes(rangebreaks=breaks)
    fig.update_layout(height=430, margin=dict(l=6, r=6, t=24, b=6), xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.04, x=0), dragmode=False)
    return fig


def plot_btst_chart(df: pd.DataFrame, snap: dict):
    d = df.tail(70)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                 name="Price", showlegend=False))
    for span, color in ((20, "#f5a623"), (50, "#4a90e2")):
        fig.add_trace(go.Scatter(x=d.index, y=E.ema(df["Close"], span).reindex(d.index), mode="lines",
                                 name=f"EMA{span}", line=dict(width=1.2, color=color)))
    for label, key, color in (("Stop", "stop", "#dc3545"), ("T1", "t1", "#2ea043"), ("T2", "t2", "#2ea043")):
        fig.add_hline(y=snap[key], line_dash="dot", line_color=color,
                      annotation_text=f"{label} {snap[key]:.2f}", annotation_position="top left")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(height=360, margin=dict(l=6, r=6, t=24, b=6), xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.04, x=0), dragmode=False)
    return fig


PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}


# --------------------------------------------------------------------------
# settings (shown on the page - easier to find on a phone than a sidebar)
# --------------------------------------------------------------------------
st.title("📈 TrendLens")
now, is_open, in_btst_window = market_status()
st.caption(f"IST {now:%a %d %b %H:%M} · Market {'OPEN' if is_open else 'CLOSED'} · "
           "Data: Yahoo Finance (free, can lag ~15 min) · Educational tool, not investment advice.")

with st.expander("⚙️ Settings", expanded=False):
    c1, c2 = st.columns(2)
    capital = c1.number_input("Capital (₹)", min_value=1000, value=100000, step=5000)
    risk_pct = c2.number_input("Risk per trade (% of capital)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    c3, c4 = st.columns(2)
    cost_pct = c3.number_input("Assumed round-trip cost (%)", min_value=0.0, max_value=2.0, value=0.25, step=0.05)
    threshold = c4.slider("BTST score threshold", min_value=50, max_value=90, value=70, step=5)
    auto_refresh = st.checkbox(f"Auto-refresh the page every {REFRESH_SECS}s", value=False)
    universe_txt = st.text_area("BTST universe (comma-separated NSE symbols)", value=", ".join(NIFTY50), height=110)

universe = []
for _s in universe_txt.replace("\n", ",").split(","):
    _s = _s.strip().upper()
    if _s and _s not in universe:
        universe.append(_s)

tab_a, tab_b, tab_c = st.tabs(["📊 Analyze", "🌙 BTST Scanner", "ℹ️ Guide"])


# --------------------------------------------------------------------------
# tab 1 - Analyze
# --------------------------------------------------------------------------
def render_analyze():
    c1, c2, c3 = st.columns([2, 2, 1])
    choice = c1.selectbox("Symbol", ["NIFTY 50", "BANK NIFTY"] + universe, index=0)
    custom = c2.text_input("…or type any NSE symbol", value="", placeholder="e.g. DMART")
    primary = c3.selectbox("Timeframe", ["1d", "1h", "15m"], index=0)
    sym = custom.strip() or choice
    yf_sym = to_yf(sym)

    with st.spinner(f"Loading live data for {sym}…"):
        frames = load_frames(yf_sym)
        bench = load_bench()
    if len(frames.get(primary, [])) == 0:
        st.error(f"No {primary} data received for {yf_sym}. Check the symbol (NSE code such as RELIANCE). "
                 "Yahoo may also be rate-limiting - wait a minute and tap Rerun.")
        return
    res = E.analyze(frames, primary, None if yf_sym == "^NSEI" else bench)
    if not res["ok"]:
        st.error(res["error"])
        return

    v = res["verdict"]
    box = st.success if v["stance"] == "BULLISH" else st.error if v["stance"] == "BEARISH" \
        else st.warning if v["stance"].startswith("LEAN") else st.info
    box(f"**{sym} · {v['stance']}**  \n{v['action']}")
    st.caption(f"Last candle: {res['asof']:%d %b %H:%M} ({primary}) · ATR {fmt(res['atr'])}")

    r1a, r1b = st.columns(2)
    r1a.metric("Price", fmt(res["price"]))
    r1b.metric("Market bias (-100..+100)", f"{res['bias']['score']:+.0f}")
    r1b.caption(res["bias"]["label"])
    r2a, r2b = st.columns(2)
    r2a.metric("Confluence confidence", f"{res['confidence']['score']:.0f}/100")
    r2a.caption(res["confidence"]["label"] + " · rule-based score, not a statistical probability")
    r2b.metric("Market phase", res["phase"]["phase"].split(" (")[0])
    r2b.caption(res["phase"]["sub"])
    r3a, r3b = st.columns(2)
    r3a.metric("Volatility regime", res["volatility"]["regime"])
    r3a.caption(f"ATR {fmt(res['volatility']['atr_pct'])}% of price")
    mtf = res["mtf"]
    r3b.metric("Timeframe alignment", f"{mtf['alignment_pct']:.0f}%" if E.isnum(mtf["alignment_pct"]) else "n/a")
    r3b.caption(mtf["label"])

    st.plotly_chart(plot_chart(frames[primary], res, primary), config=PLOT_CONFIG)

    plan = res["plan"]
    st.subheader("Trade plan")
    if plan is None:
        st.info("No actionable setup right now (stance is neutral / lean only, or confidence is low). "
                "Waiting is also a position.")
    else:
        scale = res["volatility"]["risk_scale"]
        size = E.position_size(capital, risk_pct, plan["entry"], plan["stop"], scale)
        side = "LONG" if plan["side"] == "long" else "SHORT"
        st.dataframe(pd.DataFrame([{
            "Side": side, "Entry": round(plan["entry"], 2), "Stop": round(plan["stop"], 2),
            "T1 (1.5R)": round(plan["t1"], 2), "T2 (2.5R)": round(plan["t2"], 2),
            "Risk %": round(plan["risk_pct"], 2), "Qty": size["qty"],
            "Capital used (₹)": round(size["value"]), "Max loss (₹)": round(size["risk_amount"]),
        }]), hide_index=True)
        st.caption(f"Quantity uses {risk_pct:.1f}% risk × volatility scale {scale:.1f}. {plan['invalidation']}")
        for extra in (plan["note"], plan["wait"]):
            if extra:
                st.write("• " + extra)
        if plan["side"] == "short":
            st.caption("Shorting in the cash segment is intraday only; overnight shorts need F&O.")

    st.subheader("Why this verdict")
    conf = res["confidence"]
    st.write(f"**Agreeing:** {', '.join(conf['agree']) or 'none'}")
    st.write(f"**Conflicting:** {', '.join(conf['conflict']) or 'none'}")
    if conf["penalties"]:
        st.write("**Reduced by:** " + "; ".join(conf["penalties"]))

    with st.expander("1 · Market bias intelligence"):
        st.write(res["bias"]["summary"])
        st.write(res["trend"]["stack"])
    with st.expander("2 · Confidence engine"):
        st.write(conf["summary"])
        st.caption("This counts how many independent signals agree. It is not a win-rate. "
                   "For real historical hit rates use the BTST Scanner's back-test columns.")
    with st.expander("3 · Strategic market verdict (bottom line)", expanded=True):
        st.write(v["summary"])
    with st.expander("4 · Institutional trend strength matrix (all timeframes)", expanded=True):
        if len(mtf["matrix"]):
            st.dataframe(mtf["matrix"], hide_index=True)
        else:
            st.write("Not enough data on any timeframe.")
    with st.expander("5 · Momentum expansion tracker (market pulse)"):
        st.write(res["momentum"]["summary"])
    with st.expander("6 · Market phase intelligence"):
        st.write(res["phase"]["summary"])
    with st.expander("7 · Volatility & risk regime"):
        vol = res["volatility"]
        st.write(vol["summary"])
        st.write(f"ATR percentile (1y): {fmt(vol['atr_percentile'], 0)} · Bollinger bandwidth percentile: "
                 f"{fmt(vol['bandwidth_percentile'], 0)} · 1.5 ATR stop distance: {fmt(vol['stop_distance_1_5atr'])}")
    with st.expander("8 · Market structure integrity"):
        s = res["structure"]
        st.write(f"**{s['status']}** · {s['summary']}")
        st.write(f"Last swing high {fmt(s['last_swing_high'])} · last swing low {fmt(s['last_swing_low'])}")
    with st.expander("9 · Supply / demand zone intelligence"):
        st.write(res["zones"]["summary"])
        st.caption("Zones = the base candle before a strong impulse move that price has not yet closed through. "
                   "A heuristic for where big orders may have been placed, not proof.")
    with st.expander("10 · Multi-timeframe alignment engine"):
        st.write(mtf["summary"])
    with st.expander("11 · Liquidity participation meter"):
        st.write(res["liquidity"]["summary"])
    with st.expander("12 · Strategic market context"):
        for line in res["context"]["lines"]:
            st.write("• " + line)


# --------------------------------------------------------------------------
# tab 2 - BTST scanner
# --------------------------------------------------------------------------
def render_btst():
    now_, is_open_, window = market_status()
    if window:
        st.success("✅ It is 3:00-3:25 PM IST - the best window to scan and place BTST orders.")
    elif is_open_:
        st.info("Market is open. BTST scores firm up near 3:00-3:25 PM IST because today's candle (and volume) is still forming.")
    else:
        st.info("Market is closed. Scores below use the last completed session; plan tomorrow's candidates here.")

    bench = load_bench()
    if len(bench) > E.MIN_BARS:
        nb = E.analyze({"1d": bench}, "1d")
        if nb["ok"]:
            b = nb["bias"]["score"]
            if b <= -25:
                st.warning(f"Nifty trend is bearish (bias {b:+.0f}). Overnight gap-down risk is higher - "
                           "consider fewer or smaller BTST trades.")
            elif b >= 25:
                st.caption(f"Nifty trend is supportive (bias {b:+.0f}).")
            else:
                st.caption(f"Nifty trend is neutral (bias {b:+.0f}).")

    c1, c2 = st.columns([1, 2])
    if c1.button("🔄 Scan now", type="primary"):
        load_universe.clear()
        with st.spinner(f"Downloading {len(universe)} stocks and scoring them… (about 20-60 seconds)"):
            data, failed = load_universe(tuple(universe))
        st.session_state["scan"] = {"data": data, "failed": failed, "time": datetime.now(IST)}
    scan = st.session_state.get("scan")
    if not scan:
        c2.caption("Tap **Scan now** to score every stock in your universe.")
        return
    c2.caption(f"Scanned at {scan['time']:%H:%M:%S} IST · {len(scan['data'])} stocks scored")
    if scan["failed"]:
        st.caption("No usable data (check the symbol on Yahoo): " + ", ".join(scan["failed"]))

    table = E.scan_btst(scan["data"], threshold, cost_pct)
    if len(table) == 0:
        st.warning("Nothing could be scored. Yahoo may be rate-limiting - wait a minute and scan again.")
        return
    table["Qty"] = [E.position_size(capital, risk_pct, p, s)["qty"] for p, s in zip(table["Price"], table["Stop"])]
    show_all = st.checkbox("Show all stocks (not only score ≥ threshold)", value=False)
    view = table if show_all else table[table["Score"] >= threshold]
    st.subheader(f"Candidates (score ≥ {threshold})" if not show_all else "All stocks")
    if len(view) == 0:
        st.info("No stock clears the threshold right now. That is a valid answer - no trade is a trade.")
    else:
        cols = ["Symbol", "Score", "Rating", "Price", "Day %", "RVOL", "RSI", "Stop", "T1", "T2", "R:R (T1)",
                "Qty", "Past signals", "Past win %", "Past avg % (net)", "Flags"]
        st.dataframe(view[cols].head(25), hide_index=True)
        st.caption("Past columns = how this same rule behaved on that stock over ~3 years "
                   "(buy at the close, sell at the next open, after your assumed costs). "
                   "Few past signals = low reliability. Qty uses your capital and risk settings.")

    pool = view if len(view) else table
    pick = st.selectbox("Inspect a stock", list(pool["Symbol"].head(25)))
    row = table[table["Symbol"] == pick].iloc[0]
    snap, bt = row["_snap"], row["_bt"]
    st.markdown(f"### {pick} · score {snap['score']:.0f} · {snap['rating']}")
    size = E.position_size(capital, risk_pct, snap["price"], snap["stop"])
    st.dataframe(pd.DataFrame([{
        "Buy near": round(snap["price"], 2), "Stop": round(snap["stop"], 2), "T1": round(snap["t1"], 2),
        "T2": round(snap["t2"], 2), "Risk %": round(snap["risk_pct"], 2), "Qty": size["qty"],
        "Capital used (₹)": round(size["value"]), "Max loss (₹)": round(size["risk_amount"]),
    }]), hide_index=True)
    st.caption("Exit plan: sell at T1/T2 or by about 10:30 AM next day; honour the stop. "
               "Stops can gap - a gap-down open can fill below your stop.")
    for fl in snap["flags"]:
        st.write("⚠️ " + fl)
    comp = pd.DataFrame({"Factor": list(E.BTST_WEIGHTS.keys()),
                         "Points": [snap["components"].get(k, 0.0) for k in E.BTST_WEIGHTS],
                         "Max": list(E.BTST_WEIGHTS.values())})
    st.dataframe(comp, hide_index=True)
    st.plotly_chart(plot_btst_chart(scan["data"][pick], snap), config=PLOT_CONFIG)
    if bt["n"]:
        st.write(f"**Back-test on {pick}** (score ≥ {threshold}, buy close → sell next open): "
                 f"{bt['n']} signals · win rate {bt['win_rate']:.0f}% (after costs {bt['win_rate_net']:.0f}%) · "
                 f"avg {bt['avg']:+.2f}% (after costs {bt['avg_net']:+.2f}%) · worst {bt['worst']:+.2f}% · "
                 f"best {bt['best']:+.2f}%.")
        st.caption(f"For comparison, buying every close: win rate {bt['base_win']:.0f}%, avg {bt['base_avg']:+.2f}% "
                   f"over {bt['base_n']} days. If the signal is not clearly better than that, it has no edge on this stock.")
    else:
        st.write(f"No past signals at threshold {threshold} for {pick} in the data loaded.")


# --------------------------------------------------------------------------
# tab 3 - guide
# --------------------------------------------------------------------------
def render_guide():
    st.markdown(
        """
**Daily routine (BTST)**
1. Around **3:00 PM IST** open the *BTST Scanner* tab and tap *Scan now*.
2. Read the Nifty trend line first. If Nifty is bearish, trade smaller or skip.
3. Pick from the top scores, check the **flags**, the **past win % / avg % (net)** and the reward/risk.
4. Buy near the close (3:15-3:25 PM) with the stop in the plan. Size using *Qty*.
5. Next morning sell at T1/T2, or exit by about 10:30 AM. Do not hold a failed trade hoping.

**What the BTST score looks at (100 points)**
Close strength 20 · volume surge 20 · 20-day breakout 20 · trend (EMA20/50) 15 · RSI zone 10 · ADX 10 · not overextended 5.

**The 12 analysis modules (Analyze tab)**
Bias · Confluence confidence · Verdict · Trend-strength matrix · Momentum expansion · Market phase ·
Volatility regime · Structure integrity · Supply/demand zones · Multi-timeframe alignment ·
Liquidity participation · Strategic context.

**Be careful with**
- *Confidence* is a count of agreeing signals, not a probability of winning.
- Yahoo data is free and can be delayed or briefly unavailable. Prices near the close may differ from your broker.
- Holidays, results days, news and global moves are not in the model.
- A back-test that looks good on few signals means little. Costs matter: a small edge can vanish after charges.
- Gaps can jump over your stop. Never risk money you cannot afford to lose.
"""
    )


with tab_a:
    render_analyze()
with tab_b:
    render_btst()
with tab_c:
    render_guide()

if auto_refresh:
    time.sleep(REFRESH_SECS)
    st.rerun()
