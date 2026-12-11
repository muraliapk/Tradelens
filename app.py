"""
TrendLens - personal market analysis + BTST scanner (Streamlit).
Upgraded with Clustered S/R, Volume Price Action, Smart Entry/SL & Dashboard UI.

Run locally:  streamlit run app.py
Data: Yahoo Finance via yfinance (free, can be ~15 min delayed, no guarantees).
All the analysis maths lives in engine.py.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

import engine as E

st.set_page_config(page_title="TrendLens", page_icon="ðŸ“ˆ", layout="wide", initial_sidebar_state="collapsed")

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
# charts (with S/R lines + Volume subplot)
# --------------------------------------------------------------------------
def plot_chart(df: pd.DataFrame, res: dict, tf: str):
    n = {"1d": 130, "1wk": 104, "1h": 160, "15m": 160}.get(tf, 130)
    d = df.tail(n)

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.03, row_heights=[0.74, 0.26]
    )

    # Row 1: Candlesticks + EMAs
    fig.add_trace(go.Candlestick(
        x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
        name="Price", showlegend=False
    ), row=1, col=1)

    lengths = res.get("ema_lengths")
    if lengths:
        for length, color in zip(lengths, ("#f5a623", "#4a90e2", "#9b59b6")):
            e = E.ema(df["Close"], length).reindex(d.index)
            fig.add_trace(go.Scatter(
                x=d.index, y=e, mode="lines", name=f"EMA{length}",
                line=dict(width=1.2, color=color)
            ), row=1, col=1)

    # Support & Resistance Horizontal Lines
    sr = res.get("sr", {})
    for idx, s in enumerate(sr.get("supports", [])[:2], 1):
        fig.add_hline(
            y=s["level"], line_dash="dash", line_color="#2ea043", line_width=1.3,
            annotation_text=f"S{idx} {s['level']:.2f} ({s['touches']}x)",
            annotation_position="bottom left", row=1, col=1
        )
    for idx, r in enumerate(sr.get("resistances", [])[:2], 1):
        fig.add_hline(
            y=r["level"], line_dash="dash", line_color="#dc3545", line_width=1.3,
            annotation_text=f"R{idx} {r['level']:.2f} ({r['touches']}x)",
            annotation_position="top left", row=1, col=1
        )

    # Smart Entry / Stop / Targets
    sp = res.get("smart_plan")
    if sp:
        for label, key, color in (
            ("Entry", "entry", "#1f77b4"), ("SL", "stop", "#ff4b4b"),
            ("T1", "t1", "#00c853"), ("T2", "t2", "#009624")
        ):
            fig.add_hline(
                y=sp[key], line_dash="dot", line_color=color, line_width=1.2,
                annotation_text=f"{label} {sp[key]:.2f}",
                annotation_position="top right", row=1, col=1
            )

    # Row 2: Volume + 20 MA
    vol_colors = ["#2ea043" if c >= o else "#dc3545" for o, c in zip(d["Open"], d["Close"])]
    fig.add_trace(go.Bar(
        x=d.index, y=d["Volume"], marker_color=vol_colors, name="Volume", showlegend=False
    ), row=2, col=1)
    vma = df["Volume"].rolling(20).mean().reindex(d.index)
    fig.add_trace(go.Scatter(
        x=d.index, y=vma, mode="lines", name="Vol MA20",
        line=dict(width=1.2, color="#f5a623")
    ), row=2, col=1)

    breaks = [dict(bounds=["sat", "mon"])]
    if tf in ("1h", "15m"):
        breaks.append(dict(bounds=[15.5, 9.25], pattern="hour"))
    fig.update_xaxes(rangebreaks=breaks)
    fig.update_layout(
        height=540, margin=dict(l=6, r=6, t=28, b=6),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.04, x=0), dragmode=False
    )
    return fig


def plot_btst_chart(df: pd.DataFrame, snap: dict):
    d = df.tail(70)
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.03, row_heights=[0.74, 0.26]
    )

    fig.add_trace(go.Candlestick(
        x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
        name="Price", showlegend=False
    ), row=1, col=1)

    for span, color in ((20, "#f5a623"), (50, "#4a90e2")):
        fig.add_trace(go.Scatter(
            x=d.index, y=E.ema(df["Close"], span).reindex(d.index), mode="lines",
            name=f"EMA{span}", line=dict(width=1.2, color=color)
        ), row=1, col=1)

    sr = snap.get("sr", {})
    if sr.get("s1"):
        s1 = sr["s1"]
        fig.add_hline(
            y=s1["level"], line_dash="dash", line_color="#2ea043", line_width=1.3,
            annotation_text=f"S1 {s1['level']:.2f}", annotation_position="bottom left", row=1, col=1
        )
    if sr.get("r1"):
        r1 = sr["r1"]
        fig.add_hline(
            y=r1["level"], line_dash="dash", line_color="#dc3545", line_width=1.3,
            annotation_text=f"R1 {r1['level']:.2f}", annotation_position="top left", row=1, col=1
        )

    for label, key, color in (("SL", "stop", "#ff4b4b"), ("T1", "t1", "#00c853"), ("T2", "t2", "#009624")):
        fig.add_hline(
            y=snap[key], line_dash="dot", line_color=color, line_width=1.2,
            annotation_text=f"{label} {snap[key]:.2f}", annotation_position="top right", row=1, col=1
        )

    vol_colors = ["#2ea043" if c >= o else "#dc3545" for o, c in zip(d["Open"], d["Close"])]
    fig.add_trace(go.Bar(
        x=d.index, y=d["Volume"], marker_color=vol_colors, name="Volume", showlegend=False
    ), row=2, col=1)
    vma = df["Volume"].rolling(20).mean().reindex(d.index)
    fig.add_trace(go.Scatter(
        x=d.index, y=vma, mode="lines", name="Vol MA20",
        line=dict(width=1.2, color="#f5a623")
    ), row=2, col=1)

    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(
        height=440, margin=dict(l=6, r=6, t=24, b=6),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.04, x=0), dragmode=False
    )
    return fig


PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}


# --------------------------------------------------------------------------
# settings (shown on the page - easier to find on a phone than a sidebar)
# --------------------------------------------------------------------------
st.title("ðŸ“ˆ TrendLens")
now, is_open, in_btst_window = market_status()
st.caption(f"IST {now:%a %d %b %H:%M} Â· Market {'OPEN' if is_open else 'CLOSED'} Â· "
           "Data: Yahoo Finance (free, can lag ~15 min) Â· Educational tool, not investment advice.")

with st.expander("âš™ï¸ Settings", expanded=False):
    c1, c2 = st.columns(2)
    capital = c1.number_input("Capital (â‚¹)", min_value=1000, value=100000, step=5000)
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

tab_a, tab_b, tab_c = st.tabs(["ðŸ“Š Analyze", "ðŸŒ™ BTST Scanner", "â„¹ï¸ Guide"])


# --------------------------------------------------------------------------
# tab 1 - Analyze (Upgraded Dashboard)
# --------------------------------------------------------------------------
def render_analyze():
    c1, c2, c3 = st.columns([2, 2, 1])
    choice = c1.selectbox("Symbol", ["NIFTY 50", "BANK NIFTY"] + universe, index=0)
    custom = c2.text_input("â€¦or type any NSE symbol", value="", placeholder="e.g. DMART")
    primary = c3.selectbox("Timeframe", ["1d", "1h", "15m"], index=0)
    sym = custom.strip() or choice
    yf_sym = to_yf(sym)

    with st.spinner(f"Loading live data for {sym}â€¦"):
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
    box = st.success if v["stance"] == "BULLISH" else st.error if v["stance"] == "BEARISH"         else st.warning if v["stance"].startswith("LEAN") else st.info
    box(f"**{sym} Â· {v['stance']}**  \n{v['action']}")
    st.caption(f"Last candle: {res['asof']:%d %b %H:%M} ({primary}) Â· ATR {fmt(res['atr'])} Â· "
               f"Phase: {res['phase']['phase'].split(' (')[0]} Â· Volatility: {res['volatility']['regime']}")

    sr = res["sr"]
    pa = res["price_action"]
    sp = res["smart_plan"]
    scale = res["volatility"]["risk_scale"]
    size = E.position_size(capital, risk_pct, sp["entry"], sp["stop"], scale)

    # --- TOP KPI DASHBOARD STRIP ---
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Price", fmt(res["price"]), f"Bias {res['bias']['score']:+.0f}")
    k2.metric("PA + Vol Signal", pa["signal"], f"RVOL {fmt(pa['rvol'], 2)}x")
    k3.metric("Nearest Support (S1)", fmt(sr["s1"]["level"]) if sr["s1"] else "n/a",
              f"{sr['s1']['dist_pct']:+.1f}%" if sr["s1"] else "")
    k4.metric("Nearest Resistance (R1)", fmt(sr["r1"]["level"]) if sr["r1"] else "n/a",
              f"{sr['r1']['dist_pct']:+.1f}%" if sr["r1"] else "")
    k5.metric("Setup R:R (T1 / T2)", f"1:{sp['rr_t1']} / 1:{sp['rr_t2']}", f"Risk {sp['risk_pct']:.1f}%")

    # --- MAIN 2-COLUMN WORKSPACE ---
    left, right = st.columns([2.2, 1.0])

    with left:
        st.plotly_chart(plot_chart(frames[primary], res, primary), config=PLOT_CONFIG)

    with right:
        with st.container(border=True):
            st.markdown(f"### ðŸŽ¯ {sp['side']} Plan Â· `{sp['status']}`")
            st.caption(sp["entry_note"])
            p1, p2 = st.columns(2)
            p1.metric("Entry", fmt(sp["entry"]))
            p2.metric("Stop Loss", fmt(sp["stop"]))
            t1c, t2c = st.columns(2)
            t1c.metric("Target 1", fmt(sp["t1"]))
            t2c.metric("Target 2", fmt(sp["t2"]))
            q1, q2 = st.columns(2)
            q1.metric("Qty", f"{size['qty']}")
            q2.metric("Max Loss (â‚¹)", f"â‚¹{size['risk_amount']:,.0f}")
            st.caption(f"Risk {risk_pct:.1f}% Ã— volatility scale {scale:.1f}.")

        with st.container(border=True):
            st.markdown("**Price Action & Volume**")
            for pat in pa["patterns"]:
                st.write("â€¢ " + pat)
            st.caption(f"Candle close strength: {pa['candle_close_pos']:.0f}% | "
                       f"Volume confirmed: {'Yes âœ…' if pa['vol_confirmed'] else 'No'}")

        with st.container(border=True):
            st.markdown("**Key S/R Levels**")
            sr_rows = []
            res_list = sr["resistances"][:2]
            for idx, r in enumerate(reversed(res_list)):
                lbl = f"R{len(res_list) - idx}"
                sr_rows.append({"Level": lbl, "Price": r["level"], "Touches": r["touches"], "Dist %": f"{r['dist_pct']:+.1f}%"})
            for idx, s in enumerate(sr["supports"][:2], 1):
                sr_rows.append({"Level": f"S{idx}", "Price": s["level"], "Touches": s["touches"], "Dist %": f"{s['dist_pct']:+.1f}%"})
            if sr_rows:
                st.dataframe(pd.DataFrame(sr_rows), hide_index=True, use_container_width=True)
            else:
                st.caption("No clear S/R clusters found.")

    st.subheader("Why this verdict")
    conf = res["confidence"]
    mtf = res["mtf"]
    st.write(f"**Confluence:** {conf['score']:.0f}/100 ({conf['label']}) Â· "
             f"**Agreeing:** {', '.join(conf['agree']) or 'none'} Â· "
             f"**Conflicting:** {', '.join(conf['conflict']) or 'none'}")
    if conf["penalties"]:
        st.write("**Reduced by:** " + "; ".join(conf["penalties"]))

    with st.expander("1 Â· Market bias intelligence"):
        st.write(res["bias"]["summary"])
        st.write(res["trend"]["stack"])
    with st.expander("2 Â· Confidence engine"):
        st.write(conf["summary"])
        st.caption("This counts how many independent signals agree. It is not a win-rate. "
                   "For real historical hit rates use the BTST Scanner's back-test columns.")
    with st.expander("3 Â· Strategic market verdict (bottom line)"):
        st.write(v["summary"])
    with st.expander("4 Â· Institutional trend strength matrix (all timeframes)", expanded=True):
        if len(mtf["matrix"]):
            st.dataframe(mtf["matrix"], hide_index=True, use_container_width=True)
        else:
            st.write("Not enough data on any timeframe.")
    with st.expander("5 Â· Momentum expansion tracker (market pulse)"):
        st.write(res["momentum"]["summary"])
    with st.expander("6 Â· Market phase intelligence"):
        st.write(res["phase"]["summary"])
    with st.expander("7 Â· Volatility & risk regime"):
        vol = res["volatility"]
        st.write(vol["summary"])
        st.write(f"ATR percentile (1y): {fmt(vol['atr_percentile'], 0)} Â· Bollinger bandwidth percentile: "
                 f"{fmt(vol['bandwidth_percentile'], 0)} Â· 1.5 ATR stop distance: {fmt(vol['stop_distance_1_5atr'])}")
    with st.expander("8 Â· Market structure integrity"):
        s = res["structure"]
        st.write(f"**{s['status']}** Â· {s['summary']}")
        st.write(f"Last swing high {fmt(s['last_swing_high'])} Â· last swing low {fmt(s['last_swing_low'])}")
    with st.expander("9 Â· Supply / demand zone intelligence"):
        st.write(res["zones"]["summary"])
        st.caption("Zones = the base candle before a strong impulse move that price has not yet closed through.")
    with st.expander("10 Â· Multi-timeframe alignment engine"):
        st.write(mtf["summary"])
    with st.expander("11 Â· Liquidity participation meter"):
        st.write(res["liquidity"]["summary"])
    with st.expander("12 Â· Strategic market context"):
        for line in res["context"]["lines"]:
            st.write("â€¢ " + line)


# --------------------------------------------------------------------------
# tab 2 - BTST scanner (Upgraded with S/R + Volume Confirmation)
# --------------------------------------------------------------------------
def render_btst():
    now_, is_open_, window = market_status()
    if window:
        st.success("âœ… It is 3:00-3:25 PM IST - the best window to scan and place BTST orders.")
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
    if c1.button("ðŸ”„ Scan now", type="primary"):
        load_universe.clear()
        with st.spinner(f"Downloading {len(universe)} stocks and scoring themâ€¦ (about 20-60 seconds)"):
            data, failed = load_universe(tuple(universe))
        st.session_state["scan"] = {"data": data, "failed": failed, "time": datetime.now(IST)}
    scan = st.session_state.get("scan")
    if not scan:
        c2.caption("Tap **Scan now** to score every stock in your universe.")
        return
    c2.caption(f"Scanned at {scan['time']:%H:%M:%S} IST Â· {len(scan['data'])} stocks scored")
    if scan["failed"]:
        st.caption("No usable data (check the symbol on Yahoo): " + ", ".join(scan["failed"]))

    table = E.scan_btst(scan["data"], threshold, cost_pct)
    if len(table) == 0:
        st.warning("Nothing could be scored. Yahoo may be rate-limiting - wait a minute and scan again.")
        return
    table["Qty"] = [E.position_size(capital, risk_pct, p, s)["qty"] for p, s in zip(table["Price"], table["Stop"])]

    f1, f2 = st.columns(2)
    show_all = f1.checkbox("Show all stocks (not only score â‰¥ threshold)", value=False)
    only_vol_pa = f2.checkbox("Only Volume-confirmed (RVOL â‰¥ 1.3) or PA BUY", value=False)

    view = table if show_all else table[table["Score"] >= threshold]
    if only_vol_pa:
        view = view[(view["Vol OK"] == "âœ…") | (view["PA Signal"].str.startswith("BUY"))]

    st.subheader(f"Candidates ({len(view)})")
    if len(view) == 0:
        st.info("No stock clears the current filters right now. That is a valid answer - no trade is a trade.")
    else:
        cols = ["Symbol", "Score", "PA Signal", "Vol OK", "Price", "Day %", "RVOL",
                "S1", "R1", "Stop", "T1", "T2", "R:R (T1)", "Qty",
                "Past win %", "Past avg % (net)", "Flags"]
        st.dataframe(view[cols].head(25), hide_index=True, use_container_width=True)
        st.caption("Vol OK = RVOL â‰¥ 1.3x. Past columns = ~3y historical hit rate (buy close â†’ sell next open, net of costs).")

    pool = view if len(view) else table
    pick = st.selectbox("Inspect a stock", list(pool["Symbol"].head(25)))
    row = table[table["Symbol"] == pick].iloc[0]
    snap, bt = row["_snap"], row["_bt"]
    size = E.position_size(capital, risk_pct, snap["price"], snap["stop"])

    st.markdown(f"### {pick} Â· Score {snap['score']:.0f} ({snap['rating']}) Â· `{snap['pa_signal']}`")

    left, right = st.columns([2.1, 1.0])
    with left:
        st.plotly_chart(plot_btst_chart(scan["data"][pick], snap), config=PLOT_CONFIG)

    with right:
        with st.container(border=True):
            st.markdown("**ðŸŽ¯ BTST Trade Plan**")
            p1, p2 = st.columns(2)
            p1.metric("Buy Near", fmt(snap["price"]))
            p2.metric("Stop Loss", fmt(snap["stop"]), f"-{snap['risk_pct']:.1f}%")
            t1c, t2c = st.columns(2)
            t1c.metric("Target 1", fmt(snap["t1"]), f"1:{snap['rr_t1']:.1f}")
            t2c.metric("Target 2", fmt(snap["t2"]), f"1:{snap['rr_t2']:.1f}")
            q1, q2 = st.columns(2)
            q1.metric("Qty", f"{size['qty']}")
            q2.metric("Max Loss (â‚¹)", f"â‚¹{size['risk_amount']:,.0f}")
            st.caption("Exit at T1/T2 or by ~10:30 AM next day. Honour the stop (gap-downs can slip below stop).")

        with st.container(border=True):
            st.markdown("**S/R & Price Action**")
            st.write(f"â€¢ **S1:** {fmt(snap['s1'])} | **R1:** {fmt(snap['r1'])}")
            st.write(f"â€¢ **Volume:** {fmt(snap['rvol'], 2)}x avg ({'Confirmed âœ…' if snap['vol_confirmed'] else 'Not surging'})")
            for pat in snap["pa_patterns"]:
                st.write("â€¢ " + pat)
            for fl in snap["flags"]:
                st.write("âš ï¸ " + fl)

    c_comp, c_bt = st.columns([1, 1.5])
    with c_comp:
        comp = pd.DataFrame({
            "Factor": list(E.BTST_WEIGHTS.keys()),
            "Points": [snap["components"].get(k, 0.0) for k in E.BTST_WEIGHTS],
            "Max": list(E.BTST_WEIGHTS.values()),
        })
        st.dataframe(comp, hide_index=True, use_container_width=True)
    with c_bt:
        if bt["n"]:
            st.info(
                f"**Back-test on {pick}** (score â‰¥ {threshold}, buy close â†’ sell next open): "
                f"**{bt['n']}** signals Â· win rate **{bt['win_rate']:.0f}%** (net {bt['win_rate_net']:.0f}%) Â· "
                f"avg **{bt['avg']:+.2f}%** (net **{bt['avg_net']:+.2f}%**) Â· "
                f"worst {bt['worst']:+.2f}% Â· best {bt['best']:+.2f}%.\n\n"
                f"Baseline (buying every close): win {bt['base_win']:.0f}%, avg {bt['base_avg']:+.2f}% over {bt['base_n']} days."
            )
        else:
            st.info(f"No past signals at threshold {threshold} for {pick} in the data loaded.")


# --------------------------------------------------------------------------
# tab 3 - guide
# --------------------------------------------------------------------------
def render_guide():
    st.markdown(
        """
**Daily routine (BTST)**
1. Around **3:00 PM IST** open the *BTST Scanner* tab and tap *Scan now*.
2. Read the Nifty trend line first. If Nifty is bearish, trade smaller or skip.
3. Use the **Only Volume-confirmed / PA BUY** filter, check **S1 / R1** and **flags** (avoid stocks right under R1 resistance).
4. Buy near the close (3:15-3:25 PM) with the S1-based stop in the plan. Size using *Qty*.
5. Next morning sell at T1/T2, or exit by about 10:30 AM. Do not hold a failed trade hoping.

**What the BTST score looks at (100 points)**
Close strength 20 Â· volume surge 20 Â· 20-day breakout 20 Â· trend (EMA20/50) 15 Â· RSI zone 10 Â· ADX 10 Â· not overextended 5.

**Analyze Dashboard**
- **S1 / S2 & R1 / R2:** Clustered swing highs/lows weighted by volume and touch count.
- **PA + Vol Signal:** Breakout, Support Bounce/Hammer, Engulfing, and Breakdown patterns confirmed by Relative Volume (RVOL).
- **Smart Trade Plan:** Structure-based Entry, S/R-buffered Stop Loss, and R1/R2-aware Targets with volatility-scaled Qty.

**Be careful with**
- *Confidence* is a count of agreeing signals, not a probability of winning.
- Yahoo data is free and can be delayed or briefly unavailable. Prices near the close may differ from your broker.
- Holidays, results days, news and global moves are not in the model.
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
