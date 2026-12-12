"""
TrendLens - personal market analysis + BTST scanner (Streamlit).

Run locally:  streamlit run app.py
Data: Yahoo Finance via yfinance (free, can be ~15 min delayed, no guarantees).
The analysis maths lives in engine.py (12 modules + BTST) and levels.py
(support / resistance zones, volume, price action, entry / stop planner).
"""
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

import engine as E
import levels as LV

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

# Line colours for the dashboard chart. Checked for colour-blind separation on light AND dark surfaces;
# every line is also told apart by dash style and named in the legend (never colour alone).
C_EMA20, C_AVWAP_LOW, C_EMA50, C_AVWAP_HIGH = "#d9650f", "#14a38b", "#2f7fe0", "#c2418c"
C_STOP, C_TARGET, C_ENTRY = "#dc3545", "#2ea043", "#7f8c8d"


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


def plot_dashboard_chart(df: pd.DataFrame, lv: dict, tf: str, setup):
    """Candles + support/resistance zones + EMAs + VWAP lines + trade plan, with a volume panel below."""
    n = {"1d": 120, "1wk": 104, "1h": 160, "15m": 160}.get(tf, 120)
    d = df.tail(n)
    show_vol = bool(lv["vol_available"])
    fig = make_subplots(rows=2 if show_vol else 1, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.76, 0.24] if show_vol else [1.0])
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                 name="Price", showlegend=False), row=1, col=1)

    for length, color in ((20, C_EMA20), (50, C_EMA50)):
        if len(df) > length + 5:
            fig.add_trace(go.Scatter(x=d.index, y=E.ema(df["Close"], length).reindex(d.index), mode="lines",
                                     name=f"EMA{length}", line=dict(width=1.2, color=color)), row=1, col=1)
    vw = lv["volume"].get("vwap", {})
    if "session" in vw:
        fig.add_trace(go.Scatter(x=d.index, y=vw["session"].reindex(d.index), mode="lines", name="Session VWAP",
                                 line=dict(width=1.6, color=C_AVWAP_HIGH)), row=1, col=1)
    elif "avwap_high" in vw:
        fig.add_trace(go.Scatter(x=d.index, y=vw["avwap_high"].reindex(d.index), mode="lines",
                                 name=f"AVWAP from swing high ({vw['anchor_high']:%d %b})",
                                 line=dict(width=1.4, color=C_AVWAP_HIGH, dash="dash")), row=1, col=1)
    if "avwap_low" in vw:
        fig.add_trace(go.Scatter(x=d.index, y=vw["avwap_low"].reindex(d.index), mode="lines",
                                 name=f"AVWAP from swing low ({vw['anchor_low']:%d %b})",
                                 line=dict(width=1.4, color=C_AVWAP_LOW, dash="dash")), row=1, col=1)

    # y-range: candles + the plan's stop and first target, so nothing is clipped
    ylo, yhi = float(d["Low"].min()), float(d["High"].max())
    if setup:
        ylo, yhi = min(ylo, setup["stop"], setup["t1"]), max(yhi, setup["stop"], setup["t1"])
    pad = 0.04 * (yhi - ylo)
    ylo, yhi = ylo - pad, yhi + pad

    price = lv["price"]
    shown = [z for z in lv["zones"] if z["high"] >= ylo and z["low"] <= yhi and z["strength"] >= 40]
    shown = sorted(shown, key=lambda z: abs(z["mid"] - price))[:8]
    for z in shown:
        alpha = 0.10 + 0.22 * z["strength"] / 100.0
        rgb = {"support": "46,160,67", "resistance": "220,53,69", "inside": "245,166,35"}[z["role"]]
        letter = {"support": "S", "resistance": "R", "inside": "Z"}[z["role"]]
        fig.add_hrect(y0=z["low"], y1=z["high"], fillcolor=f"rgba({rgb},{alpha:.2f})", line_width=0,
                      layer="below", row=1, col=1)
        fig.add_annotation(x=1.0, xref="x domain", y=z["mid"], yref="y", text=f"{letter} {z['strength']:.0f}",
                           showarrow=False, xanchor="right", yanchor="middle", font=dict(size=10))
    if setup:
        for label, key, color in (("Entry", "entry", C_ENTRY), ("Stop", "stop", C_STOP),
                                  ("T1", "t1", C_TARGET), ("T2", "t2", C_TARGET)):
            if ylo <= setup[key] <= yhi:
                fig.add_hline(y=setup[key], line_dash="dot", line_color=color, row=1, col=1,
                              annotation_text=f"{label} {setup[key]:.2f}", annotation_position="top left")

    if show_vol:
        up = d["Close"] >= d["Open"]
        rv = lv["volume"]["rvol_series"].reindex(d.index)
        colors = []
        for is_up, r in zip(up, rv):
            heavy = E.isnum(r) and r >= 1.5
            colors.append(("#1b7f3b" if heavy else "#7cc38f") if is_up else ("#b3261e" if heavy else "#e59a95"))
        fig.add_trace(go.Bar(x=d.index, y=d["Volume"], marker_color=colors, name="Volume", showlegend=False),
                      row=2, col=1)
        fig.add_trace(go.Scatter(x=d.index, y=df["Volume"].rolling(20).mean().reindex(d.index), mode="lines",
                                 name="20-bar avg volume", line=dict(width=1.2, color="#888")), row=2, col=1)

    breaks = [dict(bounds=["sat", "mon"])]
    if tf in ("1h", "15m"):
        breaks.append(dict(bounds=[15.5, 9.25], pattern="hour"))
    fig.update_xaxes(rangebreaks=breaks)
    fig.update_yaxes(range=[ylo, yhi], row=1, col=1)
    fig.update_layout(height=600 if show_vol else 440, margin=dict(l=6, r=6, t=24, b=6),
                      xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.05, x=0), dragmode=False)
    return fig


def plot_profile(lv: dict):
    pr = lv["profile"]
    if not pr["available"]:
        return None
    colors = []
    for c in pr["centers"]:
        if abs(c - pr["poc"]) <= pr["bin"] / 2.0:
            colors.append("#2f7fe0")                      # POC
        elif pr["val"] <= c <= pr["vah"]:
            colors.append("#9db8d9")                      # value area
        else:
            colors.append("#c9ced6")
    fig = go.Figure(go.Bar(x=pr["volume"], y=pr["centers"], orientation="h", marker_color=colors,
                           width=pr["bin"] * 0.9, showlegend=False))
    for label, y, color in (("VAH", pr["vah"], "#7f8c8d"), ("POC", pr["poc"], "#2f7fe0"),
                            ("VAL", pr["val"], "#7f8c8d"), ("Price", lv["price"], C_STOP)):
        fig.add_hline(y=y, line_dash="dot", line_color=color, annotation_text=f"{label} {y:.2f}",
                      annotation_position="top right")
    fig.update_layout(height=380, margin=dict(l=6, r=6, t=12, b=6), dragmode=False,
                      xaxis=dict(showticklabels=False, title="Volume traded at each price"))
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

tab_d, tab_a, tab_b, tab_c = st.tabs(["🎯 Dashboard", "📊 Analyze", "🌙 BTST Scanner", "ℹ️ Guide"])


# --------------------------------------------------------------------------
# tab 1 - Dashboard (support / resistance, volume, price action, entry + stop)
# --------------------------------------------------------------------------
TONE_ICON = {"bull": "🟢", "bear": "🔴", "warn": "🟠", "neutral": "⚪"}


def _strength_bar(s: float) -> str:
    k = int(round(s / 10.0))
    return "█" * k + "░" * (10 - k) + f" {s:.0f}"


def _when(e: dict, tf: str, forming: bool) -> str:
    stamp = f"{e['time']:%d %b %H:%M}" if tf != "1d" else f"{e['time']:%d %b}"
    if e["bars_ago"] == 0:
        return stamp + (" (forming)" if forming else " (latest)")
    return stamp


def render_setup(s: dict, lv: dict, res: dict):
    box = st.success if s["grade"] == "A" else st.info if s["grade"] == "B" else st.warning
    dot = "🟢 LONG" if s["side"] == "long" else "🔴 SHORT"
    box(f"**{dot} · {s['label']} · Grade {s['grade']}** ({s['quality']:.0f}/100)  \n{s['status']}")
    scale = res["volatility"]["risk_scale"] if res.get("ok") else 1.0
    size = E.position_size(capital, risk_pct, s["entry"], s["stop"], scale)
    st.dataframe(pd.DataFrame([{
        "Entry": round(s["entry"], 2), "Stop-loss": round(s["stop"], 2), "T1": round(s["t1"], 2),
        "T2": round(s["t2"], 2), "R:R (T1)": round(s["rr_t1"], 2), "R:R (T2)": round(s["rr_t2"], 2),
        "Risk %": round(s["risk_pct"], 2), "Qty": size["qty"], "Capital used (₹)": round(size["value"]),
        "Max loss (₹)": round(size["risk_amount"]),
    }]), hide_index=True)
    st.markdown(f"**How to enter:** {s['trigger']}")
    st.markdown(f"**Stop-loss:** {s['stop']:.2f} - {s['stop_reason']}. {s['invalidation']}")
    st.markdown(f"**T1 {s['t1']:.2f}:** {s['t1_reason']}  \n**T2 {s['t2']:.2f}:** {s['t2_reason']}")
    st.caption(f"Quantity = {risk_pct:.1f}% of capital risked × volatility scale {scale:.1f}, so a stop-out costs "
               f"about ₹{size['risk_amount']:,.0f}. Move the stop only to protect profit, never to give a loser more room.")
    if s["side"] == "short":
        st.caption("Shorting in the cash segment is intraday only; overnight shorts need F&O.")
    passed = sum(1 for _, ok in s["checklist"] if ok)
    with st.expander(f"Why this grade · checklist {passed}/{len(s['checklist'])}", expanded=False):
        for text, ok in s["checklist"]:
            st.write(("✅ " if ok else "❌ ") + text)
        st.caption("Grade A needs most boxes ticked. Un-ticked boxes are the reasons to wait or trade smaller.")


def render_dashboard():
    c1, c2, c3 = st.columns([2, 2, 1])
    choice = c1.selectbox("Symbol", ["NIFTY 50", "BANK NIFTY"] + universe, index=0, key="d_sym")
    custom = c2.text_input("…or type any NSE symbol", value="", placeholder="e.g. DMART", key="d_custom")
    primary = c3.selectbox("Timeframe", ["1d", "1h", "15m"], index=0, key="d_tf")
    sym = custom.strip() or choice
    yf_sym = to_yf(sym)

    with st.spinner(f"Loading live data for {sym}…"):
        frames = load_frames(yf_sym)
        bench = load_bench()
    df = frames.get(primary)
    if df is None or len(df) < LV.MIN_BARS:
        st.error(f"Not enough {primary} data for {yf_sym} (need {LV.MIN_BARS}+ candles). Check the symbol "
                 "(NSE code such as RELIANCE) - or Yahoo may be rate-limiting: wait a minute and tap Rerun.")
        return
    res = E.analyze(frames, primary, None if yf_sym == "^NSEI" else bench)
    bias = res["bias"]["score"] if res.get("ok") else None
    _, open_now, _ = market_status()
    try:
        lv = LV.analyze_levels(df, primary, daily=frames.get("1d"), bias_score=bias, forming=open_now)
    except Exception as exc:  # never let one symbol break the page
        st.error(f"Could not build the levels for {sym}: {exc}")
        return
    if not lv["ok"]:
        st.error(lv["error"])
        return

    daily = frames.get("1d")
    day_chg = None
    if daily is not None and len(daily) > 1:
        day_chg = (float(daily["Close"].iloc[-1]) / float(daily["Close"].iloc[-2]) - 1.0) * 100.0
    vol, pa = lv["volume"], lv["price_action"]
    m1, m2 = st.columns(2)
    m1.metric(sym, fmt(lv["price"]), f"{day_chg:+.2f}% today" if day_chg is not None else None)
    asof_txt = lv["asof"].strftime("%d %b %Y" if primary == "1d" else "%d %b %H:%M")
    m1.caption(f"Last candle {asof_txt} ({primary}) · ATR {fmt(lv['atr'])}"
               + (" · candle still forming" if lv["forming"] else ""))
    m2.metric("Price action", pa["label"], f"{pa['score']:+.0f}", delta_color="off")
    m2.caption(pa["structure"]["label"])
    m3, m4 = st.columns(2)
    if vol["available"]:
        m3.metric("Volume pressure", vol["label"].split(" (")[0], f"{vol['score']:+.0f}", delta_color="off")
        m3.caption(f"Relative volume {fmt(vol['rvol'])}x (last completed bar)")
    else:
        m3.metric("Volume pressure", "n/a")
        m3.caption("No volume for this symbol (normal for indices)")
    m4.metric("Trend bias (engine)", f"{lv['trend_score']:+.0f}")
    m4.caption(res["bias"]["label"] if res.get("ok") else "own EMA trend (short history)")

    st.markdown(lv["summary"])

    setup = lv["primary"]
    st.subheader("Trade plan")
    if setup is None:
        st.info("No setup scores well enough right now - price is not at a level with a good reward:risk. "
                "Waiting is also a position. Watch the levels below and set alerts at the zones.")
    else:
        render_setup(setup, lv, res)

    st.plotly_chart(plot_dashboard_chart(df, lv, primary, setup), config=PLOT_CONFIG)
    st.caption("Shaded bands: green = support (S), red = resistance (R), amber = price inside the zone (Z); "
               "the number is the zone's strength 0-100. Volume bars: dark = 1.5x+ average volume, light = normal. "
               "Dashed lines = anchored VWAP (average price paid since that swing).")

    t_lv, t_vol, t_pa, t_all = st.tabs(["📐 Levels", "📦 Volume", "🕯️ Price action", "🧭 All setups"])

    with t_lv:
        price = lv["price"]
        zones = [z for z in lv["zones"] if z["dist_atr"] <= 10.0]
        zones = sorted(zones, key=lambda z: z["dist_atr"])[:14]
        zones.sort(key=lambda z: z["mid"], reverse=True)
        rows, placed = [], False
        price_row = {"": "▶", "Zone": f"{price:,.2f}", "Strength": "← price now", "Grade": "", "Touches": "",
                     "Last tested": "", "Away (ATR)": "", "Why it matters": ""}
        for z in zones:
            if not placed and z["mid"] < price:
                rows.append(price_row)
                placed = True
            icon = {"support": "🟩 S", "resistance": "🟥 R", "inside": "🟨 Z"}[z["role"]]
            rows.append({"": icon, "Zone": f"{z['low']:,.2f} - {z['high']:,.2f}",
                         "Strength": _strength_bar(z["strength"]), "Grade": z["grade"], "Touches": z["touches"],
                         "Last tested": "key level" if z["age_bars"] is None else f"{z['age_bars']} bars ago",
                         "Away (ATR)": round(z["dist_atr"], 1), "Why it matters": "; ".join(z["why"])})
        if not placed:
            rows.append(price_row)
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Strength (0-100) adds up: how many times price turned there (major swings count more) · how "
                   "recently · volume at those turns · a high-volume node on the volume profile · whether the level "
                   "flipped role (old resistance now support) · key levels (previous day/week high/low, 52-week "
                   "high/low). 70+ strong, 50-70 moderate, under 50 weak. PDH/PDL = previous day high/low, "
                   "PWH/PWL = previous week.")

    with t_vol:
        if not vol["available"]:
            st.info(vol["summary"])
        else:
            a1, a2 = st.columns(2)
            a1.metric("Relative volume", f"{fmt(vol['rvol'])}x", help="Last completed bar vs its 20-bar average")
            if lv["forming"] and E.isnum(vol["live_rvol"]):
                a1.caption(f"Live bar so far: {vol['live_rvol']:.2f}x (incomplete - it grows until the close)")
            a2.metric("Up vs down volume (20 bars)", fmt(vol["up_down_ratio"]) + "x",
                      help="Volume on up closes divided by volume on down closes")
            a3, a4 = st.columns(2)
            a3.metric("Accumulation / distribution days", f"{vol['acc_days']} / {vol['dist_days']}",
                      help="Last 10 bars: strong-volume up bars vs strong-volume down bars")
            a4.metric("20-bar money flow", f"{vol['money_flow']:+.2f}", help="-1 = closes at lows on volume, +1 = at highs")
            st.markdown(f"**{vol['label']}.** {vol['summary']}")
            if vol["signals"]:
                for sg in vol["signals"]:
                    st.write(f"{TONE_ICON.get(sg['tone'], '⚪')} **{sg['label']}** - {sg['detail']}")
            else:
                st.write("No unusual volume signals on the last completed bar.")
        pr = lv["profile"]
        st.subheader("Volume profile")
        fig = plot_profile(lv)
        if fig is None:
            st.caption("No volume profile (needs volume data).")
        else:
            st.plotly_chart(fig, config=PLOT_CONFIG)
            price = lv["price"]
            if price > pr["vah"]:
                where = (f"Price is ABOVE the value area: buyers are being accepted at higher prices. "
                         f"VAH {pr['vah']:.2f} is the first support; losing it points back to the POC {pr['poc']:.2f}.")
            elif price < pr["val"]:
                where = (f"Price is BELOW the value area: sellers are in control. "
                         f"VAL {pr['val']:.2f} is the first resistance; reclaiming it points back to the POC {pr['poc']:.2f}.")
            else:
                where = (f"Price is INSIDE the value area ({pr['val']:.2f}-{pr['vah']:.2f}): fair-price zone, expect "
                         "rotation between its edges until one side breaks on volume.")
            st.write(where)
            st.caption(f"POC {pr['poc']:.2f} = price with the most volume (acts as a magnet). Value area = the range "
                       "holding 70% of volume. High-volume nodes (price likes to stall there): "
                       + (", ".join(f"{x:.2f}" for x in pr["hvn"]) or "none") + ". Low-volume gaps (price moves "
                       "through them fast): " + (", ".join(f"{x:.2f}" for x in pr["lvn"]) or "none") + ".")

    with t_pa:
        b1, b2 = st.columns(2)
        b1.metric("Price-action bias", pa["label"], f"{pa['score']:+.0f}", delta_color="off")
        b2.metric("Compression (NR7)", "Yes" if pa["compression"] else "No")
        st.write(pa["summary"])
        lb = pa["last_bar"]
        st.caption(f"Latest candle: {lb['colour']}, range {fmt(lb['range_atr'])} ATR, body {lb['body_pct']:.0f}% of "
                   f"range, upper wick {lb['upper_wick_pct']:.0f}%, lower wick {lb['lower_wick_pct']:.0f}%, closed "
                   f"{lb['close_location_pct']:.0f}% of the way up its range.")
        ev = pa["events"][:10]
        if not ev:
            st.info("No meaningful candle signals in the last few bars.")
        else:
            st.dataframe(pd.DataFrame([{
                "When": _when(e, primary, lv["forming"]),
                "Signal": e["name"],
                "Bias": {"bull": "🟢 bullish", "bear": "🔴 bearish", "neutral": "⚪ neutral"}[e["bias"]],
                "Quality": round(e["quality"]),
                "Where": e["at_level"] or "-",
                "Volume": f"{e['rvol']:.1f}x" if E.isnum(e["rvol"]) else "n/a",
                "What it means": e["note"],
            } for e in ev]), hide_index=True)
            st.caption("Quality (0-100) = how much the signal can be trusted: a pattern AT a strong level, on above-"
                       "average volume, with the trend, scores high. The same candle in the middle of nowhere scores low. "
                       "Signals on a still-forming candle can change before it closes.")

    with t_all:
        if not lv["setups"]:
            st.info("No candidate setups: there are no strong zones close enough to price.")
        else:
            st.dataframe(pd.DataFrame([{
                "Grade": s["grade"], "Setup": s["label"], "Side": s["side"].upper(), "Status": s["status"],
                "Entry": round(s["entry"], 2), "Stop-loss": round(s["stop"], 2), "T1": round(s["t1"], 2),
                "T2": round(s["t2"], 2), "R:R (T1)": round(s["rr_t1"], 2), "Stop (ATR)": round(s["risk_atr"], 1),
                "Quality": round(s["quality"]),
            } for s in lv["setups"]]), hide_index=True)
            for s in lv["setups"]:
                with st.expander(f"{s['grade']} · {s['label']} ({s['side']}) - {s['status']}"):
                    st.markdown(f"**How to enter:** {s['trigger']}")
                    st.markdown(f"**Stop-loss {s['stop']:.2f}:** {s['stop_reason']}")
                    st.markdown(f"**T1 {s['t1']:.2f}:** {s['t1_reason']}  \n**T2 {s['t2']:.2f}:** {s['t2_reason']}")
                    for text, ok in s["checklist"]:
                        st.write(("✅ " if ok else "❌ ") + text)
            st.caption("Both directions are listed on purpose: when price sits between two levels, the plan is "
                       "'buy the dip OR sell the rally OR wait for the break' - the higher grade is the one that "
                       "the trend, volume and price action agree with.")

    st.caption("These levels and plans are rule-based and have NOT been back-tested on real market data. A strong "
               "zone is a place price reacted before, not a guarantee it will react again. Paper-trade them first "
               "and keep the risk per trade small.")


# --------------------------------------------------------------------------
# tab 2 - Analyze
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
# tab 3 - BTST scanner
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

    # overhead-resistance check from the new levels engine: how much room is there before the next supply zone?
    next_r, room = [], []
    for i, sym_ in enumerate(table["Symbol"]):
        nr_val, room_val = float("nan"), float("nan")
        try:
            q = LV.nearest_levels(scan["data"][sym_], "1d", forming=is_open_)
            if q["ok"] and q["next_resistance"] is not None:
                nr_val, room_val = round(q["next_resistance"]["low"], 2), round(q["room_atr"], 1)
                if room_val < 0.8:
                    old = table.at[i, "Flags"]
                    msg = ("Price is sitting at a resistance zone - T1 may stall" if room_val < 0.15
                           else f"Resistance only {room_val:.1f} ATR overhead - T1 may stall")
                    table.at[i, "Flags"] = (old + "; " if old else "") + msg
        except Exception:
            pass
        next_r.append(nr_val)
        room.append(room_val)
    table["Next R"] = next_r
    table["Room (ATR)"] = room

    show_all = st.checkbox("Show all stocks (not only score ≥ threshold)", value=False)
    view = table if show_all else table[table["Score"] >= threshold]
    st.subheader(f"Candidates (score ≥ {threshold})" if not show_all else "All stocks")
    if len(view) == 0:
        st.info("No stock clears the threshold right now. That is a valid answer - no trade is a trade.")
    else:
        cols = ["Symbol", "Score", "Rating", "Price", "Day %", "RVOL", "RSI", "Stop", "T1", "T2", "R:R (T1)",
                "Next R", "Room (ATR)", "Qty", "Past signals", "Past win %", "Past avg % (net)", "Flags"]
        st.dataframe(view[cols].head(25), hide_index=True)
        st.caption("Past columns = how this same rule behaved on that stock over ~3 years "
                   "(buy at the close, sell at the next open, after your assumed costs). "
                   "Few past signals = low reliability. Qty uses your capital and risk settings. "
                   "Next R / Room = the next resistance zone above and how many ATR of room price has before it.")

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
    try:
        q = LV.nearest_levels(scan["data"][pick], "1d", forming=is_open_)
        if q["ok"]:
            if q["next_resistance"] is not None:
                nr = q["next_resistance"]
                st.write(f"📐 **Overhead:** next resistance {nr['low']:.2f}-{nr['high']:.2f} (strength "
                         f"{nr['strength']:.0f}) is {q['room_atr']:.1f} ATR above - "
                         + ("little room: T1 may stall there." if q["room_atr"] < 0.8 else "room to run before it."))
            if q["next_support"] is not None:
                ns = q["next_support"]
                st.write(f"📐 **Underfoot:** nearest support {ns['low']:.2f}-{ns['high']:.2f} (strength "
                         f"{ns['strength']:.0f}). A structure stop just below it would be {q['structure_stop']:.2f} "
                         f"(the plan above uses {snap['stop']:.2f}).")
    except Exception:
        pass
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
# tab 4 - guide
# --------------------------------------------------------------------------
def render_guide():
    st.markdown(
        """
**Dashboard tab - how to use it**
1. Pick a symbol and timeframe (1d for swing / BTST, 1h or 15m for intraday).
2. Read the **Trade plan**: entry, stop-loss, T1/T2, reward:risk, quantity. Grade **A/B** = most boxes ticked;
   **C/D** = wait or trade very small. Open *Why this grade* to see which boxes failed.
3. On the chart, trade only AT the shaded zones. Strong zone + confirming candle + volume = the good trade.
4. Use the sub-tabs: **Levels** (every zone with its strength and why), **Volume** (pressure, climax / dry-up,
   volume profile), **Price action** (candle signals judged in context), **All setups** (long and short options).

**How a plan is built**
- *Entry*: dip-buy at the top of a support zone (or sell at the bottom of a resistance zone), or a breakout above / below
  a zone - only after a candle CLOSES beyond it.
- *Stop-loss*: just beyond the far side of the zone (plus a small buffer). If price closes there, the level failed.
- *Targets*: T1 = the next strong zone at least 1R away; T2 = the one after. Levels closer than 1R are shown as blockers.
- *Grade* mixes zone strength, trend, reward:risk, volume pressure and price action. A trade paying under 1.5R is never above C.

**Daily routine (BTST)**
1. Around **3:00 PM IST** open the *BTST Scanner* tab and tap *Scan now*.
2. Read the Nifty trend line first. If Nifty is bearish, trade smaller or skip.
3. Pick from the top scores, check the **flags**, the **Room (ATR)** to the next resistance, the **past win % / avg % (net)**
   and the reward/risk.
4. Buy near the close (3:15-3:25 PM) with the stop in the plan. Size using *Qty*.
5. Next morning sell at T1/T2, or exit by about 10:30 AM. Do not hold a failed trade hoping.

**What the BTST score looks at (100 points)**
Close strength 20 · volume surge 20 · 20-day breakout 20 · trend (EMA20/50) 15 · RSI zone 10 · ADX 10 · not overextended 5.

**The 12 analysis modules (Analyze tab)**
Bias · Confluence confidence · Verdict · Trend-strength matrix · Momentum expansion · Market phase ·
Volatility regime · Structure integrity · Supply/demand zones · Multi-timeframe alignment ·
Liquidity participation · Strategic context.

**Be careful with**
- The new Dashboard levels and entry/stop rules are rule-based and **not back-tested on real data yet**. Paper-trade them first.
- A strong zone is where price reacted before. It can fail, and gaps can jump over your stop.
- *Confidence* is a count of agreeing signals, not a probability of winning.
- Yahoo data is free and can be delayed or briefly unavailable. Prices near the close may differ from your broker.
- While the market is open the latest candle (and its volume) is still forming; volume signals use the last completed bar.
- Holidays, results days, news and global moves are not in the model.
- A back-test that looks good on few signals means little. Costs matter: a small edge can vanish after charges.
- Never risk money you cannot afford to lose.
"""
    )


with tab_d:
    render_dashboard()
with tab_a:
    render_analyze()
with tab_b:
    render_btst()
with tab_c:
    render_guide()

if auto_refresh:
    time.sleep(REFRESH_SECS)
    st.rerun()
