"""
Market Lens - personal market analysis tool (Streamlit).

Run locally:  streamlit run app.py
Files:  app.py (this page) · advisor.py (decides BUY side / SELL side / wait / avoid) ·
        journal.py (freezes + tracks every call, scanner) · levels.py (support / resistance, volume, price action) ·
        engine.py (trend, momentum, volatility ... + BTST scorer)
Data: Yahoo Finance via yfinance (free, can lag ~15 min, no guarantees).
Educational use only - not investment advice.
"""
import html as _html
import io
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from string import Template

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import advisor as AD
import engine as E
import journal as J
import levels as LV

st.set_page_config(page_title="Market Lens", page_icon="🔍", layout="wide", initial_sidebar_state="collapsed")

IST = timezone(timedelta(hours=5, minutes=30))

# --------------------------------------------------------------------------
# colour system: Forest Green 70% (page + panels) · Sand Beige 20% (cards, text) · Electric Purple 10% (accents)
# The only other colours are small semantic ones: buy / profit mint, sell / loss soft red.
# --------------------------------------------------------------------------
GREEN, GREEN_UP, SAND, PURPLE = "#1F3D2B", "#294A36", "#E8DCC4", "#8B5CF6"
MUTED = "#B9B19B"                     # sand toned down for secondary text
MINT, ROSE = "#5FBF86", "#F28B82"     # on green backgrounds
MINT_D, ROSE_D = "#1B6B3A", "#9B2C25"  # on sand backgrounds
# The chart alone uses the standard trading-chart pair (up = green, down = red), bright enough to read on the green page.
CHART_UP, CHART_DOWN = "#0ECB81", "#F6465D"

# Nifty 50 as per NSE Indices (Dec 2025 list; NSE reviews it every March / September - edit it in Settings).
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
FRAME_SPECS = {"5m": ("1mo", "5m"), "15m": ("1mo", "15m"), "1h": ("6mo", "1h"), "1d": ("3y", "1d"), "1wk": ("5y", "1wk")}
TTL = {"5m": 45, "15m": 60, "1h": 150, "1d": 600, "1wk": 1800}       # seconds a download is reused
TF_CHOICES = ["5m", "15m", "1h", "1d"]
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}

DISCLAIMER = ("**Educational Purpose Only:** Market Lens is strictly for learning and technical analysis. "
              "We are not SEBI-registered advisors, and nothing shown here is financial or trading advice. "
              "Stock and F&O trading involve high risk; you are solely responsible for your decisions.")
AGREE_TEXT = "I understand this is for educational purposes only and I take full responsibility for my decisions."


# --------------------------------------------------------------------------
# look and feel
# --------------------------------------------------------------------------
CSS = Template("""
<style>
.stApp, [data-testid="stAppViewContainer"] { background: $GREEN !important; }
[data-testid="stHeader"] { background: transparent !important; }
.block-container { padding-top: 1.1rem !important; padding-bottom: 3rem !important; max-width: 1300px; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp div[data-testid="stMarkdownContainer"],
[data-testid="stCaptionContainer"], .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: $SAND; }
[data-testid="stCaptionContainer"], .stApp small { color: $MUTED !important; }
a { color: $SAND !important; }
hr { border-color: rgba(232,220,196,.18) !important; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, div[data-baseweb="base-input"], textarea {
  background-color: rgba(0,0,0,.28) !important; border-color: rgba(232,220,196,.28) !important; color: $SAND !important; }
input, textarea { color: $SAND !important; -webkit-text-fill-color: $SAND !important; }
div[data-baseweb="select"] span, div[data-baseweb="select"] div, div[data-baseweb="select"] svg { color: $SAND !important; fill: $SAND !important; }
div[data-baseweb="popover"] > div, ul[role="listbox"], div[data-baseweb="calendar"], div[data-baseweb="menu"] {
  background: #213F2D !important; color: $SAND !important; }
li[role="option"], div[data-baseweb="calendar"] * { color: $SAND !important; }
li[role="option"]:hover { background: rgba(139,92,246,.35) !important; }
.stButton > button, .stDownloadButton > button, button[data-testid="stBaseButton-secondary"] {
  background: transparent !important; color: $SAND !important; border: 1px solid rgba(232,220,196,.5) !important; border-radius: 10px !important; }
button[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"] {
  background: $PURPLE !important; border: 1px solid $PURPLE !important; color: #fff !important; font-weight: 700 !important; }
button[data-testid="stBaseButton-primary"] *, .stButton > button[kind="primary"] * { color: #fff !important; }
button:disabled { opacity: .45 !important; }
button[data-baseweb="tab"] { color: $SAND !important; }
button[data-baseweb="tab"][aria-selected="true"] { font-weight: 700; }
div[data-baseweb="tab-highlight"] { background-color: $PURPLE !important; height: 3px !important; }
div[data-baseweb="tab-border"] { background-color: rgba(232,220,196,.2) !important; }
[data-testid="stExpander"] { border: 1px solid rgba(232,220,196,.22) !important; border-radius: 12px !important; background: rgba(0,0,0,.12) !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: $SAND !important; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: rgba(232,220,196,.18) !important; }
div[role="dialog"] { background: #223F2D !important; color: $SAND !important; border: 1px solid rgba(232,220,196,.3) !important; }
div[role="dialog"] * { color: $SAND !important; }
div[role="dialog"] button[data-testid="stBaseButton-primary"], div[role="dialog"] button[data-testid="stBaseButton-primary"] * { color: #fff !important; }
.ml-brand { display:flex; align-items:center; gap:.6rem; margin:.1rem 0 .2rem 0; }
.ml-brand .ml-name { font-size:1.9rem; font-weight:800; letter-spacing:.2px; color:$SAND; }
.ml-brand .ml-name b { color:$PURPLE; font-weight:800; }
.ml-tag { color:$MUTED; font-size:.92rem; margin:0 0 .6rem 0; }
.ml-status { color:$MUTED; font-size:.85rem; margin-bottom:.5rem; }
.ml-status b { color:$SAND; }
.ml-dot { display:inline-block; width:.55rem; height:.55rem; border-radius:50%; margin-right:.3rem; background:$MUTED; }
.ml-dot.on { background:$MINT; }
.ml-h { font-size:1.15rem; font-weight:800; margin:.2rem 0 .4rem 0; color:$SAND; }
.ml-banner { background:$SAND; border-radius:16px; padding:1rem 1.1rem; margin:.4rem 0 .8rem 0; border-left:10px solid $PURPLE; }
.ml-banner, .ml-banner * { color:$GREEN !important; }
.ml-banner.buy { border-left-color:$MINT; } .ml-banner.sell { border-left-color:$ROSE; }
.ml-banner.avoid { border-left-color:$ROSE; } .ml-banner.closed { border-left-color:$MUTED; }
.ml-side { font-size:1.9rem; font-weight:900; line-height:1.1; }
.ml-act { display:inline-block; margin:.35rem 0 .1rem 0; padding:.25rem .7rem; border-radius:999px; background:$PURPLE; font-weight:800; letter-spacing:.3px; }
.ml-act, .ml-act * { color:#fff !important; }
.ml-act.quiet { background:$GREEN; }
.ml-sub { margin-top:.45rem; font-size:1rem; line-height:1.45; }
.ml-avoid-title { font-size:1.55rem; font-weight:900; line-height:1.25; }
.ml-list { margin:.45rem 0 0 0; padding-left:1.1rem; font-size:.92rem; }
.ml-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(118px,1fr)); gap:.6rem; margin:.2rem 0 .7rem 0; }
.ml-tile { background:$SAND; border-radius:12px; padding:.55rem .7rem; }
.ml-tile, .ml-tile * { color:$GREEN !important; }
.ml-tile .k { font-size:.74rem; text-transform:uppercase; letter-spacing:.5px; opacity:.8; }
.ml-tile .v { font-size:1.25rem; font-weight:800; line-height:1.25; }
.ml-tile .s { font-size:.76rem; opacity:.85; }
.ml-tile .v.win { color:$MINT_D !important; } .ml-tile .v.loss { color:$ROSE_D !important; }
.ml-tile.accent { background:$PURPLE; } .ml-tile.accent, .ml-tile.accent * { color:#fff !important; }
.ml-card { background:$GREEN_UP; border:1px solid rgba(232,220,196,.18); border-radius:12px; padding:.7rem .85rem; margin:.4rem 0; }
.ml-card .k { color:$MUTED; font-size:.78rem; text-transform:uppercase; letter-spacing:.5px; }
.ml-note { border-radius:10px; padding:.6rem .8rem; margin:.4rem 0; background:rgba(0,0,0,.2); border:1px solid rgba(232,220,196,.2); font-size:.92rem; }
.ml-note.warn { border-color:$ROSE; } .ml-note.good { border-color:$MINT; } .ml-note.accent { border-color:$PURPLE; }
.ml-chip { display:inline-block; padding:.12rem .55rem; border-radius:999px; font-weight:800; font-size:.8rem; margin-left:.4rem; }
.ml-chip.buy { background:$MINT; color:#0F2A1A !important; } .ml-chip.sell { background:$ROSE; color:#3A0F0C !important; }
.ml-chip.tf { background:transparent; border:1px solid rgba(232,220,196,.5); color:$SAND; }
.ml-badge { display:inline-block; padding:.12rem .55rem; border-radius:8px; font-weight:800; font-size:.76rem; background:rgba(232,220,196,.14); color:$SAND; }
.ml-badge.win { background:$MINT; color:#0F2A1A; } .ml-badge.loss { background:$ROSE; color:#3A0F0C; }
.ml-badge.info { background:$PURPLE; color:#fff; } .ml-badge.wait { background:transparent; border:1px solid $PURPLE; color:$SAND; }
.ml-call { background:$GREEN_UP; border:1px solid rgba(232,220,196,.2); border-radius:14px; padding:.7rem .85rem .5rem .85rem; margin:.5rem 0; }
.ml-call .top { display:flex; flex-wrap:wrap; align-items:center; gap:.3rem; margin-bottom:.3rem; }
.ml-call .sym { font-weight:800; font-size:1.02rem; }
.ml-call .lv { font-size:.86rem; color:$SAND; line-height:1.5; }
.ml-call .lv b { color:#fff; }
.ml-call .opt { font-size:.82rem; color:$MUTED; margin-top:.15rem; }
.ml-call .det { font-size:.84rem; margin-top:.25rem; }
.ml-call .det.win { color:$MINT; } .ml-call .det.loss { color:$ROSE; }
.ml-call .foot { text-align:right; margin-top:.2rem; font-size:.78rem; color:$MUTED; font-variant-numeric: tabular-nums; }
.ml-scroll { overflow-x:auto; }
table.ml-table { border-collapse:collapse; width:100%; font-size:.84rem; }
table.ml-table th { text-align:left; color:$MUTED; font-weight:700; border-bottom:1px solid rgba(232,220,196,.28); padding:.35rem .5rem; white-space:nowrap; }
table.ml-table td { padding:.35rem .5rem; border-bottom:1px solid rgba(232,220,196,.1); vertical-align:top; }
.ml-foot { color:$MUTED; font-size:.78rem; margin-top:1.6rem; text-align:center; }
</style>
""")


def inject_css():
    css = CSS.substitute(GREEN=GREEN, GREEN_UP=GREEN_UP, SAND=SAND, PURPLE=PURPLE, MUTED=MUTED, MINT=MINT,
                         ROSE=ROSE, MINT_D=MINT_D, ROSE_D=ROSE_D)
    st.markdown(css, unsafe_allow_html=True)


def esc(x) -> str:
    return _html.escape(str(x))


def md(html: str) -> None:
    """Raw HTML must not contain blank lines or 4-space indents (markdown would turn them into code)."""
    st.markdown(" ".join(html.split()) if "<pre" not in html else html, unsafe_allow_html=True)


def inr(x, nd: int = 2) -> str:
    return f"{x:,.{nd}f}" if isinstance(x, (int, float)) and math.isfinite(x) else "n/a"


def money(x) -> str:
    if x is None or not math.isfinite(x):
        return "n/a"
    return f"{'+' if x > 0 else '-' if x < 0 else ''}₹{abs(x):,.0f}"


def hm(ts) -> str:
    try:
        return pd.Timestamp(ts).strftime("%I:%M %p").lstrip("0")
    except Exception:
        return "-"


def note(text: str, kind: str = "") -> None:
    md(f'<div class="ml-note {kind}">{esc(text)}</div>')


def tiles(items, accent_first: bool = False) -> None:
    """items: (label, value, sub, tone) where tone is '', 'win' or 'loss'."""
    cells = []
    for i, it in enumerate(items):
        k, v, s = it[0], it[1], it[2] if len(it) > 2 else ""
        tone = it[3] if len(it) > 3 else ""
        cells.append(f'<div class="ml-tile{" accent" if (accent_first and i == 0) else ""}"><div class="k">{esc(k)}</div>'
                     f'<div class="v {tone}">{esc(v)}</div>' + (f'<div class="s">{esc(s)}</div>' if s else "") + "</div>")
    md('<div class="ml-grid">' + "".join(cells) + "</div>")


def html_table(df: pd.DataFrame, max_rows: int = 60) -> None:
    if df is None or len(df) == 0:
        return
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = []
    for _, row in df.head(max_rows).iterrows():
        tds = []
        for v in row:
            if isinstance(v, float):
                s = f"{v:,.2f}" if math.isfinite(v) else "–"
            elif v is None:
                s = "–"
            else:
                s = str(v)
            tds.append(f"<td>{esc(s)}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    md(f'<div class="ml-scroll"><table class="ml-table"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


# --------------------------------------------------------------------------
# data layer (one cache shared by the page and the background scanner)
# --------------------------------------------------------------------------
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


@st.cache_resource(show_spinner=False)
def get_services():
    """One journal + one background scanner for the whole app (survives page refreshes)."""
    journal = J.Journal()
    scanner = J.Scanner(journal, fetch, prefetch)
    scanner.start()
    return journal, scanner


# --------------------------------------------------------------------------
# entry gate: the educational-purpose disclaimer
# --------------------------------------------------------------------------
def _disclaimer_body():
    st.markdown(DISCLAIMER)
    agree = st.checkbox(AGREE_TEXT, key="agree_chk")
    if st.button("Accept & Enter", type="primary", disabled=not agree, key="agree_btn"):
        st.session_state["accepted"] = True
        st.rerun()


def disclaimer_gate() -> None:
    if st.session_state.get("accepted"):
        return
    md('<div class="ml-brand"><span class="ml-name">Market <b>Lens</b></span></div>')
    st.caption("Please read and accept the notice to continue.")
    show = None
    if hasattr(st, "dialog"):
        try:
            show = st.dialog("Educational Purpose Only", width="large", dismissible=False)(_disclaimer_body)
        except TypeError:
            show = st.dialog("Educational Purpose Only", width="large")(_disclaimer_body)
    if show is not None:
        show()
        if st.button("Read the notice again", key="reopen_notice"):
            st.rerun()
    else:                                   # very old Streamlit: show it on the page itself
        _disclaimer_body()
    st.stop()


# --------------------------------------------------------------------------
# charts - candles + the four lines that matter, nothing else
# --------------------------------------------------------------------------
def trade_chart(df: pd.DataFrame, tf: str, lines, atr: float = None):
    """lines: [(label, price, colour, text colour, dash)]. No indicators, no zones, no volume."""
    n = {"5m": 90, "15m": 100, "1h": 100, "1d": 90}.get(tf, 100)
    d = df.tail(n)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], showlegend=False, name="Price",
        increasing=dict(line=dict(color=CHART_UP, width=1), fillcolor=CHART_UP),
        decreasing=dict(line=dict(color=CHART_DOWN, width=1), fillcolor=CHART_DOWN)))
    ylo, yhi = float(d["Low"].min()), float(d["High"].max())
    ref = lines[0][1] if lines else None
    for label, y, color, tcolor, dash in lines:
        if atr and ref is not None and abs(y - ref) > 6.0 * atr and not label.startswith(("ENTRY", "STOP", "TARGET 1")):
            continue                        # a far-away second target would squash the candles
        ylo, yhi = min(ylo, y), max(yhi, y)
    pad = 0.06 * (yhi - ylo) if yhi > ylo else 1.0
    ylo, yhi = ylo - pad, yhi + pad
    for label, y, color, tcolor, dash in lines:
        if not (ylo <= y <= yhi):
            continue
        fig.add_hline(y=y, line=dict(color=color, width=2, dash=dash))
        above = ref is None or y >= ref
        fig.add_annotation(x=1.0, xref="paper", y=y, yref="y", text=f"<b>{label} {y:,.2f}</b>", showarrow=False,
                           xanchor="right", yanchor="bottom" if above else "top", bgcolor=color,
                           font=dict(color=tcolor, size=11), borderpad=2)
    breaks = [dict(bounds=["sat", "mon"])]
    if tf in AD.INTRADAY:
        breaks.append(dict(bounds=[15.5, 9.25], pattern="hour"))
    fig.update_xaxes(rangebreaks=breaks, showgrid=False, color=MUTED, linecolor="rgba(232,220,196,.25)")
    fig.update_yaxes(range=[ylo, yhi], gridcolor="rgba(232,220,196,.08)", color=MUTED, zeroline=False)
    fig.update_layout(height=390, margin=dict(l=4, r=4, t=10, b=4), xaxis_rangeslider_visible=False, showlegend=False,
                      dragmode=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=SAND))
    return fig


def plan_lines(entry, stop, t1, t2, side):
    return [("ENTRY", entry, PURPLE, "#FFFFFF", "solid"),
            ("STOP-LOSS", stop, CHART_DOWN, "#2B0A10", "dash"),
            ("TARGET 1", t1, CHART_UP, "#06281B", "dot"),
            ("TARGET 2", t2, CHART_UP, "#06281B", "dot")]


# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------
inject_css()
disclaimer_gate()
journal, scanner = get_services()

md('<div class="ml-brand"><svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#8B5CF6" stroke-width="2.4" '
   'stroke-linecap="round"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5 21 21"/>'
   '<path d="M7.5 12.5l2-2.2 1.6 1.5 2.4-3" stroke="#E8DCC4" stroke-width="1.8"/></svg>'
   '<span class="ml-name">Market <b>Lens</b></span></div>'
   '<div class="ml-tag">See the trade, not the chart.</div>')

with st.expander("⚙️ Settings", expanded=False):
    c1, c2 = st.columns(2)
    capital = c1.number_input("Capital (₹)", min_value=1000, value=100000, step=5000)
    risk_pct = c2.number_input("Risk per trade (% of capital)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    c3, c4 = st.columns(2)
    min_score = c3.slider("Minimum confidence score for a call", min_value=60, max_value=85, value=int(AD.MIN_SCORE), step=1)
    live_mode = c4.checkbox("Live mode (refresh every 60 s)", value=True)
    c5, c6 = st.columns(2)
    cost_pct = c5.number_input("Assumed round-trip cost (%) - BTST only", min_value=0.0, max_value=2.0, value=0.25, step=0.05)
    threshold = c6.slider("BTST score threshold", min_value=50, max_value=90, value=70, step=5)
    scan_on = st.checkbox("Auto-scanner ON (finds calls in the background while the app is awake)", value=True)
    scan_tfs = st.multiselect("Scanner timeframes", TF_CHOICES, default=["15m"])
    universe_txt = st.text_area("Watch-list (comma-separated NSE symbols)", value=", ".join(NIFTY50), height=110)
    st.caption("More timeframes / symbols = more Yahoo requests. Start with 15m on the Nifty 50.")
    st.markdown("**Journal backup**")
    st.caption("Calls are saved on the server. If the free app restarts they can be lost - download a backup now and then.")
    st.download_button("⬇️ Download journal backup", data=journal.export_text(), file_name="market_lens_journal.json",
                       mime="application/json")
    up = st.file_uploader("Restore from a backup file", type=["json"], key="restore_file")
    if up is not None and st.button("Restore calls from this file", key="restore_btn"):
        try:
            added = journal.import_text(up.getvalue().decode("utf-8"))
            st.success(f"Restored {added} call(s).")
        except Exception as exc:
            st.error(f"That file could not be read: {exc}")
    wipe = st.checkbox("I want to erase the whole journal", key="wipe_chk")
    if wipe and st.button("Erase journal now", key="wipe_btn"):
        journal.clear()
        st.success("Journal erased.")
    if journal.load_error:
        st.caption(journal.load_error)

universe = []
for _s in universe_txt.replace("\n", ",").split(","):
    _s = _s.strip().upper()
    if _s and _s not in universe:
        universe.append(_s)
scanner.configure(enabled=bool(scan_on), symbols=universe, tfs=[t for t in (scan_tfs or ["15m"])],
                  capital=float(capital), risk_pct=float(risk_pct), min_score=float(min_score))
scanner.start()

_now0 = J.ist_now()
_open = AD.session_open(_now0)
_sc = scanner.status
md(f'<div class="ml-status"><span class="ml-dot {"on" if _open else ""}"></span><b>{"Market OPEN" if _open else "Market CLOSED"}</b>'
   f' · IST {esc(f"{_now0:%a %d %b %H:%M}")} · Auto-scan <b>{"running" if (scanner.alive() and scan_on) else "off"}</b>'
   + (f' (last {esc(hm(_sc["last_scan"]))})' if _sc.get("last_scan") is not None else "")
   + " · Yahoo data can lag ~15 min</div>")


# --------------------------------------------------------------------------
# tab 1 - Trade
# --------------------------------------------------------------------------
TONE_ICON = {"bull": "🟢", "bear": "🔴", "warn": "🟠", "neutral": "⚪"}


def _is_index(sym: str) -> bool:
    return sym.upper() in INDEX_MAP or sym.startswith("^")


def has_fno(sym: str) -> bool:
    return _is_index(sym) or sym.upper() in NIFTY50


def banner_html(side_word=None, side_cls="", action="", action_quiet=False, sub="", extra="") -> str:
    side = f'<div class="ml-side">{esc(side_word)}</div>' if side_word else ""
    act = f'<div class="ml-act{" quiet" if action_quiet else ""}">{esc(action)}</div>' if action else ""
    return f'<div class="ml-banner {side_cls}">{side}{act}<div class="ml-sub">{esc(sub)}</div>{extra}</div>'


def plan_grid(rec: dict) -> None:
    tiles([("Entry", inr(rec["entry"]), "", ""), ("Stop-loss", inr(rec["stop"]), "", ""),
           ("Target 1", inr(rec["t1"]), f"{rec['rr_t1']:.1f}x the risk", ""),
           ("Target 2", inr(rec["t2"]), f"{rec['rr_t2']:.1f}x the risk", ""),
           ("Quantity", f"{rec['qty']:,}", f"capital ₹{(rec.get('capital_used') or 0):,.0f}", ""),
           ("Max loss", f"₹{rec['risk_amount']:,.0f}", "if the stop-loss hits", "")], accent_first=True)


def render_locked(rec: dict, now: pd.Timestamp) -> None:
    d = J.describe(rec, now)
    buy = rec["side"] == "long"
    word = "▲ BUY SIDE" if buy else "▼ SELL SIDE"
    cls = "buy" if buy else "sell"
    if rec["state"] == "PENDING":
        action, sub = "PLACE A LIMIT ORDER", rec["trigger_text"]
    elif rec["state"] == "ACTIVE" and d["window_open"]:
        action = "ENTER NOW"
        sub = (f"{rec['side_text']} near {inr(rec['entry'])}. Entry window is open until {hm(rec['expires_at'])}. "
               f"Skip it if your broker already shows {inr(rec['skip_beyond'])} or worse.")
    elif rec["state"] == "ACTIVE":
        action = "CALL RUNNING - ENTRY WINDOW CLOSED"
        sub = (d["detail"] + " Do not enter late. If you are already in, keep the stop-loss exactly where it is.")
    else:
        action, sub = d["badge"], d["detail"]
    md(banner_html(word, cls, action, action_quiet=rec["state"] == "CLOSED", sub=sub))
    plan_grid(rec)
    issued_day = pd.Timestamp(rec["issued_at"]).strftime("%d %b")
    md(f'<div class="ml-note accent">🔒 <b>Levels locked</b> at {esc(hm(rec["issued_at"]))} on {esc(issued_day)} '
       f'({esc(rec["tf"])}). Entry, stop-loss and targets will not change - they stay until the call finishes. '
       f'Confidence {rec["score"]:.0f}/100 (grade {esc(rec["grade"])}).</div>')
    if rec["state"] in J.OPEN_STATES:
        if st.button("Drop this call (I will not take it)", key=f"drop_{rec['id']}"):
            journal.cancel(rec["id"], J.ist_now())
            st.rerun()


def render_decision(res: dict, last) -> None:
    act = res["action"]
    when = res["when"]
    if act == "AVOID":
        why = "".join(f"<li>{esc(b)}</li>" for b in res["blockers"][:3])
        md(f'<div class="ml-banner avoid"><div class="ml-avoid-title">⚠️ {esc(AD.AVOID_TEXT)}</div>'
           f'<div class="ml-sub">Both buying and selling are risky when price is going nowhere - stay out and wait for a clear trend.</div>'
           f'<ul class="ml-list">{why}</ul></div>')
    elif act == "CLOSED":
        md(banner_html(None, "closed", "MARKET CLOSED", True, when))
    elif act == "WAIT":
        md(banner_html(None, "", "WAIT - NO ENTRY YET", False, when))
    else:
        md(banner_html(None, "closed", res["headline"], True, when))
    if last is not None and last["state"] == "CLOSED" and J.issued_date(last) == J._ts(J.ist_now()).date():
        d = J.describe(last)
        note(f"Last call on this symbol today: {last['side_text']} {last['tf']} at {hm(last['issued_at'])} - {d['badge']}. {d['detail']}")


def fno_block(rec: dict, sym: str) -> None:
    f = rec.get("fno") or {}
    if not f:
        return
    if not has_fno(sym):
        note("F&O: check that this stock has options in your broker's F&O list before using the idea below.")
    md(f'<div class="ml-card"><div class="k">F&amp;O idea</div>'
       f'<div><b>{esc(f.get("headline", ""))}</b> · strike {esc(f.get("strike_text", ""))} ({esc(f.get("strike_kind", ""))})</div>'
       f'<div class="ml-sub" style="font-size:.88rem">{"Buy side → Call (CE)" if rec["side"] == "long" else "Sell side → Put (PE)"}. '
       f'Exit by the stock price: stop-loss {esc(inr(rec["stop"]))}, targets {esc(inr(rec["t1"]))} / {esc(inr(rec["t2"]))}.</div></div>')
    with st.expander("F&O details - how to take this trade"):
        for line in f.get("lines", []):
            st.markdown("• " + line)


def scorecard_view(rows, score, min_sc, title="Why - every factor checked") -> None:
    if not rows:
        return
    with st.expander(f"🧠 {title}" + (f" · score {score:.0f}/100" if score is not None and math.isfinite(score) else ""), expanded=False):
        icon = {"pass": "✅", "warn": "⚠️", "fail": "❌"}
        out = []
        for r in rows:
            pts = f"{r['pts']:.0f}/{r['max']}" if r.get("pts") is not None else "check"
            out.append({"": icon.get(r["status"], ""), "Aspect": r["aspect"], "Points": pts, "What was found": r["note"]})
        html_table(pd.DataFrame(out))
        st.caption(f"A call is issued only when every safety check passes AND the points add up to {min_sc:.0f}+ out of 100. "
                   "Points are rule-based weights, not a win probability.")
        st.caption(AD.NOT_COVERED)


def advanced_view(sym: str, tf: str, frames: dict, now: pd.Timestamp) -> None:
    done = AD.completed(frames, now)
    df = done.get(tf)
    if df is None or len(df) < LV.MIN_BARS:
        st.caption("Not enough completed candles for the detail view.")
        return
    try:
        lv = LV.analyze_levels(df, tf, daily=done.get("1d"), forming=False)
    except Exception as exc:
        st.caption(f"Detail view unavailable: {exc}")
        return
    if not lv["ok"]:
        st.caption(lv["error"])
        return
    st.markdown(lv["summary"])
    price = lv["price"]
    zones = sorted([z for z in lv["zones"] if z["dist_atr"] <= 8.0], key=lambda z: z["dist_atr"])[:10]
    zones.sort(key=lambda z: z["mid"], reverse=True)
    rows, placed = [], False
    for z in zones:
        if not placed and z["mid"] < price:
            rows.append({"": "▶", "Zone": f"{price:,.2f}", "Strength": "price now", "Why it matters": ""})
            placed = True
        icon = {"support": "S", "resistance": "R", "inside": "Z"}[z["role"]]
        rows.append({"": icon, "Zone": f"{z['low']:,.2f} - {z['high']:,.2f}", "Strength": f"{z['strength']:.0f}/100",
                     "Why it matters": "; ".join(z["why"])})
    if not placed:
        rows.append({"": "▶", "Zone": f"{price:,.2f}", "Strength": "price now", "Why it matters": ""})
    html_table(pd.DataFrame(rows))
    st.caption("S = support, R = resistance, Z = price is inside the zone. Strength 70+ strong, 50-70 moderate.")
    vol, pa = lv["volume"], lv["price_action"]
    st.markdown(f"**Volume:** {vol['summary']}")
    st.markdown(f"**Price action:** {pa['summary']}")
    ev = pa["events"][:6]
    if ev:
        html_table(pd.DataFrame([{"When": (f"{e['time']:%d %b %H:%M}" if tf != "1d" else f"{e['time']:%d %b}"),
                                  "Signal": e["name"], "Bias": e["bias"], "Quality": round(e["quality"]),
                                  "Meaning": e["note"]} for e in ev]))


def build_view(sym: str, tf: str, now: pd.Timestamp) -> dict:
    """Locked call if one is running for this symbol, otherwise a fresh decision (recorded if it passes everything)."""
    out = {"sym": sym, "tf": tf, "rec": None, "res": None, "frames": {}, "last": None}
    need = {tf, "1d", *AD.HTF.get(tf, [])}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {k: pool.submit(fetch, sym, k) for k in need}
        frames = {k: f.result() for k, f in futs.items()}
    bkeys = {AD.MARKET_TF.get(tf, "1d"), "1d"}
    bench = {k: fetch("NIFTY 50", k) for k in bkeys}
    out["frames"] = frames
    rec = journal.open_for(sym)
    if rec is not None:
        bars = frames.get(rec["tf"])
        if bars is None:
            bars = fetch(sym, rec["tf"])
            out["frames"][rec["tf"]] = bars
        J.track(rec, bars, now)
        journal.update(rec)
        if rec["state"] in J.OPEN_STATES:
            out["rec"] = rec
            return out
    res = AD.evaluate(sym, tf, frames, bench, now, float(capital), float(risk_pct),
                      journal.block_reason(sym, tf, now), float(min_score))
    out["res"] = res
    if res["action"] in ("ENTER_NOW", "PLACE_LIMIT") and res.get("plan"):
        out["rec"] = journal.issue(res["plan"], now)
    if out["rec"] is None:
        out["last"] = journal.latest_for(sym, tf)
    return out


def render_instrument(now: pd.Timestamp) -> None:
    c1, c2 = st.columns([2, 2])
    choice = c1.selectbox("Symbol", ["NIFTY 50", "BANK NIFTY"] + universe, index=0, key="t_sym")
    custom = c2.text_input("…or type any NSE symbol", value="", placeholder="e.g. DMART", key="t_custom")
    tf = st.radio("Timeframe", TF_CHOICES, index=1, horizontal=True, key="t_tf")
    sym = (custom.strip().upper() or choice)
    with st.spinner(f"Reading {sym}…"):
        v = build_view(sym, tf, now)
    rec, res = v["rec"], v["res"]
    show_tf = rec["tf"] if rec else tf
    raw = v["frames"].get(show_tf)
    if raw is None or len(raw) == 0:
        md('<div class="ml-note warn">No price data came back for this symbol. Check the NSE code (for example RELIANCE) '
           "or wait a minute - Yahoo may be busy.</div>")
        return
    live = float(raw["Close"].iloc[-1])
    daily = v["frames"].get("1d")
    chg = None
    if daily is not None and len(daily) > 1:
        chg = (float(daily["Close"].iloc[-1]) / float(daily["Close"].iloc[-2]) - 1.0) * 100.0
    sub = f"{chg:+.2f}% today · " if chg is not None else ""
    md(f'<div class="ml-h">{esc(sym)} <span class="ml-chip tf">{esc(show_tf)}</span></div>'
       f'<div class="ml-status"><b style="font-size:1.3rem">₹{live:,.2f}</b> &nbsp; {esc(sub)}last candle '
       f'{esc(raw.index[-1].strftime("%d %b %H:%M" if show_tf != "1d" else "%d %b"))}</div>')
    if rec is not None and rec["tf"] != tf:
        note(f"A call for {sym} is running on the {rec['tf']} timeframe, so that is what is shown.", "accent")

    if rec is not None:
        render_locked(rec, now)
        lines = plan_lines(rec["entry"], rec["stop"], rec["t1"], rec["t2"], rec["side"])
        atr = rec.get("atr")
    else:
        render_decision(res, v["last"])
        lines, atr = [], None
        nxt = res.get("next_check")
        if nxt is not None and res["action"] in ("WAIT", "NO_TRADE", "AVOID"):
            st.caption(f"Next check: {hm(nxt)} - when the next {tf} candle closes. Decisions use closed candles only, so this "
                       "does not flicker.")
    st.plotly_chart(trade_chart(raw, show_tf, lines, atr), config=PLOT_CONFIG)
    if rec is not None:
        st.caption("Purple = entry · red = stop-loss · green = targets. Nothing else is drawn on purpose.")
        fno_block(rec, sym)
        scorecard_view(rec.get("scorecard"), rec["score"], float(min_score))
    else:
        if res is not None and res.get("scorecard"):
            scorecard_view(res["scorecard"], res.get("score"), float(min_score), "Why no call - every factor checked")
        st.caption(AD.NOT_COVERED)
    with st.expander("🔬 Advanced details (live - may change; a locked call never does)"):
        advanced_view(sym, show_tf, v["frames"], now)
    st.caption("These rules are NOT back-tested on real market data. Paper-trade them first and keep your risk small.")


# ---- the Suggestion Box (right-hand side) ----------------------------------
def call_card(r: dict, now: pd.Timestamp) -> str:
    d = J.describe(r, now)
    buy = r["side"] == "long"
    chip = f'<span class="ml-chip {"buy" if buy else "sell"}">{"▲ BUY" if buy else "▼ SELL"}</span>'
    pnl = r["pnl_amount"] if r["state"] == "CLOSED" else J.open_pnl(r)
    det_cls = "win" if (pnl or 0) > 0 and r.get("fill_price") else "loss" if (pnl or 0) < 0 else ""
    det = esc(d["detail"])
    if pnl is not None and r.get("fill_price") is not None and r["state"] == "CLOSED":
        det = f'{esc(d["badge"].title())} · P&amp;L <b>{esc(money(pnl))}</b>'
    elif pnl is not None and r["state"] == "ACTIVE":
        det = f'Running P&amp;L <b>{esc(money(pnl))}</b>'
    f = r.get("fno") or {}
    opt = (f'<div class="opt">F&amp;O: {esc(f.get("headline", ""))} · strike {esc(f.get("strike_text", ""))}</div>' if f else "")
    return (f'<div class="ml-call"><div class="top"><span class="sym">{esc(r["symbol"])}</span>'
            f'<span class="ml-chip tf">{esc(r["tf"])}</span>{chip}<span class="ml-badge {esc(d["tone"])}">{esc(d["badge"])}</span></div>'
            f'<div class="lv">Entry <b>{inr(r["entry"])}</b> · SL <b>{inr(r["stop"])}</b> · T1 <b>{inr(r["t1"])}</b> · '
            f'T2 <b>{inr(r["t2"])}</b> · Qty {r["qty"]}</div>{opt}<div class="det {det_cls}">{det}</div>'
            f'<div class="foot">{esc(hm(r["issued_at"]))}</div></div>')


def render_box(now: pd.Timestamp) -> None:
    md('<div class="ml-h">📒 Suggestion Box</div>')
    scanner.track_if_stale(now)
    recs = journal.all()
    today = now.date()
    sel = st.date_input("Select date", value=today, max_value=today, key="box_date", format="DD/MM/YYYY")
    if isinstance(sel, (list, tuple)):
        sel = sel[0] if sel else today
    if sel is None:
        sel = today
    s = J.day_stats(recs, sel)
    wr = f"{s['win_rate']:.0f}%" if s["win_rate"] is not None else "–"
    pl = s["realised"]
    tiles([("Suggestions", f"{s['suggestions']}", f"{s['buy_calls']} buy · {s['sell_calls']} sell side"),
           ("Trades", f"{s['trades']}", f"{s['running']} running · {s['pending']} waiting"),
           ("Profit / Loss", money(pl) if s["closed"] or s["running"] else "₹0",
            f"running {money(s['unrealised'])}" if s["running"] else "closed trades only", "win" if pl > 0 else "loss" if pl < 0 else ""),
           ("Win rate", wr, f"{s['wins']} won · {s['losses']} lost" + (f" · {s['flats']} flat" if s["flats"] else ""))])
    if s["not_entered"]:
        st.caption(f"{s['not_entered']} call(s) were never triggered (expired / cancelled) - not counted as trades.")
    b1, b2 = st.columns(2)
    if b1.button("🔄 Scan now", key="scan_now"):
        with st.spinner("Scanning the watch-list…"):
            out = scanner.scan_once()
        st.caption(f"Scanned {out['scanned']} · new calls {len(out['issued'])}" + (f" · {out['errors'][0]}" if out["errors"] else ""))
    b2.caption(f"Auto-scan: {', '.join(scanner.cfg['tfs'])} on {len(scanner.cfg['symbols'])} symbols"
               + (" · market closed" if not AD.session_open(now) else ""))
    rows = [r for r in recs if J.issued_date(r) == sel]
    box = st.container(height=620)
    with box:
        if not rows:
            md('<div class="ml-note">No suggestions on this date. A call appears here only when every check passes - '
               "most of the day there is nothing to do, and that is fine.</div>")
        for r in rows:
            md(call_card(r, now))


def render_trade() -> None:
    now = J.ist_now()
    left, right = st.columns([1.75, 1], gap="large")
    with left:
        render_instrument(now)
    with right:
        render_box(now)


# --------------------------------------------------------------------------
# tab 2 - Analyze (the full engine read-out; chart kept clean)
# --------------------------------------------------------------------------
def render_analyze():
    c1, c2, c3 = st.columns([2, 2, 1])
    choice = c1.selectbox("Symbol", ["NIFTY 50", "BANK NIFTY"] + universe, index=0, key="a_sym")
    custom = c2.text_input("…or type any NSE symbol", value="", placeholder="e.g. DMART", key="a_custom")
    primary = c3.selectbox("Timeframe", TF_CHOICES + ["1wk"], index=3, key="a_tf")
    sym = custom.strip().upper() or choice
    with st.spinner(f"Loading {sym}…"):
        frames = {k: fetch(sym, k) for k in {primary, "15m", "1h", "1d", "1wk"}}
        bench = fetch("NIFTY 50", "1d")
    if len(frames.get(primary, [])) == 0:
        note(f"No {primary} data received for {sym}. Check the symbol (NSE code such as RELIANCE) - Yahoo may be busy.", "warn")
        return
    now = J.ist_now()
    done = AD.completed(frames, now)
    bench_done = AD.completed({"1d": bench}, now).get("1d")
    res = E.analyze(done, primary, None if _is_index(sym) else bench_done)
    if not res["ok"]:
        note(res["error"], "warn")
        return
    v = res["verdict"]
    cls = "buy" if v["stance"] == "BULLISH" else "sell" if v["stance"] == "BEARISH" else ""
    md(banner_html(f"{sym} · {v['stance']}", cls, "", False, v["action"]))
    st.caption(f"Based on closed candles up to {res['asof']:%d %b %H:%M} ({primary}). The Trade tab holds the actual entry / "
               "stop-loss / target calls - they are decided there and then locked.")
    mtf = res["mtf"]
    tiles([("Price", inr(res["price"]), ""), ("Market bias", f"{res['bias']['score']:+.0f}", res["bias"]["label"]),
           ("Confluence", f"{res['confidence']['score']:.0f}/100", res["confidence"]["label"]),
           ("Phase", res["phase"]["phase"].split(" (")[0], res["phase"]["sub"]),
           ("Volatility", res["volatility"]["regime"], f"ATR {inr(res['volatility']['atr_pct'])}% of price"),
           ("Timeframe alignment", f"{mtf['alignment_pct']:.0f}%" if E.isnum(mtf["alignment_pct"]) else "n/a", mtf["label"])])
    live_df = frames[primary]
    st.plotly_chart(trade_chart(live_df, primary if primary in ("5m", "15m", "1h", "1d") else "1d", []), config=PLOT_CONFIG)
    st.subheader("Why this verdict")
    conf = res["confidence"]
    st.write(f"**Agreeing:** {', '.join(conf['agree']) or 'none'}")
    st.write(f"**Conflicting:** {', '.join(conf['conflict']) or 'none'}")
    if conf["penalties"]:
        st.write("**Reduced by:** " + "; ".join(conf["penalties"]))
    with st.expander("1 · Market bias"):
        st.write(res["bias"]["summary"])
        st.write(res["trend"]["stack"])
    with st.expander("2 · Confidence"):
        st.write(conf["summary"])
        st.caption("This counts how many independent signals agree. It is not a win-rate.")
    with st.expander("3 · Verdict (bottom line)", expanded=True):
        st.write(v["summary"])
    with st.expander("4 · Trend strength across timeframes", expanded=True):
        if len(mtf["matrix"]):
            html_table(mtf["matrix"])
        else:
            st.write("Not enough data on any timeframe.")
    with st.expander("5 · Momentum"):
        st.write(res["momentum"]["summary"])
    with st.expander("6 · Market phase"):
        st.write(res["phase"]["summary"])
    with st.expander("7 · Volatility & risk"):
        vol = res["volatility"]
        st.write(vol["summary"])
    with st.expander("8 · Structure"):
        s = res["structure"]
        st.write(f"**{s['status']}** · {s['summary']}")
    with st.expander("9 · Supply / demand zones"):
        st.write(res["zones"]["summary"])
    with st.expander("10 · Timeframe alignment"):
        st.write(mtf["summary"])
    with st.expander("11 · Participation (volume)"):
        st.write(res["liquidity"]["summary"])
    with st.expander("12 · Context"):
        for line in res["context"]["lines"]:
            st.write("• " + line)


# --------------------------------------------------------------------------
# tab 3 - BTST scanner
# --------------------------------------------------------------------------
def plot_btst_chart(df: pd.DataFrame, snap: dict):
    d = df.tail(70)
    lines = [("ENTRY", snap["price"], PURPLE, "#FFFFFF", "solid"),
             ("STOP-LOSS", snap["stop"], CHART_DOWN, "#2B0A10", "dash"),
             ("TARGET 1", snap["t1"], CHART_UP, "#06281B", "dot"), ("TARGET 2", snap["t2"], CHART_UP, "#06281B", "dot")]
    return trade_chart(d, "1d", lines, None)


def render_btst():
    now_ = J.ist_now()
    is_open_ = AD.session_open(now_)
    window = now_.weekday() < 5 and (15 * 60) <= (now_.hour * 60 + now_.minute) <= (15 * 60 + 25)
    if window:
        note("It is 3:00-3:25 PM IST - the best window to scan and place BTST orders.", "good")
    elif is_open_:
        note("Market is open. BTST scores firm up near 3:00-3:25 PM IST because today's candle (and volume) is still forming.")
    else:
        note("Market is closed. Scores below use the last completed session; plan tomorrow's candidates here.")

    bench = fetch("NIFTY 50", "1d")
    if len(bench) > E.MIN_BARS:
        nb = E.analyze({"1d": AD.completed({"1d": bench}, now_).get("1d", bench)}, "1d")
        if nb["ok"]:
            b = nb["bias"]["score"]
            if b <= -25:
                note(f"Nifty trend is bearish (bias {b:+.0f}). Overnight gap-down risk is higher - consider fewer or smaller BTST trades.", "warn")
            else:
                st.caption(f"Nifty trend is {'supportive' if b >= 25 else 'neutral'} (bias {b:+.0f}).")

    c1, c2 = st.columns([1, 2])
    if c1.button("🔄 Scan now", type="primary", key="btst_scan"):
        load_universe.clear()
        with st.spinner(f"Downloading {len(universe)} stocks and scoring them… (about 20-60 seconds)"):
            data, failed = load_universe(tuple(universe))
        st.session_state["scan"] = {"data": data, "failed": failed, "time": datetime.now(IST)}
    scan = st.session_state.get("scan")
    if not scan:
        c2.caption("Tap **Scan now** to score every stock in your watch-list.")
        return
    c2.caption(f"Scanned at {scan['time']:%H:%M:%S} IST · {len(scan['data'])} stocks scored")
    if scan["failed"]:
        st.caption("No usable data (check the symbol on Yahoo): " + ", ".join(scan["failed"]))

    table = E.scan_btst(scan["data"], threshold, cost_pct)
    if len(table) == 0:
        note("Nothing could be scored. Yahoo may be rate-limiting - wait a minute and scan again.", "warn")
        return
    table["Qty"] = [E.position_size(capital, risk_pct, p, s)["qty"] for p, s in zip(table["Price"], table["Stop"])]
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
        note("No stock clears the threshold right now. That is a valid answer - no trade is a trade.")
    else:
        cols = ["Symbol", "Score", "Rating", "Price", "Day %", "RVOL", "RSI", "Stop", "T1", "T2", "R:R (T1)",
                "Next R", "Room (ATR)", "Qty", "Past signals", "Past win %", "Past avg % (net)", "Flags"]
        html_table(view[cols].head(25))
        st.caption("Past columns = how this same rule behaved on that stock over ~3 years (buy at the close, sell at the next "
                   "open, after your assumed costs). Few past signals = low reliability. Qty uses your capital and risk "
                   "settings. Next R / Room = the next resistance zone above and how many ATR of room price has before it. "
                   "BTST levels are recalculated on every scan - they are not locked like Trade-tab calls.")

    pool = view if len(view) else table
    pick = st.selectbox("Inspect a stock", list(pool["Symbol"].head(25)), key="btst_pick")
    row = table[table["Symbol"] == pick].iloc[0]
    snap, bt = row["_snap"], row["_bt"]
    st.markdown(f"### {pick} · score {snap['score']:.0f} · {snap['rating']}")
    size = E.position_size(capital, risk_pct, snap["price"], snap["stop"])
    tiles([("Buy near", inr(snap["price"]), ""), ("Stop-loss", inr(snap["stop"]), ""), ("Target 1", inr(snap["t1"]), ""),
           ("Target 2", inr(snap["t2"]), ""), ("Quantity", f"{size['qty']:,}", f"capital ₹{size['value']:,.0f}"),
           ("Max loss", f"₹{size['risk_amount']:,.0f}", f"risk {snap['risk_pct']:.2f}%")], accent_first=True)
    st.caption("Exit plan: sell at T1/T2 or by about 10:30 AM next day; honour the stop. Stops can gap - a gap-down open can "
               "fill below your stop.")
    for fl in snap["flags"]:
        st.write("⚠️ " + fl)
    html_table(pd.DataFrame({"Factor": list(E.BTST_WEIGHTS.keys()),
                             "Points": [snap["components"].get(k, 0.0) for k in E.BTST_WEIGHTS],
                             "Max": list(E.BTST_WEIGHTS.values())}))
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
**How Market Lens works**
1. Open the **Trade** tab, pick a symbol and a timeframe (5m / 15m / 1h for intraday, 1d for swing).
2. The big banner says **BUY SIDE** or **SELL SIDE** and *when*: **ENTER NOW**, **PLACE A LIMIT ORDER**, **WAIT**,
   **NO TRADE**, or **Please avoid trading, Market is unpredictable** (sideways market).
3. The plan shows **Entry, Stop-loss, Target 1, Target 2, Quantity and Max loss**. The chart draws only those four lines.
4. Once a call is issued its levels are **locked** - they never move. It stays until the stop-loss or targets are hit, it
   expires, or you drop it.
5. Every call is written into the **Suggestion Box** with the time it came, and later updated with what happened.
   Pick a date above the box to see that day's suggestions, trades, profit / loss and win-rate.

**What is checked before any call (all of it, every time)**
Market hours and data freshness · sideways market · the bigger timeframe's trend · Nifty's trend · this timeframe's
trend · strength of the support / resistance zone · a confirming candle · volume · reward:risk (at least 1.5) ·
stop distance · volatility · not chasing an extended move · your quantity. Anything failing = no call.
Not checked: news, results dates, global cues, circuit / ban lists - look at those yourself.

**Buy side / sell side and F&O**
- BUY side = the price is expected to go up: buy the stock, or buy a **Call (CE)** in F&O.
- SELL side = the price is expected to go down: sell the stock (intraday only in cash), or buy a **Put (PE)** in F&O.
- The F&O card gives the strike to pick (at-the-money for fast intraday trades, one strike in-the-money for slower ones). Strike
  gaps differ per stock and NSE revises them, so choose the nearest strike in your broker's option chain. Exit by the
  **stock's** price levels. Keep the total premium within your max-loss amount. Only option **buying** is suggested.

**How results are counted**
Half the quantity is booked at Target 1; the stop for the rest moves to the entry; the rest exits at Target 2, back at the
entry, or at the 3:15 PM square-off (intraday). If one candle touches both the stop and a target, the stop is assumed first.
"ENTER NOW" calls are assumed filled at the suggested price. Brokerage, taxes and slippage are not deducted, and the P&L is for
the stock itself (option premiums will move differently). Win-rate = winning trades ÷ finished trades.

**BTST (buy near the close, sell next morning)**
Around 3:00 PM IST open the BTST tab and tap Scan now. Read the Nifty trend line first, check the flags and the room to the next
resistance, buy near the close with the stop in the plan, and exit next morning at the targets or by about 10:30 AM.

**Be careful with**
- The rules are rule-based and **not back-tested on real data**. Paper-trade first.
- Calls are saved on the server. If the free app restarts they can be lost - use Settings → Download journal backup.
- The auto-scanner only works while the free app is awake; it cannot send phone alerts. If a call matters, open the app.
- Yahoo data is free and can lag up to ~15 minutes. Always confirm the live price in your broker before ordering.
- Gaps can jump over a stop-loss. Never risk money you cannot afford to lose.
"""
    )


# --------------------------------------------------------------------------
# page
# --------------------------------------------------------------------------
tab_t, tab_a, tab_b, tab_g = st.tabs(["🎯 Trade", "📊 Analyze", "🌙 BTST", "ℹ️ Guide"])
with tab_t:
    if live_mode and hasattr(st, "fragment"):
        st.fragment(run_every=60)(render_trade)()
    elif hasattr(st, "fragment"):
        st.fragment(render_trade)()
    else:
        render_trade()
with tab_a:
    render_analyze()
with tab_b:
    render_btst()
with tab_g:
    render_guide()

md('<div class="ml-foot">Educational Purpose Only · Market Lens is not a SEBI-registered advisor · nothing here is financial or '
   "trading advice · Stock and F&amp;O trading involve high risk.</div>")
