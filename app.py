"""
Market Lens - personal market analysis tool (Streamlit).

Run locally:  streamlit run app.py
Files:  app.py (this page) · advisor.py (decides BUY side / SELL side / wait / avoid) ·
        journal.py (freezes + tracks every call, saves to GitHub, scanner) · levels.py (support / resistance, volume,
        price action) · engine.py (trend, momentum, volatility ... + BTST scorer) · feed.py (Yahoo data) ·
        backtest.py (replays the scanner over past candles) · scan_job.py (background job for GitHub Actions)
Data: Yahoo Finance via yfinance (free, can lag ~15 min, no guarantees).
Educational use only - not investment advice.
"""
import html as _html
import io
import math
import os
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
import backtest as BT
import engine as E
import feed as FD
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
CHART_UP, CHART_DOWN = "#089981", "#F23645"      # standard green / red candles (chart sits on a white background)
LABEL_UP, LABEL_DOWN = "#067A66", "#CF2433"      # darker shades so white text on the price tags is readable
CHART_BG, CHART_GRID, CHART_TEXT = "#FFFFFF", "#E7E9EE", "#4B5563"

NIFTY50 = FD.NIFTY50
INDEX_MAP = FD.INDEX_MAP
TF_CHOICES = ["5m", "15m", "1h", "1d"]
DEFAULT_TF_INDEX = 1                    # 15m is the default timeframe everywhere
# Moving the chart is allowed (drag / pinch); it never changes a call because the call is decided from the data, not the view.
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": True, "doubleClick": "reset", "responsive": True}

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
[data-testid="stPlotlyChart"] { background:#FFFFFF; border-radius:12px; overflow:hidden; }
div[class*="st-key-cbox_"] { position:relative; }
div[class*="st-key-live_"] { position:absolute !important; right:.6rem; bottom:2.3rem; z-index:30; width:auto !important; }
div[class*="st-key-live_"] button { width:2.7rem; height:2.7rem; min-height:0 !important; padding:0 !important; border-radius:50% !important;
  background:$PURPLE !important; border:2px solid #FFFFFF !important; box-shadow:0 2px 8px rgba(0,0,0,.4); }
div[class*="st-key-live_"] button, div[class*="st-key-live_"] button * { color:#FFFFFF !important; font-size:1.3rem !important; font-weight:800 !important; line-height:1 !important; }
div[class*="st-key-live_"] button:hover { filter:brightness(1.1); }
.ml-pos { color:$MINT; font-weight:700; } .ml-neg { color:$ROSE; font-weight:700; } .ml-flat { color:$MUTED; }
.ml-bars { margin:.3rem 0 .6rem 0; }
.ml-bar-row { display:grid; grid-template-columns:7.2rem 1fr 4.2rem; align-items:center; gap:.5rem; margin:.22rem 0; font-size:.86rem; }
.ml-bar-track { background:rgba(0,0,0,.22); border-radius:6px; height:.8rem; overflow:hidden; }
.ml-bar { height:100%; border-radius:6px; } .ml-bar.pos { background:$MINT; } .ml-bar.neg { background:$ROSE; }
.ml-bar-val { text-align:right; font-variant-numeric:tabular-nums; }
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
# data layer (feed.py - one cache shared by the page, the background scanner and the job)
# --------------------------------------------------------------------------
to_yf = FD.to_yf
fetch = FD.fetch
prefetch = FD.prefetch
_history = FD._history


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


def _secret(name: str):
    """Streamlit secrets first, environment second (Streamlit Cloud also exposes secrets as environment variables)."""
    val = None
    try:
        val = st.secrets.get(name)
    except Exception:
        val = None
    val = val or os.environ.get(name)
    return str(val).strip() if val else None


@st.cache_resource(show_spinner=False)
def get_services():
    """
    Journal + background scanner + back-test store for the whole app (they survive page refreshes).
    With GITHUB_TOKEN and GITHUB_REPO in the app's Secrets, everything is also saved on the `data` branch of that GitHub
    repository - so a restart or a new deployment loses nothing. Without them it works, but only on this server's disk.
    """
    token, repo = _secret("GITHUB_TOKEN"), _secret("GITHUB_REPO")
    branch = _secret("GITHUB_BRANCH") or "data"
    remote = bt_remote = None
    if token and repo:
        api = _secret("GITHUB_API_URL") or "https://api.github.com"          # only changes for GitHub Enterprise / tests
        remote = J.GithubStore(token, repo, branch=branch, path="journal.json", api=api)
        bt_remote = J.GithubStore(token, repo, branch=branch, path="backtest.json", api=api)
    journal = J.Journal(remote=remote)
    bt_path = os.path.join(os.path.dirname(journal.path), "backtest.json")
    bt_journal = J.Journal(path=bt_path, remote=bt_remote)
    scanner = J.Scanner(journal, fetch, prefetch)
    scanner.start()
    return journal, scanner, bt_journal, BT.BacktestRunner(), {"token": bool(token), "repo": repo, "branch": branch}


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
# charts - white background, candles + the four lines that matter, nothing else
#   * the chart can be dragged / pinched like any chart app; that only changes what you SEE - calls are decided from the data
#   * the round arrow button on the chart's bottom-right corner brings it back to the live candles in one touch
# --------------------------------------------------------------------------
BARS_LIVE = {"5m": 80, "15m": 80, "1h": 90, "1d": 90, "1wk": 80}
_INTRA_LOOK = [("Live", None), ("1D", 1), ("1W", 5), ("1M", 22)]
LOOKBACKS = {"5m": _INTRA_LOOK, "15m": _INTRA_LOOK,
             "1h": [("Live", None), ("1W", 5), ("1M", 22), ("3M", 66)],
             "1d": [("Live", None), ("1M", 22), ("3M", 66), ("1Y", 250)],
             "1wk": [("Live", None), ("6M", 26), ("1Y", 52), ("3Y", 156)]}
BAR_SECONDS = {"5m": 300, "15m": 900, "1h": 3600, "1d": 86400, "1wk": 7 * 86400}


def chart_window(d: pd.DataFrame, tf: str, look: str):
    """First row of `d` that belongs in the view, plus a note when Yahoo gave fewer candles than the view asks for."""
    opts = dict(LOOKBACKS.get(tf, LOOKBACKS["1d"]))
    k = opts.get(look)
    if k is None:
        return max(0, len(d) - BARS_LIVE.get(tf, 90)), ""
    if tf in ("1d", "1wk"):
        i0 = max(0, len(d) - k)
        return i0, ("" if len(d) >= k else f"Only {len(d)} candles are available for this view.")
    days = pd.Index(d.index.normalize()).unique()
    if len(days) <= k:
        return 0, f"Yahoo only keeps about {len(days)} trading days of {tf} candles - use 1h or 1d to look further back."
    return int(d.index.searchsorted(days[-k])), ""


def trade_chart(df: pd.DataFrame, tf: str, lines, atr: float = None, look: str = "Live", uirev: str = "x"):
    """lines: [(label, price, colour, text colour, dash)]. No indicators, no zones, no volume. Returns (figure, note)."""
    d = df.tail(1800)
    i0, note_ = chart_window(d, tf, look)
    win = d.iloc[i0:]
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], showlegend=False, name="Price",
        increasing=dict(line=dict(color=CHART_UP, width=1), fillcolor=CHART_UP),
        decreasing=dict(line=dict(color=CHART_DOWN, width=1), fillcolor=CHART_DOWN)))
    ylo, yhi = float(win["Low"].min()), float(win["High"].max())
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
    half = pd.Timedelta(seconds=BAR_SECONDS.get(tf, 86400) * 0.6)
    x0, x1 = win.index[0] - half, win.index[-1] + half
    fig.update_xaxes(rangebreaks=breaks, range=[x0, x1], showgrid=True, gridcolor=CHART_GRID, color=CHART_TEXT,
                     linecolor=CHART_GRID, rangeslider_visible=False)
    fig.update_yaxes(range=[ylo, yhi], gridcolor=CHART_GRID, color=CHART_TEXT, zeroline=False, side="left")
    fig.update_layout(height=400, margin=dict(l=4, r=4, t=10, b=4), showlegend=False,
                      dragmode="pan", hovermode="x", uirevision=uirev,
                      paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG, font=dict(color=CHART_TEXT),
                      hoverlabel=dict(bgcolor="#111827", font=dict(color="#FFFFFF", size=12)))
    return fig, note_


def plan_lines(entry, stop, t1, t2, side):
    return [("ENTRY", entry, PURPLE, "#FFFFFF", "solid"),
            ("STOP-LOSS", stop, CHART_DOWN, "#FFFFFF", "dash"),
            ("TARGET 1", t1, CHART_UP, "#FFFFFF", "dot"),
            ("TARGET 2", t2, CHART_UP, "#FFFFFF", "dot")]


def show_plot(fig, key: str) -> None:
    """st.plotly_chart with a UNIQUE key (two identical charts on one page otherwise crash with DuplicateElementId)."""
    try:
        st.plotly_chart(fig, key=key, theme=None, config=PLOT_CONFIG)
    except (TypeError, ValueError):                 # very old Streamlit without key= / theme=
        st.plotly_chart(fig, config=PLOT_CONFIG)


def _go_live(ns: str) -> None:
    st.session_state[f"{ns}_look"] = "Live"
    st.session_state[f"{ns}_rev"] = st.session_state.get(f"{ns}_rev", 0) + 1


def _keyed_container(key: str):
    try:
        return st.container(key=key)
    except TypeError:
        return st.container()


def chart_block(ns: str, df: pd.DataFrame, tf: str, lines, atr, sym: str) -> None:
    """One chart with its 'look back' choices and the round LIVE arrow. `ns` keeps every chart's state and keys apart."""
    opts = [name for name, _ in LOOKBACKS.get(tf, LOOKBACKS["1d"])]
    look_key, rev_key = f"{ns}_look", f"{ns}_rev"
    st.session_state.setdefault(rev_key, 0)
    if st.session_state.get(look_key) not in opts:
        st.session_state[look_key] = "Live"
    st.radio("Look back", opts, horizontal=True, key=look_key, label_visibility="collapsed")
    look = st.session_state[look_key]
    uirev = f"{ns}|{sym}|{tf}|{look}|{st.session_state[rev_key]}"      # same text = the chart keeps wherever you moved it
    fig, wnote = trade_chart(df, tf, lines, atr, look, uirev)
    with _keyed_container(f"cbox_{ns}"):
        show_plot(fig, f"chart_{ns}")
        st.button("➜", key=f"live_{ns}", help="Back to the live candles", on_click=_go_live, args=(ns,))
    st.caption("Drag to move the chart · pinch or scroll to zoom · the round ➜ button (bottom-right) returns to live. "
               "Moving the chart never changes a call." + (f" {wnote}" if wnote else ""))


# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------
inject_css()
disclaimer_gate()
journal, scanner, bt_journal, bt_runner, STORE = get_services()
SET = journal.get_settings()                    # what was saved last time (kept on GitHub, so it survives restarts)


def _sv(name, default):
    v = SET.get(name, default)
    return default if v is None else v


def save_settings() -> None:
    """Called when the person changes a setting: writes every setting to the journal (and so to GitHub)."""
    ss = st.session_state
    try:
        get_services()[0].update_settings(
            capital=float(ss.get("s_capital", 100000)), risk_pct=float(ss.get("s_risk", 1.0)),
            min_score=int(ss.get("s_score", AD.MIN_SCORE)), live_mode=bool(ss.get("s_live", True)),
            cost_pct=float(ss.get("s_cost", 0.25)), threshold=int(ss.get("s_thr", 70)),
            scan_on=bool(ss.get("s_scan", True)), scan_tfs=list(ss.get("s_tfs") or ["15m"]),
            scan_scope=str(ss.get("s_scope", "both")))
    except Exception:
        pass


def _erase_body(kind: str) -> None:
    target = journal if kind == "journal" else bt_journal
    recs = target.all()
    done = sum(1 for r in recs if r.get("state") == "CLOSED" and r.get("fill_price") is not None)
    what = "your journal" if kind == "journal" else "the saved back-test"
    st.markdown(f"This will **permanently erase {what}**: {len(recs)} recorded call(s), {done} finished trade(s), and their "
                f"profit / loss history. It cannot be undone.")
    if kind == "journal":
        st.caption("Tip: close this box and use Settings → Download journal backup first if you may want the data later.")
    c1, c2 = st.columns(2)
    if c1.button("Yes, erase everything", type="primary", key=f"erase_yes_{kind}"):
        target.clear()
        st.session_state["flash"] = "Erased."
        st.rerun()
    if c2.button("No, keep it", key=f"erase_no_{kind}"):
        st.rerun()


def ask_erase(kind: str) -> None:
    """Popup (modal dialog) asking 'are you sure?'. Old Streamlit without dialogs falls back to a tick-box."""
    if hasattr(st, "dialog"):
        st.dialog("Erase all data?")(_erase_body)(kind)
    else:
        st.session_state[f"erase_open_{kind}"] = True


def storage_panel() -> None:
    stg = journal.storage_status()
    if stg["persistent"] and not stg["push_error"] and not stg["sync_error"]:
        saved = f" Last saved {hm(stg['last_ok'])}." if stg.get("last_ok") else ""
        note(f"💾 Your calls, watchlist and settings are saved permanently on {stg['where']} - a restart or a new deployment "
             f"will not erase them.{saved}", "good")
    elif stg["persistent"]:
        note(f"⚠️ GitHub saving has a problem: {stg['push_error'] or stg['sync_error']} Everything is still kept on this server "
             "and will be sent again when it works.", "warn")
    else:
        note("⚠️ Data is NOT permanent yet: it lives only on this free server and is lost when the app restarts. "
             "Do the 2-minute setup below to save it on your own GitHub.", "warn")
        with st.expander("How to make the data permanent (from your phone)", expanded=False):
            st.markdown(
                "1. GitHub app/website → **Settings → Developer settings → Personal access tokens → Fine-grained tokens → "
                "Generate new token**. Repository access: *Only select repositories* → your Market Lens repo. Permissions → "
                "**Contents: Read and write**. Copy the token.\n"
                "2. Streamlit Cloud → your app → **⋮ → Settings → Secrets** and paste:\n"
                "```\nGITHUB_TOKEN = \"paste-the-token\"\nGITHUB_REPO = \"your-username/your-repo\"\n```\n"
                "3. Save, then **Reboot app**. Calls are then written to a separate branch called `data` in that repository.")
    hb = journal.job_heartbeat
    if journal.job_alive():
        st.caption(f"⏱ Background job (GitHub Actions) last ran at {hm(hb)} - calls are found even when this page is closed.")
    elif hb:
        st.caption(f"⏱ Background job last ran {hm(hb)} on {J._ts(hb):%d %b}. It runs every 10 minutes on market days; "
                   "GitHub can delay it.")
    else:
        st.caption("⏱ Background job has not run yet - see the Guide tab → 'Keep it running when the page is closed'.")
    if STORE.get("token") and not STORE.get("repo"):
        st.caption("GITHUB_TOKEN is set but GITHUB_REPO is missing in Secrets.")


md('<div class="ml-brand"><svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#8B5CF6" stroke-width="2.4" '
   'stroke-linecap="round"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5 21 21"/>'
   '<path d="M7.5 12.5l2-2.2 1.6 1.5 2.4-3" stroke="#E8DCC4" stroke-width="1.8"/></svg>'
   '<span class="ml-name">Market <b>Lens</b></span></div>'
   '<div class="ml-tag">See the trade, not the chart.</div>')

_flash = st.session_state.pop("flash", None)
if _flash:
    st.success(_flash)

with st.expander("⚙️ Settings", expanded=False):
    storage_panel()
    c1, c2 = st.columns(2)
    capital = c1.number_input("Capital (₹)", min_value=1000, value=int(_sv("capital", 100000)), step=5000, key="s_capital",
                              on_change=save_settings)
    risk_pct = c2.number_input("Risk per trade (% of capital)", min_value=0.1, max_value=5.0,
                               value=float(_sv("risk_pct", 1.0)), step=0.1, key="s_risk", on_change=save_settings)
    c3, c4 = st.columns(2)
    min_score = c3.slider("Minimum confidence score for a call", min_value=60, max_value=85,
                          value=min(85, max(60, int(_sv("min_score", AD.MIN_SCORE)))), step=1, key="s_score", on_change=save_settings)
    cost_pct = c4.number_input("Assumed round-trip cost (%) - BTST only", min_value=0.0, max_value=2.0,
                               value=float(_sv("cost_pct", 0.25)), step=0.05, key="s_cost", on_change=save_settings)
    threshold = st.slider("BTST score threshold", min_value=50, max_value=90, value=min(90, max(50, int(_sv("threshold", 70)))),
                          step=5, key="s_thr", on_change=save_settings)
    scan_on = st.checkbox("Auto-scanner ON (finds and records calls by itself)", value=bool(_sv("scan_on", True)), key="s_scan",
                          on_change=save_settings)
    scan_tfs = st.multiselect("Scanner timeframes", TF_CHOICES, default=[t for t in _sv("scan_tfs", ["15m"]) if t in TF_CHOICES] or ["15m"],
                              key="s_tfs", on_change=save_settings)
    _scopes = list(FD.SCAN_SCOPES)
    scan_scope = st.selectbox("What the scanner watches", _scopes, index=_scopes.index(_sv("scan_scope", "both")) if _sv("scan_scope", "both") in _scopes else 0,
                              format_func=lambda k: FD.SCAN_SCOPES[k], key="s_scope", on_change=save_settings)
    st.caption("More timeframes / symbols = more Yahoo requests. 15m on the Nifty 50 is a good start. "
               "The background job on GitHub uses these same settings.")
    st.markdown("**Journal backup**")
    st.download_button("⬇️ Download journal backup", data=journal.export_text(), file_name="market_lens_journal.json",
                       mime="application/json", key="dl_backup")
    up = st.file_uploader("Restore from a backup file", type=["json"], key="restore_file")
    if up is not None and st.button("Restore calls from this file", key="restore_btn"):
        try:
            added = journal.import_text(up.getvalue().decode("utf-8"))
            st.success(f"Restored {added} call(s).")
        except Exception as exc:
            st.error(f"That file could not be read: {exc}")
    if st.button("🗑️ Erase journal…", key="wipe_btn"):
        ask_erase("journal")
    if st.session_state.get("erase_open_journal"):          # only for very old Streamlit (no popup support)
        if st.checkbox("Yes, erase everything", key="wipe_chk") and st.button("Erase now", key="wipe_now"):
            journal.clear()
            st.session_state["erase_open_journal"] = False
            st.rerun()
    if journal.load_error:
        st.caption(journal.load_error)

wl_list = journal.get_watchlist() or []
universe = FD.scan_universe(scan_scope, wl_list)
scanner.configure(enabled=bool(scan_on), symbols=universe, tfs=[t for t in (scan_tfs or ["15m"])],
                  capital=float(capital), risk_pct=float(risk_pct), min_score=float(min_score))
scanner.start()

_now0 = J.ist_now()
_open = AD.session_open(_now0)
_sc = scanner.status
_by_job = journal.job_alive()
_stg0 = journal.storage_status()
md(f'<div class="ml-status"><span class="ml-dot {"on" if _open else ""}"></span><b>{"Market OPEN" if _open else "Market CLOSED"}</b>'
   f' · IST {esc(f"{_now0:%a %d %b %H:%M}")} · Auto-scan <b>{"by background job" if (_by_job and scan_on) else "running" if (scanner.alive() and scan_on) else "off"}</b>'
   + (f' (last {esc(hm(_sc["last_scan"]))})' if (_sc.get("last_scan") is not None and not _by_job) else "")
   + (' · <b>💾 saved</b>' if (_stg0["persistent"] and not _stg0["push_error"]) else ' · <b>⚠️ not permanent</b>')
   + " · Yahoo data can lag ~15 min</div>")
live_mode = st.checkbox("🔴 Live refresh every 60 s (Trade tab)", value=bool(_sv("live_mode", True)), key="s_live", on_change=save_settings)


def symbol_options() -> list:
    base = ["NIFTY 50", "BANK NIFTY"] + [s for s in wl_list if s not in ("NIFTY 50", "BANK NIFTY")]
    return base + [s for s in FD.NIFTY50 if s not in base]


# ---- numbers every trader asks for: win rate, profit factor, expectancy, max drawdown -----------------------------
def equity_chart(perf: dict, ns: str) -> None:
    ys = perf["curve"]
    if len(ys) < 2:
        return
    fig = go.Figure(go.Scatter(x=list(range(1, len(ys) + 1)), y=ys, mode="lines", line=dict(color=PURPLE, width=2.4),
                               fill="tozeroy", fillcolor="rgba(139,92,246,.12)",
                               hovertemplate="after trade %{x}: ₹%{y:,.0f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color="#9CA3AF", width=1))
    fig.update_layout(height=230, margin=dict(l=4, r=4, t=8, b=24), showlegend=False, dragmode=False,
                      paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG, font=dict(color=CHART_TEXT),
                      xaxis=dict(title="trade number", gridcolor=CHART_GRID, color=CHART_TEXT),
                      yaxis=dict(gridcolor=CHART_GRID, color=CHART_TEXT, tickprefix="₹"))
    show_plot(fig, f"equity_{ns}")


def performance_view(recs: list, ns: str, with_curve: bool = True) -> dict:
    """Win rate, profit factor, expectancy and max drawdown for the finished trades in `recs`."""
    p = J.performance(recs, float(capital))
    if p["trades"] == 0:
        note("No finished trades yet, so there is nothing to measure. These numbers appear after the first trade closes.")
        return p
    pf = p["profit_factor"]
    pf_txt = "no loss yet" if (pf is not None and math.isinf(pf)) else (f"{pf:.2f}" if pf is not None else "–")
    pf_tone = "win" if (pf is not None and pf > 1.0) else "loss" if (pf is not None and pf < 1.0) else ""
    ex, exr = p["expectancy"], p["expectancy_r"]
    dd_sub = f"{p['max_dd_pct']:.1f}% of capital" if p.get("max_dd_pct") is not None else "biggest fall from a peak"
    tiles([("Win rate", f"{p['win_rate']:.0f}%", f"{p['wins']} won · {p['losses']} lost · {p['flats']} flat of {p['trades']}"),
           ("Profit factor", pf_txt, p["pf_note"] or "money won ÷ money lost", pf_tone),
           ("Expectancy", money(ex), (f"{exr:+.2f}R per trade" if exr is not None else "per trade"),
            "win" if (ex or 0) > 0 else "loss" if (ex or 0) < 0 else ""),
           ("Max drawdown", f"-₹{p['max_dd']:,.0f}" if p["max_dd"] else "₹0", dd_sub, "loss" if p["max_dd"] else ""),
           ("Net profit / loss", money(p["net"]), f"{p['trades']} trades", "win" if p["net"] > 0 else "loss" if p["net"] < 0 else ""),
           ("Average win / loss", f"{money(p['avg_win'])} / {money(p['avg_loss'])}" if (p["avg_win"] is not None and p["avg_loss"] is not None) else "–",
            (f"win is {p['payoff']:.2f}x the loss" if p["payoff"] else "")),
           ("Worst losing streak", f"{p['max_losing_streak']}", "trades lost in a row")])
    if p["trades"] < 30:
        note(f"Only {p['trades']} finished trade(s) so far. Win rate and profit factor are NOT reliable below about 30 trades - "
             "treat them as a first look, not a verdict.")
    if with_curve:
        equity_chart(p, ns)
    with st.expander("What do these numbers mean?"):
        st.markdown(
            "- **Win rate** = winning trades ÷ finished trades. A high win rate alone proves nothing - small wins and big losses can still lose money.\n"
            "- **Profit factor** = total money won ÷ total money lost. Above 1 = profitable overall; 1.5+ is decent; below 1 = losing.\n"
            "- **Expectancy** = average profit or loss per trade (also in R, where 1R = the money risked on that trade). Positive = the rules paid on average.\n"
            "- **Max drawdown** = the biggest fall from a profit peak to the next low. It tells you how much pain to expect.\n"
            "Brokerage, taxes and slippage are not deducted.")
    return p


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
    choice = c1.selectbox("Symbol", symbol_options(), index=0, key="t_sym")
    custom = c2.text_input("…or type any NSE symbol", value="", placeholder="e.g. DMART", key="t_custom")
    tf = st.radio("Timeframe", TF_CHOICES, index=DEFAULT_TF_INDEX, horizontal=True, key="t_tf")
    sym = (custom.strip().upper() or choice)
    in_wl = sym in wl_list
    if st.button("★ In your watchlist - tap to remove" if in_wl else "☆ Add to watchlist", key="t_wl"):
        journal.set_watchlist([s for s in wl_list if s != sym] if in_wl else wl_list + [sym])
        st.rerun()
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
    chart_block("trade", raw, show_tf, lines, atr, sym)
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
               + (" · by the background job" if journal.job_alive() else "")
               + (" · market closed" if not AD.session_open(now) else ""))
    with st.expander("📈 Overall performance - all days", expanded=True):
        performance_view([r for r in recs if r.get("source", "live") == "live"], "live")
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
    choice = c1.selectbox("Symbol", symbol_options(), index=0, key="a_sym")
    custom = c2.text_input("…or type any NSE symbol", value="", placeholder="e.g. DMART", key="a_custom")
    primary = c3.selectbox("Timeframe", TF_CHOICES + ["1wk"], index=DEFAULT_TF_INDEX, key="a_tf")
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
    chart_block("analyze", frames[primary], primary, [], None, sym)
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
def btst_lines(snap: dict):
    return plan_lines(snap["price"], snap["stop"], snap["t1"], snap["t2"], "long")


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

    show_all = st.checkbox("Show all stocks (not only score ≥ threshold)", value=False, key="btst_all")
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
    bt_tf = st.radio("Chart timeframe", TF_CHOICES, index=DEFAULT_TF_INDEX, horizontal=True, key="btst_tf")
    cdf = scan["data"][pick] if bt_tf == "1d" else fetch(pick, bt_tf)
    if cdf is None or len(cdf) < 10:
        cdf, bt_tf = scan["data"][pick], "1d"
        st.caption("No intraday candles came back for this stock, so the daily chart is shown.")
    chart_block("btst", cdf, bt_tf, btst_lines(snap), None, pick)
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
# tab 4 - Market (Nifty, Bank Nifty and the sectors)
# --------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def load_market():
    return FD.performance_table(FD.MARKET_INDICES), FD.performance_table(FD.SECTOR_INDICES), datetime.now(IST)


def _num(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def pct_html(v) -> str:
    v = _num(v)
    if v is None:
        return '<span class="ml-flat">–</span>'
    cls = "ml-pos" if v > 0.005 else "ml-neg" if v < -0.005 else "ml-flat"
    return f'<span class="{cls}">{v:+.2f}%</span>'


def perf_rows_html(df: pd.DataFrame, cols=("Day %", "1W %", "1M %", "3M %")) -> None:
    head = "<th>Name</th><th>Price</th>" + "".join(f"<th>{esc(c.replace(' %', ''))}</th>" for c in cols)
    rows = []
    for _, r in df.iterrows():
        price = _num(r["Price"])
        rows.append(f"<tr><td>{esc(r['Name'])}</td><td>{esc(inr(price)) if price is not None else 'no data'}</td>"
                    + "".join(f"<td>{pct_html(r[c])}</td>" for c in cols) + "</tr>")
    md(f'<div class="ml-scroll"><table class="ml-table"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def bars_html(df: pd.DataFrame, col: str) -> None:
    vals = [(r["Name"], _num(r[col])) for _, r in df.iterrows()]
    vals = [(n, v) for n, v in vals if v is not None]
    if not vals:
        return
    top = max(abs(v) for _, v in vals) or 1.0
    rows = []
    for n, v in sorted(vals, key=lambda x: x[1], reverse=True):
        rows.append(f'<div class="ml-bar-row"><div>{esc(n)}</div><div class="ml-bar-track"><div class="ml-bar {"pos" if v >= 0 else "neg"}" '
                    f'style="width:{max(3.0, abs(v) / top * 100):.0f}%"></div></div><div class="ml-bar-val">{pct_html(v)}</div></div>')
    md('<div class="ml-bars">' + "".join(rows) + "</div>")


def render_market() -> None:
    c1, c2 = st.columns([1, 3])
    if c1.button("🔄 Refresh", key="mk_refresh"):
        load_market.clear()
    with st.spinner("Reading the indices from Yahoo…"):
        idx, sec, at = load_market()
    if idx["Price"].isna().all() and sec["Price"].isna().all():
        load_market.clear()
        note("Yahoo did not return any index data right now (it may be busy or rate-limiting). Tap Refresh in a minute.", "warn")
        return
    c2.caption(f"As of {at:%H:%M} IST · index data from Yahoo can lag ~15 minutes · refreshed every 5 minutes")
    items = []
    for _, r in idx.iterrows():
        price, day = _num(r["Price"]), _num(r["Day %"])
        if price is None:
            items.append((r["Name"], "n/a", "no data from Yahoo", ""))
            continue
        vix = "VIX" in r["Name"]
        tone = "" if day is None else ("loss" if (day > 0) == vix else "win") if abs(day) > 0.005 else ""
        items.append((r["Name"], inr(price), "" if day is None else f"{day:+.2f}% today", tone))
    tiles(items)
    day = [v for v in (_num(x) for x in sec["Day %"]) if v is not None]
    if day:
        ups = sum(1 for v in day if v > 0)
        best = sec.loc[sec["Day %"].astype(float).idxmax(), "Name"] if len(day) else "-"
        worst = sec.loc[sec["Day %"].astype(float).idxmin(), "Name"] if len(day) else "-"
        note(f"{ups} of {len(day)} sectors are up today. Strongest: {best}. Weakest: {worst}. "
             "Sectors moving together with Nifty is a healthy trend; a lone sector moving is a rotation - be careful.", "accent")
    st.markdown("#### Sector performance")
    per = st.radio("Show", ["Today", "1 week", "1 month", "3 months"], horizontal=True, key="mk_period")
    col = {"Today": "Day %", "1 week": "1W %", "1 month": "1M %", "3 months": "3M %"}[per]
    bars_html(sec, col)
    with st.expander("Full table - indices and sectors", expanded=False):
        perf_rows_html(idx)
        st.write("")
        perf_rows_html(sec.sort_values("Day %", ascending=False, na_position="last"))
    miss = [n for n, p in zip(sec["Name"], sec["Price"]) if _num(p) is None]
    if miss:
        st.caption("No data from Yahoo right now for: " + ", ".join(miss) + " (Yahoo sometimes drops an index).")
    st.caption("Day = vs the previous close · 1W = 5 trading days · 1M = 21 · 3M = 63. These are only a map of the market - "
               "they do not create calls by themselves.")


# --------------------------------------------------------------------------
# tab 5 - Watchlist
# --------------------------------------------------------------------------
def render_watchlist() -> None:
    md('<div class="ml-h">⭐ Your watchlist</div>')
    wl = journal.get_watchlist() or []
    st.caption(f"The scanner currently watches {len(universe)} symbols (Settings → What the scanner watches). "
               "Symbols you add here are scanned in the background too, and they appear first in the Trade and Analyze lists.")
    with st.form("wl_form", clear_on_submit=True):
        raw_in = st.text_input("Add NSE symbol(s)", placeholder="e.g. DMART, PIDILITIND (comma separated)", key="wl_new")
        add = st.form_submit_button("Add to watchlist")
    if add and raw_in.strip():
        good, bad = [], []
        for s in raw_in.replace("\n", ",").split(","):
            s = s.strip().upper()
            if not s or s in wl or s in good:
                continue
            try:
                ok = len(fetch(s, "1d")) >= 30
            except Exception:
                ok = False
            (good if ok else bad).append(s)
        if good:
            journal.set_watchlist(wl + good)
            st.success("Added: " + ", ".join(good))
        if bad:
            st.error("No Yahoo data for: " + ", ".join(bad) + " - check the NSE code (for example RELIANCE).")
        if good:
            st.rerun()
    b1, b2 = st.columns(2)
    if b1.button("➕ Add all Nifty 50", key="wl_n50"):
        journal.set_watchlist(wl + [s for s in FD.NIFTY50 if s not in wl])
        st.rerun()
    if b2.button("Clear watchlist", key="wl_clear", disabled=not wl):
        journal.set_watchlist([])
        st.rerun()
    if not wl:
        note("Your watchlist is empty. Add symbols above, or tap ☆ Add to watchlist on the Trade tab.")
        return
    with st.spinner("Reading prices…"):
        try:
            prefetch(wl, ["1d"])
        except Exception:
            pass
        rows = []
        for s in wl:
            try:
                df = fetch(s, "1d")
            except Exception:
                df = None
            price = day = wk = None
            if df is not None and len(df) > 6:
                c = df["Close"].astype(float)
                price = float(c.iloc[-1])
                day = (c.iloc[-1] / c.iloc[-2] - 1.0) * 100.0
                wk = (c.iloc[-1] / c.iloc[-6] - 1.0) * 100.0
            rec = journal.open_for(s)
            status = "–"
            if rec is not None:
                dsc = J.describe(rec, J.ist_now())
                status = f"{'▲ BUY' if rec['side'] == 'long' else '▼ SELL'} {rec['tf']} · {dsc['badge']}"
            rows.append((s, price, day, wk, status))
    head = "<th>Symbol</th><th>Price</th><th>Today</th><th>1 week</th><th>Call</th>"
    body = "".join(f"<tr><td><b>{esc(s)}</b></td><td>{esc(inr(p)) if p is not None else 'no data'}</td><td>{pct_html(d)}</td>"
                   f"<td>{pct_html(w)}</td><td>{esc(stt)}</td></tr>" for s, p, d, w, stt in rows)
    md(f'<div class="ml-scroll"><table class="ml-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')
    gone = st.multiselect("Remove from watchlist", wl, key="wl_remove")
    if st.button("Remove selected", key="wl_rm", disabled=not gone):
        journal.set_watchlist([s for s in wl if s not in gone])
        st.rerun()
    st.caption("A call appears in the Suggestion Box only when every check passes - a symbol with no call just means 'nothing to do'.")


# --------------------------------------------------------------------------
# tab 6 - Back-test (what would these rules have done over the last months?)
# --------------------------------------------------------------------------
BT_DEFAULT = ["RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "SBIN", "ITC", "LT", "AXISBANK", "BHARTIARTL"]


def _bt_done(res: dict) -> None:
    bt_journal.replace_all(res["records"])
    bt_journal.update_settings(last_run={
        "finished": J.ist_now(), "params": res["params"], "evaluated": res["evaluated"], "steps": res["steps"],
        "days": res["days"], "elapsed_s": res["elapsed_s"], "errors": res["errors"][:5], "coverage": res["coverage"],
        "stopped": res["stopped"], "missing": res.get("missing", [])})


def group_table(recs: list, key: str, label: str) -> pd.DataFrame:
    groups: dict = {}
    for r in recs:
        groups.setdefault(r.get(key, "?"), []).append(r)
    rows = []
    for g, rs in groups.items():
        p = J.performance(rs, float(capital))
        if p["trades"] == 0:
            continue
        pf = p["profit_factor"]
        rows.append({label: g, "Trades": p["trades"], "Win rate": f"{p['win_rate']:.0f}%",
                     "Profit factor": "no loss" if (pf is not None and math.isinf(pf)) else (f"{pf:.2f}" if pf is not None else "–"),
                     "Expectancy": money(p["expectancy"]), "Net P&L": money(p["net"]), "_n": p["net"]})
    rows.sort(key=lambda d: d["_n"], reverse=True)
    for d in rows:
        d.pop("_n")
    return pd.DataFrame(rows)


def render_backtest() -> None:
    md('<div class="ml-h">🧪 Back-test</div>')
    st.caption("Replays the SAME rules the live scanner uses over past candles, one step at a time, using only candles that had "
               "already closed at each moment (no peeking ahead). Calls and results are saved here separately from your live journal.")
    running = bt_runner.running()
    stat = dict(bt_runner.status)
    with st.expander("⚙️ What to test", expanded=not running and not bt_journal.all()):
        opts = list(dict.fromkeys(BT_DEFAULT + wl_list + FD.NIFTY50))
        default = [s for s in (wl_list[:10] if wl_list else BT_DEFAULT) if s in opts]
        syms = st.multiselect("Stocks", opts, default=default, key="bt_syms", disabled=running)
        tfs = st.multiselect("Timeframes", ["1d", "1h", "15m", "5m"], default=["1h", "1d"], key="bt_tfs", disabled=running)
        months = st.select_slider("How far back (months)", [1, 2, 3, 6], value=6, key="bt_months", disabled=running)
        st.caption("Yahoo's free data: 1d goes back years, 1h about 2 years, but **15m and 5m only about 60 days**. So a 6-month "
                   "test is complete for 1h and 1d; for 15m / 5m it covers only the last ~2 months. "
                   "Time: about 1-2 minutes per stock for 1h + 1d (more with 15m / 5m). Keep the page open while it runs.")
    c1, c2 = st.columns(2)
    if c1.button("▶ Run back-test", type="primary", key="bt_run", disabled=running or not syms or not tfs):
        params = {"symbols": list(syms), "tfs": list(tfs), "months": int(months), "capital": float(capital),
                  "risk_pct": float(risk_pct), "min_score": float(min_score)}
        if bt_runner.start(FD.history_many, params, _bt_done):
            st.session_state["bt_was_running"] = True
            st.rerun()
    if c2.button("■ Stop", key="bt_stop", disabled=not running):
        bt_runner.stop()
    if running:
        tot = stat.get("total") or 0
        st.progress(min(1.0, (stat.get("done", 0) / tot)) if tot else 0.02)
        st.caption(f"{stat.get('message', '')}" + (f" ({stat.get('done', 0)}/{tot} steps)" if tot else ""))
    elif st.session_state.pop("bt_was_running", False):
        st.rerun()                                    # finished: redraw the page with the results (and stop the 3-second refresh)
    if stat.get("state") == "error":
        note(f"The back-test failed: {stat.get('error')}", "warn")
    recs = bt_journal.all()
    last = bt_journal.get_settings().get("last_run") or {}
    if not recs and not running:
        note("No back-test saved yet. Choose stocks and tap Run back-test.")
        return
    if last:
        pr = last.get("params", {})
        st.caption(f"Last run: {J._ts(last.get('finished')):%d %b %Y %H:%M} · {pr.get('start')} → {pr.get('end')} · "
                   f"{len(pr.get('symbols', []))} stocks · {', '.join(pr.get('tfs', []))} · {last.get('steps', 0):,} steps · "
                   f"took {last.get('elapsed_s', 0):.0f}s" + (" · stopped early" if last.get("stopped") else ""))
        cov = last.get("coverage") or {}
        if cov:
            st.caption("Candles actually available: " + "; ".join(f"{k}: {v['from']} → {v['to']}" for k, v in cov.items()))
        if last.get("missing"):
            st.caption("No Yahoo data for: " + ", ".join(last["missing"]))
    if not recs:
        return
    performance_view(recs, "bt")
    t1, t2 = group_table(recs, "tf", "Timeframe"), group_table(recs, "symbol", "Stock")
    if len(t1):
        st.markdown("**By timeframe**")
        html_table(t1)
    if len(t2):
        st.markdown("**By stock**")
        html_table(t2)
    closed = [r for r in recs if r.get("state") == "CLOSED" and r.get("fill_price") is not None]
    closed.sort(key=lambda r: r.get("issued_at") or "", reverse=True)
    if closed:
        with st.expander(f"All {len(closed)} finished trades (latest first)", expanded=False):
            html_table(pd.DataFrame([{"Date": f"{J._ts(r['issued_at']):%d %b %H:%M}", "Stock": r["symbol"], "TF": r["tf"],
                                      "Side": "BUY" if r["side"] == "long" else "SELL", "Entry": r["entry"], "Stop": r["stop"],
                                      "Exit": r.get("exit_price"), "Result": (r.get("result") or "").title(),
                                      "P&L": money(r.get("pnl_amount")),
                                      "R": f"{r['r_multiple']:+.2f}" if r.get("r_multiple") is not None else "–"} for r in closed]), max_rows=200)
            csv = pd.DataFrame([{"date": r["issued_at"], "symbol": r["symbol"], "tf": r["tf"], "side": r["side"], "entry": r["entry"],
                                 "stop": r["stop"], "t1": r["t1"], "t2": r["t2"], "exit": r.get("exit_price"),
                                 "result": r.get("result"), "pnl": r.get("pnl_amount"), "r": r.get("r_multiple")}
                                for r in closed]).to_csv(index=False)
            st.download_button("⬇️ Download trades (CSV)", data=csv, file_name="market_lens_backtest.csv", mime="text/csv", key="bt_csv")
    note("How far to trust this: it is the rules run on Yahoo's free candles. No brokerage, taxes or slippage; today's Nifty 50 list "
         "is used for the past (stocks that fell out are missing - this flatters results); entries assume you got the suggested "
         "price. A good back-test does not promise future profit, and fewer than ~30 trades proves little. Use it to compare "
         "settings and to see how bad a bad patch can get (max drawdown).", "accent")
    if st.button("🗑️ Clear saved back-test…", key="bt_wipe"):
        ask_erase("backtest")


# --------------------------------------------------------------------------
# tab 7 - guide
# --------------------------------------------------------------------------
def render_guide():
    st.markdown(
        """
**How Market Lens works**
1. Open the **Trade** tab, pick a symbol and a timeframe (5m / 15m / 1h for intraday, 1d for swing). 15m is the default everywhere.
2. The big banner says **BUY SIDE** or **SELL SIDE** and *when*: **ENTER NOW**, **PLACE A LIMIT ORDER**, **WAIT**,
   **NO TRADE**, or **Please avoid trading, Market is unpredictable** (sideways market).
3. The plan shows **Entry, Stop-loss, Target 1, Target 2, Quantity and Max loss**. The chart draws only those four lines.
4. Once a call is issued its levels are **locked** - they never move. It stays until the stop-loss or targets are hit, it
   expires, or you drop it.
5. Every call is written into the **Suggestion Box** with the time it came, and later updated with what happened.
   Pick a date above the box to see that day's suggestions, trades, profit / loss and win-rate. Under it you also get the
   overall **win rate, profit factor, expectancy and max drawdown**.

**Moving the chart**
Drag the chart to look at older candles, pinch (or scroll the mouse wheel) to zoom, or tap **1D / 1W / 1M** above it. Moving the
chart only changes what you see - the call is decided from the data and is never changed by where the chart is. The round **➜**
button on the chart's bottom-right corner takes you back to the live candles in one touch. On a phone, touch the page just outside
the chart to scroll the page itself.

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
the stock itself (option premiums will move differently).
- **Win rate** = winning trades ÷ finished trades · **Profit factor** = money won ÷ money lost (above 1 = profitable) ·
  **Expectancy** = average profit or loss per trade · **Max drawdown** = the biggest fall from a profit peak.

**Market and Watchlist**
The **Market** tab shows Nifty 50, Bank Nifty, Financial Services, Midcap and the VIX, plus sector performance (today / 1 week /
1 month / 3 months). The **Watchlist** tab keeps your own symbols (also ☆ on the Trade tab); they are scanned in the background and
listed first in the symbol lists.

**Back-test**
The Back-test tab replays the same rules over the last 1-6 months of past candles and records every call it would have made, with
the same win rate / profit factor / expectancy / drawdown numbers. Yahoo gives only ~60 days of 15m and 5m candles, so for 6 months
use 1h and 1d. It is an estimate, not a promise.

**BTST (buy near the close, sell next morning)**
Around 3:00 PM IST open the BTST tab and tap Scan now. Read the Nifty trend line first, check the flags and the room to the next
resistance, buy near the close with the stop in the plan, and exit next morning at the targets or by about 10:30 AM.

**Saving your data (so a restart erases nothing)**
Calls, watchlist and settings are saved to a private branch called `data` in your own GitHub repository once you add `GITHUB_TOKEN`
and `GITHUB_REPO` in the Streamlit app's Secrets (Settings → "How to make the data permanent"). The status line at the top says
**💾 saved** when it works and **⚠️ not permanent** when it does not.

**Keep it running when the page is closed**
A free Streamlit app sleeps when nobody opens it, so it cannot scan by itself. The file `.github/workflows/market-lens-scan.yml`
makes GitHub run `scan_job.py` every 10 minutes on market days: it finds calls, records them and follows running calls to the
target or stop-loss, then saves to the same `data` branch. Open the page any time and everything is already there. GitHub's timer can
be a few minutes late, and Yahoo may sometimes refuse a GitHub server - the Settings panel shows when the job last ran.

**Be careful with**
- The rules are rule-based. Run the Back-test and paper-trade before using real money.
- Yahoo data is free and can lag up to ~15 minutes. Always confirm the live price in your broker before ordering.
- Gaps can jump over a stop-loss. Never risk money you cannot afford to lose.
"""
    )


# --------------------------------------------------------------------------
# page
# --------------------------------------------------------------------------
def in_fragment(fn, every=None) -> None:
    """Run a tab inside a fragment so touching a chart or a button there does not redo the whole page."""
    if hasattr(st, "fragment"):
        (st.fragment(run_every=every)(fn) if every else st.fragment(fn))()
    else:
        fn()


tab_t, tab_a, tab_b, tab_m, tab_w, tab_bt, tab_g = st.tabs(
    ["🎯 Trade", "📊 Analyze", "🌙 BTST", "🏛️ Market", "⭐ Watchlist", "🧪 Back-test", "ℹ️ Guide"])
with tab_t:
    in_fragment(render_trade, 60 if live_mode else None)
with tab_a:
    in_fragment(render_analyze)
with tab_b:
    in_fragment(render_btst)
with tab_m:
    in_fragment(render_market)
with tab_w:
    in_fragment(render_watchlist)
with tab_bt:
    in_fragment(render_backtest, 3 if bt_runner.running() else None)
with tab_g:
    render_guide()

md('<div class="ml-foot">Educational Purpose Only · Market Lens is not a SEBI-registered advisor · nothing here is financial or '
   "trading advice · Stock and F&amp;O trading involve high risk.</div>")
