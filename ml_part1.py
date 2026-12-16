"""
Market Lens - personal market analysis tool (Streamlit).

Run locally:  streamlit run app.py
Files:  app.py (this page) · advisor.py (decides BUY side / SELL side / wait / avoid) ·
        journal.py (freezes + tracks every call, saves to GitHub, scanner) · levels.py (support / resistance, volume,
        price action) · engine.py (trend, momentum, volatility ... + BTST scorer) · feed.py (Yahoo data) ·
        backtest.py (replays the scanner over past candles) · scan_job.py (background job for GitHub Actions) ·
        daystate.py (choppy-day test, volume spread, day support / resistance) · preopen.py (pre-open status)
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
import btst as BTS
import daystate as DS
import engine as E
import feed as FD
import journal as J
import levels as LV
import preopen as PO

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
.ml-sec { display:flex; align-items:center; gap:.5rem; margin:1rem 0 .3rem 0; font-weight:800; font-size:1rem; }
.ml-sec .n { border-radius:999px; padding:.05rem .6rem; font-size:.78rem; background:$PURPLE; color:#fff !important; }
.ml-sec.act .n { background:$MINT; color:#0F2A1A !important; }
.ml-sec.wait .n { background:transparent; border:1px solid $PURPLE; color:$SAND !important; }
.ml-sec.done .n { background:rgba(232,220,196,.25); color:$SAND !important; }
.ml-sec.skip .n { background:rgba(232,220,196,.12); color:$MUTED !important; }
.ml-call.act { border-left:5px solid $MINT; } .ml-call.wait { border-left:5px dashed $PURPLE; }
.ml-call.skip { opacity:.75; }
.ml-call .tm { font-size:.8rem; color:$MUTED; margin-top:.25rem; line-height:1.5; }
.ml-call .tm b { color:$SAND; }
table.ml-table tr.rs td:first-child { color:$ROSE; font-weight:800; } table.ml-table tr.sp td:first-child { color:$MINT; font-weight:800; }
table.ml-table tr.px td { background:rgba(139,92,246,.28); font-weight:800; }
table.ml-table tr.old td { opacity:.55; }
.ml-warnbox { border:2px solid $ROSE; background:rgba(242,139,130,.12); border-radius:12px; padding:.7rem .9rem; margin:.4rem 0 .8rem 0; }
.ml-warnbox .t { font-weight:900; font-size:1.05rem; }
.ml-warnbox ul { margin:.3rem 0 0 0; padding-left:1.1rem; font-size:.88rem; }
.ml-fno { margin-top:.55rem; font-size:1.3rem; font-weight:900; line-height:1.25; }
.ml-fno span { font-size:.85rem; font-weight:600; opacity:.85; }
.ml-idx { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:.6rem; margin:.3rem 0 .8rem 0; }
.ml-idx .c { background:$GREEN_UP; border:1px solid rgba(232,220,196,.2); border-radius:12px; padding:.6rem .8rem; }
.ml-idx .c.buy { border-left:5px solid $MINT; } .ml-idx .c.sell { border-left:5px solid $ROSE; } .ml-idx .c.avoid { border-left:5px solid $MUTED; }
.ml-idx .n { font-weight:800; } .ml-idx .p { color:$MUTED; font-size:.84rem; }
.ml-idx .w { font-weight:800; margin-top:.15rem; } .ml-idx .d { font-size:.84rem; margin-top:.15rem; line-height:1.4; }
.ml-idx .f { font-weight:900; margin-top:.25rem; }
.ml-pass { color:$MINT; font-weight:800; } .ml-warn { color:#E9C46A; font-weight:800; } .ml-fail { color:$ROSE; font-weight:800; }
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


DL_SUP, DL_RES = "#0B8F5A", "#D6453D"           # today's support / resistance lines: thin dash-dot, green / red


def _rgba(hexcol: str, a: float) -> str:
    h = hexcol.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def draw_day_levels(fig, dlv, ylo: float, yhi: float) -> None:
    """2 supports + 2 resistances from the day's open, running to the close. A set that was broken fades; the box under the
    chart keeps the full history."""
    if not dlv or not dlv.get("ok"):
        return
    sets = dlv["sets"]
    for i, st_ in enumerate(sets):
        live = i == len(sets) - 1
        x0 = st_["start"]
        x1 = dlv["session_end"] if live else (st_["end"] or dlv["session_end"])
        for key, col in (("R", DL_RES), ("S", DL_SUP)):
            for ln in st_[key]:
                y = ln["price"]
                if not (ylo <= y <= yhi):
                    continue
                if live:
                    fig.add_shape(type="line", xref="x", yref="y", x0=x0, x1=x1, y0=y, y1=y, layer="below",
                                  line=dict(color=col, width=1.4, dash="dashdot"))
                    fig.add_annotation(x=0.0, xref="paper", y=y, yref="y", text=f"<b>{ln['label']}</b> {y:,.2f}", showarrow=False,
                                       xanchor="left", yanchor="bottom" if key == "R" else "top", bgcolor="#FFFFFF",
                                       bordercolor=col, borderwidth=1, borderpad=1, font=dict(color=col, size=10))
                else:
                    fig.add_shape(type="line", xref="x", yref="y", x0=x0, x1=x1, y0=y, y1=y, layer="below",
                                  line=dict(color=_rgba(col, 0.28), width=1, dash="dot"))


def trade_chart(df: pd.DataFrame, tf: str, lines, atr: float = None, look: str = "Live", uirev: str = "x", dlv=None):
    """lines: [(label, price, colour, text colour, dash)]. Candles, the plan lines and (optionally) today's 2 support +
    2 resistance lines. No indicators, no zones, no volume. Returns (figure, note)."""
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
    act = dlv["active"] if (dlv and dlv.get("ok")) else None
    if act:                                 # today's lines widen the view only when they are reasonably close
        span = max(yhi - ylo, 1e-9)
        for ln in act["R"] + act["S"]:
            if ylo - 0.5 * span <= ln["price"] <= yhi + 0.5 * span:
                ylo, yhi = min(ylo, ln["price"]), max(yhi, ln["price"])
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
    draw_day_levels(fig, dlv, ylo, yhi)
    breaks = [dict(bounds=["sat", "mon"])]
    if tf in AD.INTRADAY:
        breaks.append(dict(bounds=[15.5, 9.25], pattern="hour"))
    half = pd.Timedelta(seconds=BAR_SECONDS.get(tf, 86400) * 0.6)
    x0, x1 = win.index[0] - half, win.index[-1] + half
    if act and look == "Live" and tf in AD.INTRADAY:                  # leave room on the right so the lines are seen running on
        x1 = max(x1, min(dlv["session_end"], win.index[-1] + 6 * pd.Timedelta(seconds=BAR_SECONDS[tf])))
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


def chart_block(ns: str, df: pd.DataFrame, tf: str, lines, atr, sym: str, dlv=None) -> None:
    """One chart with its 'look back' choices and the round LIVE arrow. `ns` keeps every chart's state and keys apart."""
    opts = [name for name, _ in LOOKBACKS.get(tf, LOOKBACKS["1d"])]
    look_key, rev_key = f"{ns}_look", f"{ns}_rev"
    st.session_state.setdefault(rev_key, 0)
    if st.session_state.get(look_key) not in opts:
        st.session_state[look_key] = "Live"
    st.radio("Look back", opts, horizontal=True, key=look_key, label_visibility="collapsed")
    look = st.session_state[look_key]
    uirev = f"{ns}|{sym}|{tf}|{look}|{st.session_state[rev_key]}"      # same text = the chart keeps wherever you moved it
    fig, wnote = trade_chart(df, tf, lines, atr, look, uirev, dlv)
    with _keyed_container(f"cbox_{ns}"):
        show_plot(fig, f"chart_{ns}")
        st.button("➜", key=f"live_{ns}", help="Back to the live candles", on_click=_go_live, args=(ns,))
    st.caption("Drag to move the chart · pinch or scroll to zoom · the round ➜ button (bottom-right) returns to live. "
               "Moving the chart never changes a call."
               + (" Thin dash-dot lines = today's 2 supports (green) and 2 resistances (red) drawn from the open price; faded lines "
                  "were broken earlier (listed under 'Today\'s support and resistance lines')." if (dlv and dlv.get("ok")) else "")
               + (f" {wnote}" if wnote else ""))

ML_DONE.append(1)        # end of part 1 - if this line is missing, the file was cut off while copying
