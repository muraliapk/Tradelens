"""
Market Lens - personal market analysis tool (Streamlit).  Run locally:  streamlit run app.py

The strategy: four parts, 25 marks each (candle volume, price volume, price action, support / resistance).
80+ marks = a suggestion is recorded. 90+ marks = the call is executed (recorded and followed).
Four tabs: Dashboard, Trades, Market, Watchlist.
Data: Yahoo Finance via yfinance (free, can lag ~15 min, no guarantees). Educational use only - not investment advice.
"""
import html as _html
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from string import Template

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import advisor as AD
import chain as CH
import daylevels as DL
import engine as E
import feed as FD
import flows as FL
import journal as J
import preopen as PO
import scorer as SC
import scorer_bt as SB

st.set_page_config(page_title="Market Lens", page_icon="🔍", layout="wide", initial_sidebar_state="collapsed")

IST = timezone(timedelta(hours=5, minutes=30))

# --------------------------------------------------------------------------
# colour system: Forest Green 70% (page + panels) · Sand Beige 20% (cards, text) · Electric Purple 10% (accents)
# --------------------------------------------------------------------------
GREEN, GREEN_UP, SAND, PURPLE = "#1F3D2B", "#294A36", "#E8DCC4", "#8B5CF6"
MUTED = "#B9B19B"
MINT, ROSE = "#5FBF86", "#F28B82"
MINT_D, ROSE_D = "#1B6B3A", "#9B2C25"
CHART_UP, CHART_DOWN = "#089981", "#F23645"          # standard green / red candles on a white chart
LABEL_UP, LABEL_DOWN = "#067A66", "#CF2433"
CHART_BG, CHART_GRID, CHART_TEXT = "#FFFFFF", "#E7E9EE", "#4B5563"

NIFTY50 = FD.NIFTY50
INDEX_MAP = FD.INDEX_MAP
TF_CHOICES = ["5m", "15m", "1h", "1d"]
DEFAULT_TF_INDEX = 1
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": True, "doubleClick": "reset", "responsive": True}

DISCLAIMER = ("**Educational Purpose Only:** Market Lens is strictly for learning and technical analysis. "
              "We are not SEBI-registered advisors, and nothing shown here is financial or trading advice. "
              "Stock and F&O trading involve high risk; you are solely responsible for your decisions.")
AGREE_TEXT = "I understand this is for educational purposes only and I take full responsibility for my decisions."

CSS = Template("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, button, input, textarea, select { font-family:'Inter',-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif !important; }
.stApp, [data-testid="stAppViewContainer"] {
  background: radial-gradient(1100px 520px at 8% -8%, #2E5640 0%, rgba(46,86,64,0) 62%),
              radial-gradient(900px 480px at 104% 2%, rgba(139,92,246,.20) 0%, rgba(139,92,246,0) 58%), $GREEN !important; }
[data-testid="stHeader"] { background: transparent !important; }
.block-container { padding-top: 1rem !important; padding-bottom: 3.5rem !important; max-width: 1240px; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp div[data-testid="stMarkdownContainer"],
[data-testid="stCaptionContainer"], .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: $SAND; }
[data-testid="stCaptionContainer"], .stApp small { color: $MUTED !important; }
a { color: $SAND !important; }
hr { border-color: rgba(232,220,196,.16) !important; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, div[data-baseweb="base-input"], textarea {
  background-color: rgba(0,0,0,.26) !important; border-color: rgba(232,220,196,.24) !important; color: $SAND !important; border-radius: 12px !important; }
input, textarea { color: $SAND !important; -webkit-text-fill-color: $SAND !important; }
div[data-baseweb="select"] span, div[data-baseweb="select"] div, div[data-baseweb="select"] svg { color: $SAND !important; fill: $SAND !important; }
div[data-baseweb="popover"] > div, ul[role="listbox"], div[data-baseweb="calendar"], div[data-baseweb="menu"] { background: #213F2D !important; color: $SAND !important; }
li[role="option"], div[data-baseweb="calendar"] * { color: $SAND !important; }
li[role="option"]:hover { background: rgba(139,92,246,.35) !important; }
.stButton > button, .stDownloadButton > button, button[data-testid="stBaseButton-secondary"] {
  background: rgba(232,220,196,.05) !important; color: $SAND !important; border: 1px solid rgba(232,220,196,.34) !important; border-radius: 12px !important; font-weight: 600 !important; }
.stButton > button:hover { border-color: $PURPLE !important; }
button[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #9D75F8, $PURPLE) !important; border: 0 !important; color: #fff !important; font-weight: 700 !important;
  box-shadow: 0 6px 18px rgba(139,92,246,.35); }
button[data-testid="stBaseButton-primary"] *, .stButton > button[kind="primary"] * { color: #fff !important; }
button:disabled { opacity: .45 !important; }
div[data-baseweb="tab-list"] { gap:.3rem; background: rgba(0,0,0,.24); padding:.3rem; border-radius:999px; border:1px solid rgba(232,220,196,.14); overflow-x:auto; }
button[data-baseweb="tab"] { color: $SAND !important; border-radius:999px !important; padding:.5rem 1.2rem !important; height:auto !important; font-weight:600; white-space:nowrap; }
button[data-baseweb="tab"][aria-selected="true"] { background: $PURPLE !important; color:#fff !important; box-shadow:0 6px 16px rgba(139,92,246,.45); }
button[data-baseweb="tab"][aria-selected="true"] * { color:#fff !important; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display:none !important; }
/* main tabs: each has its own colour, so you always see which one you are in (Dashboard purple, Trades green, Market amber, Watchlist blue) */
.st-key-main_tabs [data-baseweb="tab-list"] button[data-baseweb="tab"] { --tc:#8B5CF6; --tt:#FFFFFF; --tg:rgba(139,92,246,.50); }
.st-key-main_tabs [data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(1) { --tc:#8B5CF6; --tt:#FFFFFF; --tg:rgba(139,92,246,.50); }
.st-key-main_tabs [data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(2) { --tc:#2FBF71; --tt:#0B2417; --tg:rgba(47,191,113,.45); }
.st-key-main_tabs [data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(3) { --tc:#F4B942; --tt:#2A1E05; --tg:rgba(244,185,66,.45); }
.st-key-main_tabs [data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(4) { --tc:#38BDF8; --tt:#06283A; --tg:rgba(56,189,248,.45); }
.st-key-main_tabs [data-baseweb="tab-list"] { gap:.12rem; }
.st-key-main_tabs [data-baseweb="tab-list"] button[data-baseweb="tab"] { padding:.45rem .5rem !important; font-size:.88rem !important; }
@media (max-width:390px) { .st-key-main_tabs [data-baseweb="tab-list"] { padding:.25rem; gap:.05rem; }
  .st-key-main_tabs [data-baseweb="tab-list"] button[data-baseweb="tab"] { padding:.45rem .36rem !important; font-size:.82rem !important; } }
.st-key-main_tabs [data-baseweb="tab-list"] button[data-baseweb="tab"]::before { content:""; display:inline-block; width:.4rem; height:.4rem; border-radius:50%;
  background:var(--tc); margin-right:.28rem; vertical-align:middle; flex:none; }
.st-key-main_tabs [data-baseweb="tab-list"] button[data-baseweb="tab"][aria-selected="true"] { background:var(--tc) !important; color:var(--tt) !important;
  box-shadow:0 6px 16px var(--tg), 0 0 0 2px var(--tc); font-weight:800; }
.st-key-main_tabs [data-baseweb="tab-list"] button[data-baseweb="tab"][aria-selected="true"] * { color:var(--tt) !important; }
.st-key-main_tabs [data-baseweb="tab-list"] button[data-baseweb="tab"][aria-selected="true"]::before { background:var(--tt); }
/* the small tabs inside a main tab (Today's best / Back-test) stay purple and plain */
.st-key-main_tabs [data-baseweb="tab-panel"] [data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(n) { --tc:#8B5CF6; --tt:#FFFFFF; --tg:rgba(139,92,246,.50); }
.st-key-main_tabs [data-baseweb="tab-panel"] [data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(n)::before { display:none; }
.st-key-main_tabs [data-baseweb="tab-panel"] [data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(n) { padding:.5rem 1.2rem !important; font-size:1rem !important; }
.st-key-main_tabs [data-baseweb="tab-panel"] [data-baseweb="tab-list"] { gap:.3rem; }
.ml-oc { display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:.6rem; margin:.3rem 0 .8rem 0; }
.ml-oc .b { border-radius:14px; padding:.55rem .85rem; font-size:.82rem; line-height:1.45; background:rgba(232,220,196,.07); border:1px solid rgba(232,220,196,.18); }
.ml-oc .b.ok { border-left:4px solid $MINT; } .ml-oc .b.bad { border-left:4px solid $ROSE; }
[data-testid="stExpander"] { border: 1px solid rgba(232,220,196,.18) !important; border-radius: 16px !important; background: rgba(0,0,0,.14) !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: $SAND !important; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: rgba(232,220,196,.16) !important; border-radius: 16px !important; }
div[role="dialog"] { background: #223F2D !important; color: $SAND !important; border: 1px solid rgba(232,220,196,.3) !important; border-radius: 18px !important; }
div[role="dialog"] * { color: $SAND !important; }
div[role="dialog"] button[data-testid="stBaseButton-primary"], div[role="dialog"] button[data-testid="stBaseButton-primary"] * { color: #fff !important; }
.ml-brand { display:flex; align-items:center; gap:.6rem; margin:.1rem 0 .1rem 0; }
.ml-brand .ml-name { font-size:1.75rem; font-weight:800; letter-spacing:-.3px; color:$SAND; }
.ml-brand .ml-name b { color:$PURPLE; font-weight:800; }
.ml-tag { color:$MUTED; font-size:.9rem; margin:0 0 .7rem 0; }
.ml-status { color:$MUTED; font-size:.84rem; margin-bottom:.5rem; }
.ml-status b { color:$SAND; }
.ml-dot { display:inline-block; width:.55rem; height:.55rem; border-radius:50%; margin-right:.35rem; background:$MUTED; }
.ml-dot.on { background:$MINT; box-shadow:0 0 0 0 rgba(95,191,134,.6); animation:mlpulse 1.8s infinite; }
@keyframes mlpulse { 0% { box-shadow:0 0 0 0 rgba(95,191,134,.55); } 70% { box-shadow:0 0 0 .5rem rgba(95,191,134,0); } 100% { box-shadow:0 0 0 0 rgba(95,191,134,0); } }
.ml-h { font-size:1.1rem; font-weight:800; margin:.3rem 0 .45rem 0; color:$SAND; letter-spacing:-.1px; }
.ml-eyebrow { font-size:.72rem; font-weight:700; letter-spacing:1.3px; text-transform:uppercase; color:$MUTED; margin:1.1rem 0 .35rem 0; }
.ml-glass { background:linear-gradient(160deg, rgba(232,220,196,.11), rgba(232,220,196,.04)); border:1px solid rgba(232,220,196,.16);
  border-radius:18px; padding:.9rem 1rem; margin:.4rem 0 .7rem 0; box-shadow:0 10px 28px rgba(0,0,0,.18); }
.ml-banner { background:$SAND; border-radius:18px; padding:1rem 1.1rem; margin:.4rem 0 .8rem 0; border-left:10px solid $PURPLE; box-shadow:0 10px 28px rgba(0,0,0,.2); }
.ml-banner, .ml-banner * { color:$GREEN !important; }
.ml-banner.buy { border-left-color:$MINT; } .ml-banner.sell, .ml-banner.avoid { border-left-color:$ROSE; } .ml-banner.closed { border-left-color:$MUTED; }
.ml-side { font-size:1.8rem; font-weight:900; line-height:1.1; }
.ml-act { display:inline-block; margin:.35rem 0 .1rem 0; padding:.25rem .75rem; border-radius:999px; background:$PURPLE; font-weight:800; letter-spacing:.3px; }
.ml-act, .ml-act * { color:#fff !important; } .ml-act.quiet { background:$GREEN; }
.ml-sub { margin-top:.45rem; font-size:.98rem; line-height:1.45; }
.ml-list { margin:.45rem 0 0 0; padding-left:1.1rem; font-size:.92rem; }
.ml-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(122px,1fr)); gap:.6rem; margin:.2rem 0 .8rem 0; }
.ml-tile { background:$SAND; border-radius:16px; padding:.6rem .75rem; box-shadow:0 6px 16px rgba(0,0,0,.16); }
.ml-tile, .ml-tile * { color:$GREEN !important; }
.ml-tile .k { font-size:.7rem; text-transform:uppercase; letter-spacing:.7px; opacity:.78; font-weight:700; }
.ml-tile .v { font-size:1.3rem; font-weight:800; line-height:1.25; font-variant-numeric:tabular-nums; }
.ml-tile .s { font-size:.76rem; opacity:.85; }
.ml-tile .v.win { color:$MINT_D !important; } .ml-tile .v.loss { color:$ROSE_D !important; }
.ml-tile.accent { background:linear-gradient(135deg,#9D75F8,$PURPLE); } .ml-tile.accent, .ml-tile.accent * { color:#fff !important; }
.ml-note { border-radius:14px; padding:.6rem .85rem; margin:.4rem 0; background:rgba(0,0,0,.2); border:1px solid rgba(232,220,196,.18); font-size:.92rem; }
.ml-note.warn { border-color:$ROSE; } .ml-note.good { border-color:$MINT; } .ml-note.accent { border-color:$PURPLE; }
.ml-chip { display:inline-block; padding:.12rem .6rem; border-radius:999px; font-weight:800; font-size:.78rem; margin-left:.35rem; }
.ml-chip.buy { background:$MINT; color:#0F2A1A !important; } .ml-chip.sell { background:$ROSE; color:#3A0F0C !important; }
.ml-chip.tf { background:transparent; border:1px solid rgba(232,220,196,.45); color:$SAND; }
.ml-chip.up { background:rgba(95,191,134,.2); color:$MINT !important; } .ml-chip.dn { background:rgba(242,139,130,.2); color:$ROSE !important; }
.ml-chip.flat { background:rgba(232,220,196,.14); color:$SAND !important; }
.ml-badge { display:inline-block; padding:.12rem .6rem; border-radius:8px; font-weight:800; font-size:.74rem; background:rgba(232,220,196,.14); color:$SAND; }
.ml-badge.win { background:$MINT; color:#0F2A1A; } .ml-badge.loss { background:$ROSE; color:#3A0F0C; }
.ml-badge.info { background:$PURPLE; color:#fff; } .ml-badge.wait { background:transparent; border:1px solid $PURPLE; color:$SAND; }
.ml-call { background:linear-gradient(160deg, rgba(232,220,196,.10), rgba(232,220,196,.03)); border:1px solid rgba(232,220,196,.16); border-radius:16px;
  padding:.75rem .9rem .55rem .9rem; margin:.5rem 0; box-shadow:0 8px 22px rgba(0,0,0,.16); }
.ml-call .top { display:flex; flex-wrap:wrap; align-items:center; gap:.3rem; margin-bottom:.3rem; }
.ml-call .sym { font-weight:800; font-size:1.05rem; }
.ml-call .lv { font-size:.86rem; color:$SAND; line-height:1.5; } .ml-call .lv b { color:#fff; }
.ml-call .opt { font-size:.82rem; color:$MUTED; margin-top:.15rem; }
.ml-call .det { font-size:.84rem; margin-top:.25rem; } .ml-call .det.win { color:$MINT; } .ml-call .det.loss { color:$ROSE; }
.ml-call .foot { text-align:right; margin-top:.2rem; font-size:.76rem; color:$MUTED; font-variant-numeric:tabular-nums; }
.ml-call .tm { font-size:.8rem; color:$MUTED; margin-top:.25rem; line-height:1.5; } .ml-call .tm b { color:$SAND; }
.ml-call.act { border-left:5px solid $MINT; } .ml-call.wait { border-left:5px dashed $PURPLE; } .ml-call.sug { border-left:5px solid $PURPLE; } .ml-call.skip { opacity:.8; }
.ml-sec { display:flex; align-items:center; gap:.5rem; margin:1.1rem 0 .3rem 0; font-weight:800; font-size:1rem; }
.ml-sec .n { border-radius:999px; padding:.05rem .65rem; font-size:.76rem; background:$PURPLE; color:#fff !important; }
.ml-sec.act .n { background:$MINT; color:#0F2A1A !important; } .ml-sec.wait .n { background:transparent; border:1px solid $PURPLE; color:$SAND !important; }
.ml-sec.done .n { background:rgba(232,220,196,.25); color:$SAND !important; } .ml-sec.skip .n { background:rgba(232,220,196,.12); color:$MUTED !important; }
.ml-scroll { overflow-x:auto; }
table.ml-table { border-collapse:collapse; width:100%; font-size:.84rem; }
table.ml-table th { text-align:left; color:$MUTED; font-weight:700; border-bottom:1px solid rgba(232,220,196,.26); padding:.4rem .5rem; white-space:nowrap; }
table.ml-table td { padding:.38rem .5rem; border-bottom:1px solid rgba(232,220,196,.09); vertical-align:top; }
table.ml-table tr.rs td:first-child { color:$ROSE; font-weight:800; } table.ml-table tr.sp td:first-child { color:$MINT; font-weight:800; }
table.ml-table tr.px td { background:rgba(139,92,246,.28); font-weight:800; }
.ml-foot { color:$MUTED; font-size:.78rem; margin-top:1.6rem; text-align:center; }
[data-testid="stPlotlyChart"] { background:#FFFFFF; border-radius:16px; overflow:hidden; box-shadow:0 10px 28px rgba(0,0,0,.25); }
div[class*="st-key-cbox_"] { position:relative; }
div[class*="st-key-live_"] { position:absolute !important; right:.7rem; bottom:2.6rem; z-index:30; width:auto !important; }
div[class*="st-key-live_"] button { height:2.2rem; min-height:0 !important; padding:0 .95rem 0 .8rem !important; border-radius:999px !important;
  background:rgba(31,61,43,.94) !important; border:1px solid rgba(232,220,196,.55) !important; box-shadow:0 8px 20px rgba(0,0,0,.38); }
div[class*="st-key-live_"] button p { color:#FFFFFF !important; font-size:.76rem !important; font-weight:800 !important; letter-spacing:.8px; margin:0 !important; }
div[class*="st-key-live_"] button p::before { content:""; display:inline-block; width:.5rem; height:.5rem; border-radius:50%; background:$MINT; margin-right:.45rem;
  vertical-align:middle; animation:mlpulse 1.8s infinite; }
div[class*="st-key-live_"] button:hover { border-color:$PURPLE !important; }
div[class*="st-key-nvbox_"] [data-testid="stHorizontalBlock"] { flex-direction:row !important; flex-wrap:nowrap !important; gap:.35rem !important; }
div[class*="st-key-nvbox_"] [data-testid="stColumn"] { min-width:0 !important; width:auto !important; flex:1 1 0 !important; }
div[class*="st-key-nvbox_"] button { min-height:2rem !important; padding:0 !important; border-radius:10px !important; width:100%; }
.ml-pos { color:$MINT; font-weight:700; } .ml-neg { color:$ROSE; font-weight:700; } .ml-flat { color:$MUTED; }
.ml-bars { margin:.3rem 0 .6rem 0; }
.ml-bar-row { display:grid; grid-template-columns:7.2rem 1fr 4.2rem; align-items:center; gap:.5rem; margin:.22rem 0; font-size:.86rem; }
.ml-bar-track { background:rgba(0,0,0,.24); border-radius:6px; height:.8rem; overflow:hidden; }
.ml-bar { height:100%; border-radius:6px; } .ml-bar.pos { background:$MINT; } .ml-bar.neg { background:$ROSE; }
.ml-bar-val { text-align:right; font-variant-numeric:tabular-nums; }
.ml-warnbox { border:2px solid $ROSE; background:rgba(242,139,130,.12); border-radius:14px; padding:.7rem .9rem; margin:.4rem 0 .8rem 0; }
.ml-fno { margin-top:.55rem; font-size:1.25rem; font-weight:900; line-height:1.25; } .ml-fno span { font-size:.85rem; font-weight:600; opacity:.85; }
.ml-pass { color:$MINT; font-weight:800; } .ml-warn { color:#E9C46A; font-weight:800; } .ml-fail { color:$ROSE; font-weight:800; }
.ml-ix { display:grid; grid-template-columns:repeat(auto-fit,minmax(270px,1fr)); gap:.8rem; margin:.3rem 0 .9rem 0; }
.ml-ix .c { background:linear-gradient(160deg, rgba(232,220,196,.13), rgba(232,220,196,.04)); border:1px solid rgba(232,220,196,.18); border-radius:20px;
  padding:.9rem 1rem; box-shadow:0 10px 28px rgba(0,0,0,.2); }
.ml-ix .c.up { border-top:4px solid $MINT; } .ml-ix .c.dn { border-top:4px solid $ROSE; } .ml-ix .c.flat { border-top:4px solid $MUTED; }
.ml-ix .n { display:flex; justify-content:space-between; align-items:center; font-weight:800; font-size:.95rem; letter-spacing:.2px; }
.ml-ix .p { font-size:1.9rem; font-weight:800; line-height:1.15; margin:.2rem 0; font-variant-numeric:tabular-nums; }
.ml-ix .d { font-size:.86rem; font-weight:700; } .ml-ix .m { font-size:.8rem; color:$MUTED; margin-top:.3rem; line-height:1.45; }
.ml-ix .lv { display:grid; grid-template-columns:repeat(4,1fr); gap:.3rem; margin-top:.55rem; }
.ml-ix .lv div { text-align:center; border-radius:10px; padding:.25rem .1rem; font-size:.74rem; background:rgba(0,0,0,.2); font-variant-numeric:tabular-nums; }
.ml-ix .lv div b { display:block; font-size:.68rem; letter-spacing:.6px; }
.ml-ix .lv .r b { color:$ROSE; } .ml-ix .lv .s b { color:$MINT; }
.ml-gwrap { display:flex; align-items:center; gap:1rem; flex-wrap:wrap; }
.ml-gauge { --p:0; --c:$PURPLE; width:88px; height:88px; border-radius:50%; display:grid; place-items:center; flex:none; position:relative;
  background:conic-gradient(var(--c) calc(var(--p) * 1%), rgba(232,220,196,.16) 0); }
.ml-gauge::before { content:""; position:absolute; inset:8px; border-radius:50%; background:#274835; }
.ml-gauge > div { position:relative; text-align:center; line-height:1.05; }
.ml-gauge b { font-size:1.35rem; font-weight:800; color:#fff; font-variant-numeric:tabular-nums; } .ml-gauge small { display:block; font-size:.6rem; color:$MUTED; }
.ml-marks { position:relative; height:.7rem; border-radius:999px; background:rgba(0,0,0,.28); margin:.35rem 0 1.1rem 0; flex:1 1 220px; }
.ml-marks .f { height:100%; border-radius:999px; background:linear-gradient(90deg,#6D4BD6,$PURPLE); }
.ml-marks .t { position:absolute; top:-.2rem; width:2px; height:1.1rem; background:$SAND; opacity:.8; }
.ml-marks .t span { position:absolute; top:1.15rem; left:50%; transform:translateX(-50%); font-size:.66rem; color:$MUTED; white-space:nowrap; }
.ml-parts { display:grid; grid-template-columns:repeat(auto-fit,minmax(215px,1fr)); gap:.55rem; margin:.5rem 0; }
.ml-part { background:rgba(0,0,0,.2); border:1px solid rgba(232,220,196,.12); border-radius:14px; padding:.55rem .7rem; }
.ml-part .h { display:flex; justify-content:space-between; font-weight:700; font-size:.84rem; } .ml-part .h span { font-variant-numeric:tabular-nums; color:#fff; }
.ml-part .tr { height:.45rem; border-radius:999px; background:rgba(232,220,196,.14); margin:.35rem 0; overflow:hidden; } .ml-part .tr i { display:block; height:100%; background:$PURPLE; border-radius:999px; }
.ml-part .x { font-size:.78rem; color:$MUTED; line-height:1.4; }
.ml-pill { display:inline-block; padding:.1rem .6rem; border-radius:999px; font-size:.74rem; font-weight:800; background:rgba(232,220,196,.14); color:$SAND; }
.ml-pill.exe { background:$MINT; color:#0F2A1A; } .ml-pill.sug { background:$PURPLE; color:#fff; } .ml-pill.near { border:1px solid $PURPLE; background:transparent; }
</style>
""")


def inject_css():
    css = CSS.substitute(GREEN=GREEN, GREEN_UP=GREEN_UP, SAND=SAND, PURPLE=PURPLE, MUTED=MUTED, MINT=MINT, ROSE=ROSE,
                         MINT_D=MINT_D, ROSE_D=ROSE_D)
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


def eyebrow(text: str) -> None:
    md(f'<div class="ml-eyebrow">{esc(text)}</div>')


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
    Journal + background scanner for the whole app (they survive page refreshes).
    With GITHUB_TOKEN and GITHUB_REPO in the app's Secrets, everything is also saved on the `data` branch of that GitHub
    repository - so a restart or a new deployment loses nothing. Without them it works, but only on this server's disk.
    """
    token, repo = _secret("GITHUB_TOKEN"), _secret("GITHUB_REPO")
    branch = _secret("GITHUB_BRANCH") or "data"
    remote = None
    if token and repo:
        api = _secret("GITHUB_API_URL") or "https://api.github.com"
        remote = J.GithubStore(token, repo, branch=branch, path="journal.json", api=api)
    journal = J.Journal(remote=remote)
    scanner = J.Scanner(journal, fetch, prefetch)
    scanner.start()
    return journal, scanner, {"token": bool(token), "repo": repo, "branch": branch}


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
    else:
        _disclaimer_body()
    st.stop()


# --------------------------------------------------------------------------
# charts - white background, candles + the lines that matter
#   * drag / pinch moves the chart in every direction; the arrow buttons under it nudge it; the round LIVE pill (bottom-right
#     of the chart) brings it back to the live candles. Moving the chart never changes a call.
# --------------------------------------------------------------------------
BARS_LIVE = {"5m": 80, "15m": 80, "1h": 90, "1d": 90, "1wk": 80}
_INTRA_LOOK = [("Live", None), ("1D", 1), ("1W", 5), ("1M", 22)]
LOOKBACKS = {"5m": _INTRA_LOOK, "15m": _INTRA_LOOK, "1h": [("Live", None), ("1W", 5), ("1M", 22), ("3M", 66)],
             "1d": [("Live", None), ("1M", 22), ("3M", 66), ("1Y", 250)], "1wk": [("Live", None), ("6M", 26), ("1Y", 52), ("3Y", 156)]}
BAR_SECONDS = {"5m": 300, "15m": 900, "1h": 3600, "1d": 86400, "1wk": 7 * 86400}
DL_SUP, DL_RES = "#0B8F5A", "#D6453D"


def chart_window(d: pd.DataFrame, tf: str, look: str):
    opts = dict(LOOKBACKS.get(tf, LOOKBACKS["1d"]))
    k = opts.get(look)
    if k is None:
        return max(0, len(d) - BARS_LIVE.get(tf, 90)), ""
    if tf in ("1d", "1wk"):
        return max(0, len(d) - k), ("" if len(d) >= k else f"Only {len(d)} candles are available for this view.")
    days = pd.Index(d.index.normalize()).unique()
    if len(days) <= k:
        return 0, f"Yahoo only keeps about {len(days)} trading days of {tf} candles - use 1h or 1d to look further back."
    return int(d.index.searchsorted(days[-k])), ""


def _rgba(hexcol: str, a: float) -> str:
    h = hexcol.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def draw_day_levels(fig, dlv, ylo: float, yhi: float) -> None:
    """2 supports + 2 resistances from the day's open, running to the close. A set that was broken fades; the record keeps it."""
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
                    fig.add_shape(type="line", xref="x", yref="y", x0=x0, x1=x1, y0=y, y1=y, layer="below", line=dict(color=col, width=1.4, dash="dashdot"))
                    fig.add_annotation(x=0.0, xref="paper", y=y, yref="y", text=f"<b>{ln['label']}</b> {y:,.2f}", showarrow=False, xanchor="left",
                                       yanchor="bottom" if key == "R" else "top", bgcolor="#FFFFFF", bordercolor=col, borderwidth=1, borderpad=1,
                                       font=dict(color=col, size=10))
                else:
                    fig.add_shape(type="line", xref="x", yref="y", x0=x0, x1=x1, y0=y, y1=y, layer="below", line=dict(color=_rgba(col, 0.28), width=1, dash="dot"))


def trade_chart(df: pd.DataFrame, tf: str, lines, atr: float = None, look: str = "Live", uirev: str = "x", dlv=None, view=None):
    """lines: [(label, price, colour, text colour, dash)]. Candles, the live price, the plan lines and the day's 2 + 2 lines.
    view = {'dx': bars moved back in time (<= 0), 'dy': up / down in screens, 'zm': zoom factor}. Returns (figure, note)."""
    view = view or {}
    d = df.tail(1800)
    i0, note_ = chart_window(d, tf, look)
    n = len(d)
    i1 = n - 1
    dx, dy, zm = int(view.get("dx", 0) or 0), float(view.get("dy", 0.0) or 0.0), float(view.get("zm", 1.0) or 1.0)
    if dx or zm != 1.0:
        nvis = max(12, int(round((n - i0) * zm)))
        i1 = max(min(n - 1, nvis - 1), min(n - 1, n - 1 + dx))
        i0 = max(0, i1 - nvis + 1)
    win = d.iloc[i0:i1 + 1]
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], showlegend=False, name="Price",
                                 increasing=dict(line=dict(color=CHART_UP, width=1), fillcolor=CHART_UP),
                                 decreasing=dict(line=dict(color=CHART_DOWN, width=1), fillcolor=CHART_DOWN)))
    ylo, yhi = float(win["Low"].min()), float(win["High"].max())
    ltp = float(d["Close"].iloc[-1])
    ref = lines[0][1] if lines else None
    for label, y, color, tcolor, dash in lines:
        if atr and ref is not None and abs(y - ref) > 6.0 * atr and not label.startswith(("ENTRY", "STOP", "TARGET 1")):
            continue
        ylo, yhi = min(ylo, y), max(yhi, y)
    act = dlv["active"] if (dlv and dlv.get("ok")) else None
    if act:
        span = max(yhi - ylo, 1e-9)
        for ln in act["R"] + act["S"]:
            if ylo - 0.5 * span <= ln["price"] <= yhi + 0.5 * span:
                ylo, yhi = min(ylo, ln["price"]), max(yhi, ln["price"])
    pad = 0.06 * (yhi - ylo) if yhi > ylo else 1.0
    ylo, yhi = ylo - pad, yhi + pad
    if dy:
        shift = dy * (yhi - ylo)
        ylo, yhi = ylo + shift, yhi + shift
    for label, y, color, tcolor, dash in lines:
        if not (ylo <= y <= yhi):
            continue
        fig.add_hline(y=y, line=dict(color=color, width=2, dash=dash))
        above = ref is None or y >= ref
        fig.add_annotation(x=1.0, xref="paper", y=y, yref="y", text=f"<b>{label} {y:,.2f}</b>", showarrow=False, xanchor="right",
                           yanchor="bottom" if above else "top", bgcolor=color, font=dict(color=tcolor, size=11), borderpad=2)
    if ylo <= ltp <= yhi:                                   # the live price: a thin line with a tag that moves with every refresh
        up = float(d["Close"].iloc[-1]) >= float(d["Open"].iloc[-1])
        fig.add_hline(y=ltp, line=dict(color="#111827", width=1, dash="dot"))
        fig.add_annotation(x=1.0, xref="paper", y=ltp, yref="y", text=f"<b>{ltp:,.2f}</b>", showarrow=False, xanchor="left", yanchor="middle",
                           bgcolor=LABEL_UP if up else LABEL_DOWN, font=dict(color="#FFFFFF", size=11), borderpad=2)
    draw_day_levels(fig, dlv, ylo, yhi)
    breaks = [dict(bounds=["sat", "mon"])]
    if tf in AD.INTRADAY:
        breaks.append(dict(bounds=[15.5, 9.25], pattern="hour"))
    half = pd.Timedelta(seconds=BAR_SECONDS.get(tf, 86400) * 0.6)
    x0, x1 = win.index[0] - half, win.index[-1] + half
    if act and look == "Live" and i1 == n - 1 and tf in AD.INTRADAY:
        x1 = max(x1, min(dlv["session_end"], win.index[-1] + 6 * pd.Timedelta(seconds=BAR_SECONDS[tf])))
    fig.update_xaxes(rangebreaks=breaks, range=[x0, x1], showgrid=True, gridcolor=CHART_GRID, color=CHART_TEXT, linecolor=CHART_GRID,
                     rangeslider_visible=False, fixedrange=False)
    fig.update_yaxes(range=[ylo, yhi], gridcolor=CHART_GRID, color=CHART_TEXT, zeroline=False, side="left", fixedrange=False)
    fig.update_layout(height=420, margin=dict(l=4, r=58, t=10, b=4), showlegend=False, dragmode="pan", hovermode="x", uirevision=uirev,
                      paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG, font=dict(color=CHART_TEXT),
                      hoverlabel=dict(bgcolor="#111827", font=dict(color="#FFFFFF", size=12)))
    return fig, note_


def plan_lines(entry, stop, t1, t2, side):
    return [("ENTRY", entry, PURPLE, "#FFFFFF", "solid"), ("STOP-LOSS", stop, CHART_DOWN, "#FFFFFF", "dash"),
            ("TARGET 1", t1, CHART_UP, "#FFFFFF", "dot"), ("TARGET 2", t2, CHART_UP, "#FFFFFF", "dot")]


def show_plot(fig, key: str) -> None:
    try:
        st.plotly_chart(fig, key=key, theme=None, config=PLOT_CONFIG)
    except (TypeError, ValueError):
        st.plotly_chart(fig, config=PLOT_CONFIG)


def _bump(ns: str) -> None:
    st.session_state[f"{ns}_rev"] = st.session_state.get(f"{ns}_rev", 0) + 1


def _go_live(ns: str) -> None:
    ss = st.session_state
    ss[f"{ns}_look"] = "Live"
    ss[f"{ns}_dx"], ss[f"{ns}_dy"], ss[f"{ns}_zm"] = 0, 0.0, 1.0
    _bump(ns)


def _nudge(ns: str, what: str) -> None:
    ss = st.session_state
    dx, dy, zm = int(ss.get(f"{ns}_dx", 0)), float(ss.get(f"{ns}_dy", 0.0)), float(ss.get(f"{ns}_zm", 1.0))
    step = max(6, int(80 * zm * 0.25))
    if what == "left":
        dx -= step
    elif what == "right":
        dx = min(0, dx + step)
    elif what == "up":
        dy += 0.25
    elif what == "down":
        dy -= 0.25
    elif what == "zin":
        zm = max(0.25, zm * 0.7)
    elif what == "zout":
        zm = min(4.0, zm / 0.7)
    ss[f"{ns}_dx"], ss[f"{ns}_dy"], ss[f"{ns}_zm"] = dx, max(-3.0, min(3.0, dy)), zm
    _bump(ns)


def _keyed_container(key: str):
    try:
        return st.container(key=key)
    except TypeError:
        return st.container()


def chart_block(ns: str, df: pd.DataFrame, tf: str, lines, atr, sym: str, dlv=None) -> None:
    """One chart: 'look back' choices, the LIVE pill on the chart, and nudge buttons (move left / right / up / down, zoom)."""
    ss = st.session_state
    opts = [name for name, _ in LOOKBACKS.get(tf, LOOKBACKS["1d"])]
    look_key, rev_key = f"{ns}_look", f"{ns}_rev"
    ss.setdefault(rev_key, 0)
    for k, v in ((f"{ns}_dx", 0), (f"{ns}_dy", 0.0), (f"{ns}_zm", 1.0)):
        ss.setdefault(k, v)
    if ss.get(look_key) not in opts:
        ss[look_key] = "Live"
    st.radio("Look back", opts, horizontal=True, key=look_key, label_visibility="collapsed")
    look = ss[look_key]
    view = {"dx": ss[f"{ns}_dx"], "dy": ss[f"{ns}_dy"], "zm": ss[f"{ns}_zm"]}
    uirev = f"{ns}|{sym}|{tf}|{look}|{ss[rev_key]}"
    fig, wnote = trade_chart(df, tf, lines, atr, look, uirev, dlv, view)
    with _keyed_container(f"cbox_{ns}"):
        show_plot(fig, f"chart_{ns}")
        st.button("LIVE ⟫", key=f"live_{ns}", help="Back to the live candles", on_click=_go_live, args=(ns,))
    with _keyed_container(f"nvbox_{ns}"):
        cols = st.columns(6)
        for col, (lab, what, tip) in zip(cols, (("◀", "left", "Move back in time"), ("▶", "right", "Move forward"), ("▲", "up", "Move the chart up"),
                                                ("▼", "down", "Move the chart down"), ("＋", "zin", "Zoom in"), ("－", "zout", "Zoom out"))):
            col.button(lab, key=f"nv_{ns}_{what}", help=tip, on_click=_nudge, args=(ns, what))
    st.caption("Drag or pinch to move and zoom in any direction · ◀ ▶ ▲ ▼ ＋ － nudge the chart · LIVE ⟫ returns to the live candles. "
               "Moving the chart never changes a call."
               + (" Thin dash-dot lines = today's 2 supports (green) and 2 resistances (red) drawn from the open price; faded lines were "
                  "broken earlier and stay in the record." if (dlv and dlv.get("ok")) else "")
               + (f" {wnote}" if wnote else ""))


ML_DONE.append(1)        # end of part 1 - if this line is missing, the file was cut off while copying
