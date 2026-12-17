"""
Market Lens - personal market analysis tool (Streamlit).  Run locally:  streamlit run app.py

This file only loads the app, which is kept in 5 shorter files so each can be copied / pasted from a phone:
  ml_part1.py  settings, look and feel, data layer, charts
  ml_part2.py  Settings panel, status line, performance numbers, Trade tab (first half)
  ml_part3.py  today's support / resistance, Suggestion Box, Trade tab, Analyze, BTST
  ml_strategy.py  Strategy tab (candle volume + price volume + price action + support / resistance)
  ml_part4.py  Market, Watchlist, Back-test, Pre-open, Guide and the page itself
Other files: advisor.py (decides BUY side / SELL side / wait / avoid) - daystate.py (choppy-day check, today's levels) -
preopen.py (pre-open status) - journal.py (calls, saving, scanner) - levels.py - engine.py - feed.py - backtest.py - scan_job.py.
Strategy engines (no Streamlit inside): vp_engine.py (volume) - pa_engine.py (price action) - sr_engine.py (levels) - strategy.py (decision) - strategy_bt.py (back-test).
Educational use only - not investment advice.
"""
import os

PARTS = ("ml_part1.py", "ml_part2.py", "ml_part3.py", "ml_strategy.py", "ml_part4.py")
_HERE = os.path.dirname(os.path.abspath(__file__))
ML_DONE = []


def _problem(text):
    import streamlit as _st
    _st.error(text)
    _st.stop()


_missing = [n for n in PARTS if not os.path.exists(os.path.join(_HERE, n))]
if _missing:
    _problem("These files are missing in the GitHub repository (upload them next to app.py): " + ", ".join(_missing))

for _i, _name in enumerate(PARTS, 1):
    _path = os.path.join(_HERE, _name)
    with open(_path, "r", encoding="utf-8") as _fh:
        _code = _fh.read()
    try:
        _compiled = compile(_code, _path, "exec")
    except SyntaxError as _exc:
        _problem(f"{_name} is cut off or has a typing mistake (line {_exc.lineno}). Copy the whole file again.")
    exec(_compiled, globals())
    if ML_DONE[-1:] != [_i]:
        _problem(f"{_name} looks cut off - its last line is missing. Copy the whole file again.")
