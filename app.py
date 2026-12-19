"""
Market Lens - personal market analysis tool (Streamlit).  Run locally:  streamlit run app.py

Four tabs: Dashboard, Trades, Market, Watchlist.
The strategy has four parts, 25 marks each (candle volume, price volume, price action, support / resistance):
80+ marks = a suggestion is recorded, 90+ marks = the call is executed.

This file only loads the app, which is kept in 5 shorter files so each can be copied / pasted from a phone:
  ml_part1.py  look and feel, data layer, charts (live button, move / zoom buttons)
  ml_part2.py  settings, status line, reading a symbol, gauge / parts read-out, performance numbers
  ml_part3.py  Dashboard (indices, today's lines, profit and loss, stock chart) and Settings
  ml_part4.py  Trades (Suggestion Box, active / waiting / closed, totals, history, BTST)
  ml_part5.py  Market, Watchlist, Back-test and the page itself
Engines (no Streamlit inside): scorer.py (the four-part marks) - vp_engine.py (volume) - pa_engine.py (price action) - sr_engine.py + daylevels.py
(support / resistance) - scorer_bt.py (back-test) - flows.py (FII / DII timing, news record) - journal.py (records, saving, scanner) - advisor.py,
engine.py, feed.py, preopen.py, scan_job.py.
Educational use only - not investment advice.
"""
import os

PARTS = ("ml_part1.py", "ml_part2.py", "ml_part3.py", "ml_part4.py", "ml_part5.py")
_HERE = os.path.dirname(os.path.abspath(__file__))
ML_DONE = []


def _problem(text):
    import streamlit as _st
    _st.error(text)
    _st.stop()


_missing = [n for n in PARTS + ("scorer.py", "scorer_bt.py", "daylevels.py", "flows.py") if not os.path.exists(os.path.join(_HERE, n))]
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
