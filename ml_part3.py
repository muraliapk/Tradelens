# Market Lens - part 3 of 5 (continues ml_part2.py). Loaded by app.py - do not run on its own.
# --------------------------------------------------------------------------
# DASHBOARD: A index cards · B dynamic support / resistance · C profit and loss · D stock filter · E chart
# --------------------------------------------------------------------------
def _short(text: str, n: int = 150) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "..."


def market_status_text(now: pd.Timestamp) -> str:
    if AD.session_open(now):
        return "Open"
    return "Pre-open" if PO.phase(now)["key"] in ("preopen", "preopen2") else "Closed"


def view_line(v: dict) -> str:
    """One line: what the four-part strategy says about this symbol right now."""
    rec, res, sug = v.get("rec"), v.get("res"), v.get("sug")
    if rec is not None:
        d = J.describe(rec, J.ist_now())
        return f"{'BUY' if rec['side'] == 'long' else 'SELL'} side call: {d['badge'].title()} · {SC._m(rec['score'])} marks · entry {inr(rec['entry'])}"
    if res is None:
        return ""
    sc = res.get("scores") or {}
    if res.get("headline") in ("UPLOAD OPTION CHAIN", "OPTION CHAIN DISAGREES"):
        return _short(res.get("when", ""))
    if sug is not None or res.get("action") == "SUGGEST":
        return f"Suggestion: {res.get('side_text', '')} · {SC._m(res['score'])} marks (execution needs {SC._m(execute_at)})"
    if sc.get("long") is not None and sc.get("short") is not None:
        return f"Marks: buy {SC._m(sc['long'])} · sell {SC._m(sc['short'])} - a suggestion needs {SC._m(suggest_at)}"
    return _short(res.get("when", ""))


def chain_line(sym: str, now: pd.Timestamp, res: dict) -> str:
    """One small line on the Nifty / Bank Nifty card: is a fresh option-chain file in use, and what does it say?"""
    slot = CH.slot_for(sym)
    if slot is None:
        return ""
    try:
        st_ = CH.status(journal.get_settings().get(CH.KEY[slot]), now, chain_max_age)
    except Exception:
        return ""
    ch = (res or {}).get("chain")
    if st_["ok"] and ch:
        until = hm(st_["valid_until"])
        return (f'<div class="m">Option chain: <b>{esc(ch["bias"])}</b> ({ch["score"]:+.0f}) · PCR {ch["pcr"] if ch.get("pcr") else "–"} · '
                f'file of {hm(st_["uploaded_at"])}, valid until {until}</div>')
    if st_["ok"]:
        return f'<div class="m">Option chain: file of {hm(st_["uploaded_at"])} is in use</div>'
    tail = "" if chain_required else " (not required - the strategy runs without it)"
    return f'<div class="m"><span class="ml-warn">Option chain: upload a fresh file in Market &gt; Option chain.</span>{esc(tail)}</div>'


def index_cards(now: pd.Timestamp) -> list:
    """A + B: Nifty and Bank Nifty - trend, LTP, change, change %, market status, and today's 2 + 2 lines."""
    cards, views = [], {}
    status = market_status_text(now)
    for sym in ("NIFTY 50", "BANK NIFTY"):
        try:
            v = build_view(sym, "15m", now)
            raw = v["frames"].get("15m")
            ltp, chg, pct = day_change(raw, v["frames"].get("1d"))
            word, tcls = trend_label(raw)
        except Exception as exc:
            cards.append(f'<div class="c flat"><div class="n"><span>{esc(sym)}</span></div><div class="m">No reading right now ({esc(str(exc)[:70])}). '
                         "Yahoo may be busy - this refreshes by itself.</div></div>")
            continue
        views[sym] = v
        dlv = v.get("dlv")
        fl = DL.as_flat(dlv["active"]) if (dlv and dlv.get("ok")) else {}

        def cell(key, cls):
            ln = fl.get(key)
            return f'<div class="{cls}"><b>{key}</b>{inr(ln["price"]) if ln else "–"}</div>'
        up = (chg or 0) > 0
        dn = (chg or 0) < 0
        card_cls = "up" if up else "dn" if dn else "flat"
        chg_txt = (f'<span class="{"ml-pos" if up else "ml-neg" if dn else "ml-flat"}">{chg:+,.2f} ({pct:+.2f}%)</span>' if chg is not None
                   else '<span class="ml-flat">change n/a</span>')
        res = v.get("res") or {}
        vol = '<div class="m">Volume: index-ETF proxy (est.) - Yahoo has no index volume</div>' if str(res.get("vol_source", "")).startswith("PROXY") else ""
        pos = DL.position_text(dlv["active"], ltp) if (dlv and dlv.get("ok")) else ""
        cards.append(
            f'<div class="c {card_cls}"><div class="n"><span>{esc(sym)}</span><span><span class="ml-chip {tcls}">{esc(word)}</span>'
            f'<span class="ml-chip {"up" if status == "Open" else "flat"}">Market {esc(status)}</span></span></div>'
            f'<div class="p">{inr(ltp)}</div><div class="d">{chg_txt}</div>'
            f'<div class="m">Last candle {esc(raw.index[-1].strftime("%d %b %H:%M"))}</div>'
            f'<div class="lv">{cell("R2", "r")}{cell("R1", "r")}{cell("S1", "s")}{cell("S2", "s")}</div>'
            f'<div class="m">{esc(pos)}</div><div class="m"><b>{esc(view_line(v))}</b></div>{chain_line(sym, now, res)}{vol}</div>')
    md('<div class="ml-ix">' + "".join(cards) + "</div>")
    trends = [trend_label(v["frames"]["15m"])[0] for v in views.values() if v["frames"].get("15m") is not None and len(v["frames"]["15m"])]
    if trends and all(t == "Sideways" for t in trends) and AD.session_open(now):
        note("Both indices are moving sideways right now. The strategy does not stop - it suggests only when the four parts add up - but "
             "marks usually stay low on a day like this.", "accent")
    return list(views.values())


def levels_panel(dlv, title: str, expanded: bool = False) -> None:
    """The lines (S1 / S2 / R1 / R2 from the open price) and the record of every earlier set - the chart erases old lines, this keeps them."""
    with st.expander(title, expanded=expanded):
        if not dlv or not dlv.get("ok"):
            note((dlv or {}).get("why") or "Today's lines are not available.")
            return
        act, px, n = dlv["active"], dlv["price"], len(dlv["sets"])
        day_txt = dlv["day"].strftime("%a %d %b")
        md(f'<div class="ml-note accent"><b>{esc(day_txt)}</b> · open <b>{inr(dlv["open"])}</b> · now <b>{inr(px)}</b> · '
           f'{n} set{"s" if n != 1 else ""} of lines so far · lines run till the 3:30 PM close</div>')
        rows = []
        for cls, ln in [("rs", x) for x in reversed(act["R"])] + [("px", None)] + [("sp", x) for x in act["S"]]:
            if ln is None:
                rows.append(f'<tr class="px"><td>▶</td><td>{inr(px)}</td><td></td><td colspan="3">price now</td></tr>')
            else:
                dist = (ln["price"] / px - 1.0) * 100.0 if px else 0.0
                rows.append(f'<tr class="{cls}"><td>{esc(ln["label"])}</td><td>{inr(ln["price"])}</td><td>{dist:+.2f}%</td>'
                            f'<td>{esc(ln.get("dominance", ""))}</td><td>{esc(ln["grade"])} {ln["strength"]:.0f}/100</td><td>{esc(ln["why"])}</td></tr>')
        md('<div class="ml-scroll"><table class="ml-table" style="min-width:620px"><thead><tr><th>Line</th><th>Price</th><th>From price</th><th>Buyers / sellers (est.)</th>'
           f'<th>Strength</th><th>Why it matters</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
        pos = DL.position_text(act, px)
        if pos:
            st.markdown(f"**{pos}**")
        st.caption(f"Drawn from {inr(act['anchor'])} at {hm(act['start'])} ({act['reason'].lower()}). When a candle closes beyond the OUTER line and "
                   "holds, the old lines fade off the chart, two new supports + two new resistances are drawn around the new price, and every "
                   "old line stays in this record. Buyer / seller split is an estimate from candle data. The lines are a safety reference only.")
        st.markdown("**Record of today's lines (newest first)**")
        hist = []
        for i, s_ in enumerate(dlv["sets"]):
            live = i == n - 1
            r_, q_ = s_["R"], s_["S"]
            hist.append({"From": hm(s_["start"]), "Until": "close" if live else hm(s_["end"]), "Drawn because": s_["reason"],
                         "R2": r_[1]["price"] if len(r_) > 1 else None, "R1": r_[0]["price"] if r_ else None,
                         "S1": q_[0]["price"] if q_ else None, "S2": q_[1]["price"] if len(q_) > 1 else None,
                         "Status": "ACTIVE" if live else f"erased from chart - {s_['broken']}"})
        html_table(pd.DataFrame(hist[::-1]))


def dash_pnl(now: pd.Timestamp) -> None:
    """C: profit and loss, overall."""
    recs = [r for r in journal.all() if r.get("source", "live") == "live"]
    today = J.day_stats([r for r in recs if r.get("kind") != "btst"], now.date())
    closed = [r for r in recs if r.get("state") == "CLOSED" and r.get("fill_price") is not None]
    perf = J.performance(closed, capital)
    running = [r for r in recs if r.get("state") == "ACTIVE" and r.get("fill_price") is not None]
    run_pnl = float(sum(J.open_pnl(r) or 0.0 for r in running))
    tday = today["realised"] + today["unrealised"]
    eyebrow("Profit and loss")
    tiles([("Today", money(tday) if (today["trades"]) else "₹0", f"closed {money(today['realised'])} · running {money(today['unrealised'])}",
            "win" if tday > 0 else "loss" if tday < 0 else ""),
           ("Overall (closed)", money(perf["net"]) if perf["trades"] else "₹0", f"{perf['trades']} finished trades",
            "win" if perf["net"] > 0 else "loss" if perf["net"] < 0 else ""),
           ("Running now", money(run_pnl), f"{len(running)} trade(s) open", "win" if run_pnl > 0 else "loss" if run_pnl < 0 else ""),
           ("Win rate", f"{perf['win_rate']:.0f}%" if perf["win_rate"] is not None else "–", f"{perf['wins']} won · {perf['losses']} lost" if perf["trades"] else "no finished trade yet"),
           ("Suggestions so far", f"{len(recs)}", f"{sum(1 for r in recs if r.get('fill_price') is not None)} executed")])
    if perf["trades"]:
        with st.expander("Profit and loss curve and numbers", expanded=False):
            performance_view(closed, "dash", explain=False)
    else:
        st.caption("Profit and loss fills in after the first executed trade closes. Brokerage, taxes and slippage are not deducted.")


def _filter_options(kind: str, now: pd.Timestamp) -> list:
    allsyms = symbol_options()
    if kind == "Indices":
        return ["NIFTY 50", "BANK NIFTY"]
    recs = journal.all()
    if kind == "Suggested today":
        s = [r["symbol"] for r in recs if J.issued_date(r) == now.date()]
    elif kind == "Running / waiting":
        s = [r["symbol"] for r in recs if r["state"] in J.OPEN_STATES]
    elif kind == "Auto watchlist":
        log = journal.get_settings().get("watch_log") or {}
        day = max([d for d in log if d <= f"{now:%Y-%m-%d}"], default=None)
        s = [x["symbol"] for x in (log.get(day) or [])] if day else []
    else:
        return allsyms
    out = list(dict.fromkeys(s))
    return out or allsyms


def dash_stock(now: pd.Timestamp) -> None:
    """D + E: the filter, and the chart of the chosen stock with the live price, the plan lines and today's lines."""
    eyebrow("Stock or index")
    kind = st.radio("Filter", ["All", "Indices", "Suggested today", "Running / waiting", "Auto watchlist"], horizontal=True, key="d_filter",
                    label_visibility="collapsed")
    opts = _filter_options(kind, now)
    if kind != "All" and set(opts) == set(symbol_options()):
        st.caption("Nothing in this filter yet - showing every stock.")
    c1, c2 = st.columns([3, 2])
    choice = c1.selectbox("Select a stock or index (type to search)", opts, index=0, key="d_sym")
    tf = c2.radio("Timeframe", list(SC.INTRADAY), index=1, horizontal=True, key="d_tf")
    with st.expander("Not in the list? Type any NSE code", expanded=False):
        custom = st.text_input("NSE symbol", value="", placeholder="e.g. DMART", key="d_custom")
    sym = custom.strip().upper() or choice
    in_wl = sym in wl_list
    if st.button("Remove from my watchlist" if in_wl else "Add to my watchlist", key="d_wl"):
        journal.set_watchlist([s for s in wl_list if s != sym] if in_wl else wl_list + [sym])
        st.rerun()
    with st.spinner(f"Reading {sym}…"):
        v = build_view(sym, tf, now)
    rec, res, sug = v["rec"], v["res"], v["sug"]
    show_tf = rec["tf"] if rec else tf
    raw = v["frames"].get(show_tf)
    if raw is None or len(raw) == 0:
        note("No price data came back for this symbol. Check the NSE code (for example RELIANCE) or wait a minute - Yahoo may be busy.", "warn")
        return
    ltp, chg, pct = day_change(raw, v["frames"].get("1d"))
    up, dn = (chg or 0) > 0, (chg or 0) < 0
    chg_txt = f"{chg:+,.2f} ({pct:+.2f}%)" if chg is not None else "change n/a"
    md(f'<div class="ml-glass"><div style="display:flex;flex-wrap:wrap;align-items:baseline;gap:.7rem"><span class="ml-h" style="margin:0">{esc(sym)}</span>'
       f'<span class="ml-chip tf">{esc(show_tf)}</span><span style="font-size:1.8rem;font-weight:800;font-variant-numeric:tabular-nums">{inr(ltp)}</span>'
       f'<span class="{"ml-pos" if up else "ml-neg" if dn else "ml-flat"}" style="font-size:1rem">{esc(chg_txt)}</span>'
       f'<span class="ml-status" style="margin:0">last candle {esc(raw.index[-1].strftime("%d %b %H:%M"))}</span></div></div>')
    if rec is not None and rec["tf"] != tf:
        note(f"A call for {sym} is running on the {rec['tf']} timeframe, so that is what is shown.", "accent")
    parts, lines, atr = None, [], None
    if rec is not None:                                              # an executed call: its levels are locked
        d = J.describe(rec, now)
        buy = rec["side"] == "long"
        if rec["state"] == "PENDING":
            act = "WAITING - LIMIT ORDER"
        elif rec["state"] == "ACTIVE" and d["window_open"]:
            act = "EXECUTED - ENTER NOW"
        else:
            act = d["badge"]
        md(banner_html("▲ BUY SIDE · CALL" if buy else "▼ SELL SIDE · PUT", "buy" if buy else "sell", act, False, rec["trigger_text"], fno_line(rec, sym)))
        g_label = "Executed at %s marks" % SC._m(rec["score"])
        g_sub = "Levels locked at %s - they do not change until the call finishes." % hm(rec["issued_at"])
        md('<div class="ml-glass">' + gauge_html(rec["score"], g_label, g_sub) + "</div>")
        plan_grid(rec)
        lines, atr, parts = plan_lines(rec["entry"], rec["stop"], rec["t1"], rec["t2"], rec["side"]), rec.get("atr"), rec.get("parts")
        if rec["state"] in J.OPEN_STATES and st.button("Drop this call (I will not take it)", key=f"drop_{rec['id']}"):
            journal.cancel(rec["id"], J.ist_now())
            st.rerun()
    elif res is not None:
        parts = res.get("parts")
        plan = res.get("plan")
        sc = res.get("scores") or {}
        if res["action"] == "SUGGEST" and plan:
            buy = plan["side"] == "long"
            md(banner_html("▲ BUY SIDE · CALL" if buy else "▼ SELL SIDE · PUT", "buy" if buy else "sell", f"SUGGESTION - {SC._m(res['score'])} MARKS",
                           False, res["when"], fno_line(plan, sym)))
            st.caption("Recorded in Trades → Suggestion Box. It is NOT executed - execution needs "
                       f"{SC._m(execute_at)} marks.")
            lines, atr = plan_lines(plan["entry"], plan["stop"], plan["t1"], plan["t2"], plan["side"]), plan.get("atr")
        else:
            side = res.get("side_text") or ""
            sub = (f"Buy {SC._m(sc['long'])} · Sell {SC._m(sc['short'])} marks" if sc.get("long") is not None and sc.get("short") is not None else "")
            md(banner_html(None, "closed", res.get("headline", "NO TRADE"), True, res.get("when", "")))
            if res.get("score") is not None and math.isfinite(res["score"]) and parts:
                md(f'<div class="ml-glass">{gauge_html(res["score"], f"Best side so far: {side}", sub)}</div>')
            if res.get("watch"):
                st.caption("Waiting for: " + res["watch"])
        if v.get("last") is not None and v["last"]["state"] == "CLOSED" and J.issued_date(v["last"]) == now.date():
            note(f"Last on this symbol today: {v['last']['side_text']} {v['last']['tf']} at {hm(v['last']['issued_at'])} - {J.status_word(v['last'])}.")
    chart_block("dash", raw, show_tf, lines, atr, sym, v.get("dlv"))
    if parts:
        with st.expander("The four parts - what each one found (25 marks each)", expanded=True):
            md(parts_html(parts))
            st.caption("DATA1 candle volume · DATA2 volume by price · DATA3 price action · S&R support / resistance. Buyer / seller dominance is "
                       "ESTIMATED from candle data - Yahoo has no real order flow." + (f" Volume: {res['vol_source']}" if res and res.get("vol_source") else ""))
    levels_panel(v.get("dlv"), "Today's support and resistance - from the open price")
    if rec is not None and rec.get("fno"):
        fno_calculator(rec, sym, rec["fno"])
    elif res is not None and res.get("plan") and res["plan"].get("fno"):
        with st.expander(f"F&O idea: {res['plan']['fno'].get('headline', '')}"):
            for line in res["plan"]["fno"].get("lines", []):
                st.markdown("• " + line)


def render_dashboard() -> None:
    now = J.ist_now()
    scanner.track_if_stale(now)
    if PO.phase(now)["key"] in ("preopen", "preopen2"):
        note("The pre-open session is running. See Market for the pre-open analysis. The strategy starts reading candles after the open.", "accent")
    index_cards(now)
    dash_pnl(now)
    dash_stock(now)


# --------------------------------------------------------------------------
# settings and guide (outside the live-refresh area, so a change redraws the whole page)
# --------------------------------------------------------------------------
GUIDE = """
**The strategy - four parts, 25 marks each**
1. **Candle volume (DATA1)** - when a candle closes, who was stronger inside it: buyers or sellers. Buyer / seller dominance is ESTIMATED from the
   candle (close position, body, wicks, volume).
2. **Price volume (DATA2)** - at which prices most of the volume traded (volume by price) and whether buyers or sellers dominate those prices.
3. **Price action (DATA3)** - candle patterns (hammer, engulfing, strong close, spring / failed break, held breakout), checked against DATA1 before they count.
4. **Support / resistance** - a safety check. From the day's open price: 2 supports + 2 resistances where heavy volume traded. A break of the outer line
   that holds redraws the lines; the chart erases the old ones, the record keeps them.

**What the marks do**: 80+ marks = a suggestion appears in Trades → Suggestion Box. 90+ marks = the order is executed (recorded and followed to target,
stop-loss or the 3:15 PM square-off). You can change 80 / 90 in Settings. A side must also lead the other side by 12 marks. Nothing else blocks a
suggestion - there is no "stop after 3 losses" rule and no limit on how many suggestions come.

**BTST** - at the end of the day (from 3:00 PM, no time window) the same four parts are read on the day's candles. Only symbols that meet the
strategy are recorded. Overnight stops are widened to survive a normal gap. Remember: after 3:30 PM you cannot buy at the day's closing price in real life.

**Dashboard** - Nifty and Bank Nifty, today's lines, profit and loss, any stock's chart. **Trades** - every suggestion by date. **Market** - pre-open,
sentiment, FII / DII timing (estimate), news. **Watchlist** - the symbols closest to the strategy today, and the back-test.

**Keep it running with the page closed**: the file `.github/workflows/market-lens-scan.yml` makes GitHub run `scan_job.py` on market days (and in the
evening for BTST). Data and settings are saved to the `data` branch of your repository once `GITHUB_TOKEN` and `GITHUB_REPO` are in Streamlit Secrets.

**Honest limits** - the marks are rule-based weights and have NOT been proven on real markets (see Watchlist → Back-test for a first look, with small
samples). Yahoo (free) is delayed and has no real order flow or index volume (indices use an index-ETF volume proxy, labelled). The live chart refreshes
about every 30 - 60 seconds, it is not tick-by-tick. Confirm the price in your broker before any order. Gaps can jump over a stop-loss.
"""


def render_settings() -> None:
    with st.expander("Settings, saving and how it works", expanded=False):
        sec = st.radio("Section", ["Strategy and money", "Scanner", "Saving and backup", "How it works"], horizontal=True, key="set_sec",
                       label_visibility="collapsed")
        if sec == "Strategy and money":
            c1, c2 = st.columns(2)
            c1.number_input("Capital (₹)", min_value=1000, value=int(capital), step=5000, key="s_capital", on_change=save_settings)
            c2.number_input("Risk per trade (% of capital)", min_value=0.1, max_value=5.0, value=float(risk_pct), step=0.1, key="s_risk", on_change=save_settings)
            c3, c4 = st.columns(2)
            c3.slider("Suggestion appears at (marks)", min_value=60, max_value=95, value=int(min(95, max(60, suggest_at))), step=1, key="s_suggest",
                      on_change=save_settings, help="Default 80.")
            c4.slider("Order is executed at (marks)", min_value=80, max_value=100, value=int(min(100, max(80, execute_at))), step=1, key="s_execute",
                      on_change=save_settings, help="Default 90. Never lower than the suggestion mark.")
            _firsts = ["09:30", "09:45", "10:00", "10:15", "10:30"]
            st.selectbox("No new suggestion before", _firsts, index=_firsts.index(first_entry) if first_entry in _firsts else 1, key="s_first",
                         on_change=save_settings, help="The first candles of the day are noisy. Last new entry is 2:45 PM; open trades are squared off at 3:15 PM.")
            st.caption("There is no cap on suggestions, no cool-down and no 'stop after losses' rule - whatever meets the strategy is suggested.")
            st.checkbox("NIFTY / BANK NIFTY ideas need a fresh option-chain file", value=chain_required, key="s_chain_req", on_change=save_settings,
                        help="ON: the index decision, stop-loss and targets are taken from the file you upload in Market > Option chain. "
                             "With no valid file there is no index idea. OFF: the index runs on the price strategy alone. Stocks never use it.")
            st.number_input("A chain file stays valid for (minutes)", min_value=15, max_value=240, value=int(min(240, max(15, chain_max_age))), step=15,
                            key="s_chain_age", on_change=save_settings,
                            help="The option chain changes all day, so an old file is ignored. Upload a new one and it replaces the old one at once.")
        elif sec == "Scanner":
            st.checkbox("Auto-scanner ON (records suggestions and calls by itself)", value=scan_on, key="s_scan", on_change=save_settings)
            st.multiselect("Scanner timeframes", list(SC.INTRADAY), default=scan_tfs, key="s_tfs", on_change=save_settings)
            _scopes = list(FD.SCAN_SCOPES)
            st.selectbox("What the scanner watches", _scopes, index=_scopes.index(scan_scope) if scan_scope in _scopes else 0,
                         format_func=lambda k: FD.SCAN_SCOPES[k], key="s_scope", on_change=save_settings)
            st.checkbox("Live refresh (chart and numbers update about every 30 seconds while the market is open)", value=live_mode, key="s_live", on_change=save_settings)
            st.checkbox("End-of-day BTST suggestions ON", value=btst_on, key="s_btst", on_change=save_settings)
            st.caption("More timeframes and symbols = more Yahoo requests. 15m on the Nifty 50 is a good start. The background job on GitHub uses these settings too.")
        elif sec == "Saving and backup":
            backup_panel()
        else:
            st.markdown(GUIDE)

ML_DONE.append(3)        # end of part 3 - if this line is missing, the file was cut off while copying
