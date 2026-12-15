# Market Lens - part 3 of 4 (continues ml_part2.py). Loaded by app.py - do not run on its own.
# ---- today's support / resistance from the open price ---------------------------------
DL_TRIGGERS = {"When both lines on a side break (R2 / S2) - fewer redraws": "outer",
               "As soon as the first line breaks (R1 / S1) - more redraws": "first"}


def day_levels_for(raw, daily, tf: str, now: pd.Timestamp, sym: str, ns: str = "trade"):
    if tf not in AD.INTRADAY or raw is None or len(raw) == 0:
        return None
    trig = DL_TRIGGERS.get(st.session_state.get(f"dl_trig_{ns}"), "outer")
    try:
        has_today = bool((raw.index.normalize() == now.normalize()).any())
        past = now.weekday() >= 5 or (now.hour * 60 + now.minute) > 15 * 60 + 30
        use_now = None if (past and not has_today) else now          # weekend / evening: show the last session
        return DS.day_levels(raw, daily, tf, use_now, trigger=trig, is_index=_is_index(sym))
    except Exception as exc:
        return {"ok": False, "why": f"Day levels are unavailable right now ({exc}).", "sets": [], "events": []}


def render_day_levels(dlv, sym: str, tf: str, now: pd.Timestamp, ns: str = "trade") -> None:
    if tf not in AD.INTRADAY:
        return
    with st.expander("📐 Today's support & resistance - from the open price", expanded=True):
        if not dlv or not dlv.get("ok"):
            note((dlv or {}).get("why") or "Day levels are not available.")
        else:
            act, px = dlv["active"], dlv["price"]
            n = len(dlv["sets"])
            day_txt = f"{dlv['day']:%a %d %b}"
            md(f'<div class="ml-note accent"><b>{esc(day_txt)}</b> · open <b>{inr(dlv["open"])}</b> · now '
               f'<b>{inr(px)}</b> · {n} set{"s" if n != 1 else ""} of lines so far · lines run till the 3:30 PM close</div>')
            rows = []
            for cls, ln in [("rs", x) for x in reversed(act["R"])] + [("px", None)] + [("sp", x) for x in act["S"]]:
                if ln is None:
                    rows.append(f'<tr class="px"><td>▶</td><td>{inr(px)}</td><td></td><td colspan="2">price now</td></tr>')
                else:
                    dist = (ln["price"] / px - 1.0) * 100.0 if px else 0.0
                    rows.append(f'<tr class="{cls}"><td>{esc(ln["label"])}</td><td>{inr(ln["price"])}</td><td>{dist:+.2f}%</td>'
                                f'<td>{esc(ln["grade"])} {ln["strength"]:.0f}/100</td><td>{esc(ln["why"])}</td></tr>')
            md('<div class="ml-scroll"><table class="ml-table"><thead><tr><th>Line</th><th>Price</th><th>From price</th>'
               f'<th>Strength</th><th>Why it matters</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
            pos = DS.position_text(act, px)
            if pos:
                st.markdown(f"**{pos}**")
            st.caption(f"These lines were drawn from {inr(act['anchor'])} at {hm(act['start'])} ({act['reason'].lower()}). "
                       "They stay until a candle CLOSES beyond them; then two new supports + two new resistances are drawn "
                       "around the new price, the old lines fade on the chart, and everything is recorded below.")
            st.markdown("**History of today's lines (newest first)**")
            hist = []
            for i, st_ in enumerate(dlv["sets"]):
                live = i == n - 1
                r_, s_ = st_["R"], st_["S"]
                hist.append({"From": hm(st_["start"]), "Until": "close" if live else hm(st_["end"]), "Drawn because": st_["reason"],
                             "R2": r_[1]["price"] if len(r_) > 1 else None, "R1": r_[0]["price"] if r_ else None,
                             "S1": s_[0]["price"] if s_ else None, "S2": s_[1]["price"] if len(s_) > 1 else None,
                             "Status": "ACTIVE" if live else f"faded - {st_['broken']} broken"})
            html_table(pd.DataFrame(hist[::-1]))
            for e in dlv["events"][::-1][:8]:
                st.caption(f"{hm(e['time'])} · {e['text']}")
        st.radio("Draw new lines", list(DL_TRIGGERS), key=f"dl_trig_{ns}",
                 help="Lines are only ever moved after a candle has CLOSED beyond them, so a quick spike does not redraw them.")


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
    dlv = day_levels_for(raw, daily, show_tf, now, sym, "trade")
    chart_block("trade", raw, show_tf, lines, atr, sym, dlv)
    render_day_levels(dlv, sym, show_tf, now, "trade")
    if rec is not None:
        st.caption("Purple = entry · red = stop-loss · green = targets. Apart from today's thin support / resistance lines, "
                   "nothing else is drawn on purpose.")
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
def _tfmt(ts, ref=None) -> str:
    """'10:15 AM' - the date is added when it is not the day of `ref`."""
    try:
        t = pd.Timestamp(ts)
    except Exception:
        return "-"
    if pd.isna(t):
        return "-"
    same = ref is None or pd.isna(pd.Timestamp(ref)) or pd.Timestamp(ref).date() == t.date()
    return t.strftime("%I:%M %p").lstrip("0") if same else t.strftime("%d %b %I:%M %p").lstrip("0")


def times_html(r: dict, now: pd.Timestamp) -> str:
    """When it was suggested, when it was executed, when it closed - in one line."""
    issued = r["issued_at"]
    sug = f'Suggested <b>{esc(_tfmt(issued))}</b>'
    filled = r.get("fill_price") is not None or r["state"] == "ACTIVE"
    if r["state"] == "PENDING":
        return (f'{sug} · <b>not executed yet</b> - waiting for price to reach {inr(r["entry"])} · valid till '
                f'<b>{esc(_tfmt(r.get("expires_at"), issued))}</b>')
    ex = f'executed <b>{esc(_tfmt(r.get("entry_time") or issued, issued))}</b> at {inr(r.get("fill_price") or r["entry"])}'
    if r["state"] == "ACTIVE":
        return f'{sug} · {ex} · running for <b>{esc(J.held_text(J.held_minutes(r, now)))}</b>'
    if filled:
        return (f'{sug} · {ex} · closed <b>{esc(_tfmt(r.get("exit_time"), issued))}</b> at {inr(r.get("exit_price"))} · '
                f'held <b>{esc(J.held_text(J.held_minutes(r, now)))}</b>')
    return f'{sug} · <b>never executed</b> ({esc(J.status_word(r).lower())}) · ended <b>{esc(_tfmt(r.get("exit_time"), issued))}</b>'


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
    kind = ("act" if r["state"] == "ACTIVE" else "wait" if r["state"] == "PENDING"
            else "" if r.get("fill_price") is not None else "skip")
    return (f'<div class="ml-call {kind}"><div class="top"><span class="sym">{esc(r["symbol"])}</span>'
            f'<span class="ml-chip tf">{esc(r["tf"])}</span>{chip}<span class="ml-badge {esc(d["tone"])}">{esc(d["badge"])}</span></div>'
            f'<div class="lv">Entry <b>{inr(r["entry"])}</b> · SL <b>{inr(r["stop"])}</b> · T1 <b>{inr(r["t1"])}</b> · '
            f'T2 <b>{inr(r["t2"])}</b> · Qty {r["qty"]}</div>{opt}<div class="det {det_cls}">{det}</div>'
            f'<div class="tm">{times_html(r, now)}</div>'
            f'<div class="foot">{esc(hm(r["issued_at"]))}</div></div>')


def day_narrative(rep: dict) -> str:
    s_, ex = rep["stats"], rep["exits"]
    stops = ex.get("Stop-loss", 0)
    targets = sum(v for k, v in ex.items() if k.startswith("Target"))
    return (f"<b>{s_['suggestions']}</b> suggestion(s): {s_['buy_calls']} buy side, {s_['sell_calls']} sell side. "
            f"<b>{s_['trades']}</b> executed - {stops} hit the stop-loss, {targets} reached a target, {rep['running']} still running. "
            f"{rep['waiting']} waiting, {s_['not_entered']} never triggered. "
            f"Closed trades {esc(money(rep['perf']['net'] if rep['perf']['trades'] else 0.0))} · running {esc(money(rep['open_pnl']))}.")


def _sec(cls: str, title: str, n: int) -> None:
    md(f'<div class="ml-sec {cls}">{esc(title)} <span class="n">{n}</span></div>')


def _cards(items: list, now: pd.Timestamp, empty: str) -> None:
    if not items:
        md(f'<div class="ml-note">{esc(empty)}</div>')
        return
    for r in items:
        md(call_card(r, now))


def eod_notes(rep: dict) -> list:
    """A few plain observations from the numbers - nothing that is not in them."""
    out = []
    s_, pf, ex = rep["stats"], rep["perf"], rep["exits"]
    if s_["suggestions"] >= 3 and (s_["buy_calls"] == 0 or s_["sell_calls"] == 0):
        word = "BUY" if s_["sell_calls"] == 0 else "SELL"
        out.append(f"All {s_['suggestions']} suggestions were {word} side - together they were one bet on the market moving one way.")
    stops = ex.get("Stop-loss", 0)
    lim = int(journal.limits.get("day_stop", 0))
    if lim and stops >= lim:
        out.append(f"{stops} stop-losses hit - the daily safety stop ({lim}) blocks new calls after this point.")
    elif stops >= 2 and pf["trades"] and stops / pf["trades"] >= 0.6:
        out.append("Most closed trades ended at the stop-loss - this is what a choppy / sideways day looks like.")
    if rep["avg_hold_min"] is not None and rep["avg_hold_min"] < 45 and pf["losses"] > pf["wins"]:
        out.append(f"Trades lasted only {J.held_text(rep['avg_hold_min'])} on average - price reversed soon after entry.")
    if pf["trades"] and pf["net"] < 0 and rep["open_pnl"] > abs(pf["net"]):
        out.append("The running trades are in profit and currently cover the realised loss - that is not final until they close.")
    return out


def render_eod(rep: dict, sel, now: pd.Timestamp) -> None:
    st_, pf = rep["stats"], rep["perf"]
    live_day = sel == now.date() and AD.session_open(now)
    title = f"📑 End-of-day report - {sel:%a %d %b}" + (" (so far - market still open)" if live_day else "")
    with st.expander(title, expanded=(not live_day and st_["suggestions"] > 0)):
        if st_["suggestions"] == 0:
            note("No suggestions on this date, so there is nothing to report.")
            return
        pft = pf["profit_factor"]
        pf_txt = ("no loss" if (pft is not None and math.isinf(pft)) else f"{pft:.2f}" if pft is not None else "-")
        tiles([("Suggestions", f"{st_['suggestions']}", f"{st_['buy_calls']} buy · {st_['sell_calls']} sell side"),
               ("Executed", f"{st_['trades']}", f"{st_['not_entered']} never triggered"),
               ("Closed trades", f"{pf['trades']}", f"{pf['wins']} won · {pf['losses']} lost · {pf['flats']} flat"),
               ("Win rate", f"{pf['win_rate']:.0f}%" if pf["win_rate"] is not None else "-", ""),
               ("Net P&L (closed)", money(pf["net"]) if pf["trades"] else "₹0", "", "win" if pf["net"] > 0 else "loss" if pf["net"] < 0 else ""),
               ("Running P&L", money(rep["open_pnl"]), f"{rep['running']} still running",
                "win" if rep["open_pnl"] > 0 else "loss" if rep["open_pnl"] < 0 else ""),
               ("Profit factor", pf_txt, "won ÷ lost"),
               ("Expectancy", money(pf["expectancy"]) if pf["expectancy"] is not None else "-",
                f"{pf['expectancy_r']:+.2f}R per trade" if pf["expectancy_r"] is not None else ""),
               ("Average win / loss", (f"{money(pf['avg_win'])} / {money(pf['avg_loss'])}" if (pf["avg_win"] is not None and pf["avg_loss"] is not None) else "-"), ""),
               ("Best / worst", (f"{money(pf['best'])} / {money(pf['worst'])}" if pf["best"] is not None else "-"), ""),
               ("Max drawdown", f"-₹{pf['max_dd']:,.0f}" if pf["max_dd"] else "₹0", f"{pf['max_dd_pct']:.1f}% of capital" if pf.get("max_dd_pct") is not None else ""),
               ("Total R", f"{rep['total_r']:+.2f}R", "sum of every trade's R"),
               ("Average holding time", J.held_text(rep["avg_hold_min"]), "closed trades")])
        if pf["trades"] == 0:
            note("No trade has closed on this date yet, so win rate, profit factor and the other ratios are blank.")
        elif pf["trades"] < 30:
            st.caption(f"Only {pf['trades']} closed trade(s) - one day is far too few to judge the rules.")
        for line in eod_notes(rep):
            st.markdown("• " + line)
        if rep["exits"]:
            st.markdown("**How the trades ended**")
            html_table(pd.DataFrame([{"Ended by": k, "Trades": v} for k, v in rep["exits"].items()]))
        for key, label in (("by_side", "Side"), ("by_tf", "Timeframe"), ("by_hour", "Entry hour"), ("by_symbol", "Symbol")):
            if rep[key]:
                st.markdown(f"**By {label.lower()}**")
                html_table(pd.DataFrame(rep[key]).rename(columns={"Group": label}))
        st.markdown("**Every suggestion of the day**")
        html_table(pd.DataFrame(rep["rows"]), max_rows=200)
        b1, b2 = st.columns(2)
        b1.download_button("⬇️ Report (text)", data=J.day_report_text(rep), file_name=f"market_lens_report_{sel:%Y-%m-%d}.txt",
                           mime="text/plain", key="dl_eod_txt")
        b2.download_button("⬇️ Trades (CSV)", data=pd.DataFrame(rep["rows"]).to_csv(index=False),
                           file_name=f"market_lens_trades_{sel:%Y-%m-%d}.csv", mime="text/csv", key="dl_eod_csv")
        st.caption("Brokerage, taxes and slippage are not deducted. P&L is for the stock / index itself, not for option premiums.")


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
    rep = J.day_report(recs, sel, float(capital), now)
    s = rep["stats"]
    wr = f"{s['win_rate']:.0f}%" if s["win_rate"] is not None else "–"
    pl = s["realised"]
    tiles([("Suggestions", f"{s['suggestions']}", f"{s['buy_calls']} buy · {s['sell_calls']} sell side"),
           ("Trades", f"{s['trades']}", f"{s['running']} running · {s['pending']} waiting"),
           ("Profit / Loss", money(pl) if s["closed"] or s["running"] else "₹0",
            f"running {money(s['unrealised'])}" if s["running"] else "closed trades only", "win" if pl > 0 else "loss" if pl < 0 else ""),
           ("Win rate", wr, f"{s['wins']} won · {s['losses']} lost" + (f" · {s['flats']} flat" if s["flats"] else ""))])
    b1, b2 = st.columns(2)
    if b1.button("🔄 Scan now", key="scan_now"):
        with st.spinner("Scanning the watch-list…"):
            out = scanner.scan_once()
        st.caption(f"Scanned {out['scanned']} · new calls {len(out['issued'])}" + (f" · {out['errors'][0]}" if out["errors"] else ""))
    b2.caption(f"Auto-scan: {', '.join(scanner.cfg['tfs'])} on {len(scanner.cfg['symbols'])} symbols"
               + (" · by the background job" if journal.job_alive() else "")
               + (" · market closed" if not AD.session_open(now) else ""))

    rows = [r for r in recs if J.issued_date(r) == sel]
    with st.expander(f"📋 Summary of suggestions - {sel:%a %d %b}", expanded=True):
        if not rows:
            md('<div class="ml-note">No suggestions on this date. A call appears here only when every check passes - '
               "most of the day there is nothing to do, and that is fine.</div>")
        else:
            md(f'<div class="ml-note accent">{day_narrative(rep)}</div>')
            cols = ["Suggested", "Symbol", "Side", "Status", "Executed", "Closed", "P&L (Rs)"]
            html_table(pd.DataFrame(rep["rows"])[cols], max_rows=200)

    def _k(r, key):
        return str(r.get(key) or r.get("issued_at") or "")
    active = sorted([r for r in rows if r["state"] == "ACTIVE"], key=lambda r: _k(r, "entry_time"), reverse=True)
    waiting = sorted([r for r in rows if r["state"] == "PENDING"], key=lambda r: _k(r, "issued_at"), reverse=True)
    closed = sorted([r for r in rows if r["state"] == "CLOSED" and r.get("fill_price") is not None],
                    key=lambda r: _k(r, "exit_time"), reverse=True)
    skipped = sorted([r for r in rows if r["state"] == "CLOSED" and r.get("fill_price") is None],
                     key=lambda r: _k(r, "issued_at"), reverse=True)
    box = st.container(height=620)
    with box:
        _sec("act", "🟢 Active trades (executed, running now)", len(active))
        _cards(active, now, "No active trade.")
        _sec("wait", "⏳ Waiting trades (order placed, not executed yet)", len(waiting))
        _cards(waiting, now, "No waiting order.")
        _sec("done", "✅ Closed trades", len(closed))
        _cards(closed, now, "No closed trade yet.")
        if skipped:
            _sec("skip", "🚫 Never executed (expired / dropped)", len(skipped))
            _cards(skipped, now, "")
    render_eod(rep, sel, now)
    with st.expander("📈 Overall performance - all days", expanded=False):
        performance_view([r for r in recs if r.get("source", "live") == "live"], "live")


def render_trade() -> None:
    now = J.ist_now()
    ms = market_now(now)
    market_banner(ms)
    market_warning(ms, now)
    if PO.phase(now)["key"] in ("preopen", "preopen2"):
        note("The pre-open session is running. See the 🌅 Pre-open tab for the global cues, news and (when NSE answers) the pre-open "
             "order book. New calls start only after 9:30 AM.", "accent")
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
    dlv = day_levels_for(frames[primary], frames.get("1d"), primary, now, sym, "analyze")
    chart_block("analyze", frames[primary], primary, [], None, sym, dlv)
    render_day_levels(dlv, sym, primary, now, "analyze")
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

ML_DONE.append(3)        # end of part 3 - if this line is missing, the file was cut off while copying
