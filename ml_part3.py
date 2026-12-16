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
    with st.expander("Today's support and resistance lines - from the open price", expanded=False):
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


def _short(text: str, n: int = 170) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "..."


def index_cards(now: pd.Timestamp) -> None:
    """NIFTY 50 and BANK NIFTY F&O at a glance: what the market is doing and whether there is a call (BUY CE / BUY PE)."""
    cards = []
    for sym in ("NIFTY 50", "BANK NIFTY"):
        try:
            v = build_view(sym, "15m", now)
            raw = v["frames"].get("15m")
            daily = v["frames"].get("1d")
            px = float(raw["Close"].iloc[-1])
            chg = (float(daily["Close"].iloc[-1]) / float(daily["Close"].iloc[-2]) - 1.0) * 100.0 if daily is not None and len(daily) > 1 else None
            done = AD.completed(v["frames"], now)
            sv = AD.stance(sym, "15m", done, now, E.analyze(done, "15m", None))
        except Exception as exc:
            cards.append(f'<div class="c avoid"><div class="n">{esc(sym)}</div><div class="d">No reading right now ({esc(str(exc)[:60])}).</div></div>')
            continue
        rec, res = v["rec"], v["res"]
        head = f'<div class="n">{esc(sym)} <span class="p">{inr(px)}' + (f" · {chg:+.2f}% today" if chg is not None else "") + "</span></div>"
        if rec is not None:
            d = J.describe(rec, now)
            cls = "buy" if rec["side"] == "long" else "sell"
            f = rec.get("fno") or {}
            body = (f'<div class="w">{"BUY" if rec["side"] == "long" else "SELL"} SIDE - {esc(d["badge"])}</div>'
                    f'<div class="f">{esc(f.get("headline", ""))}</div>'
                    f'<div class="d">Entry {inr(rec["entry"])} · SL {inr(rec["stop"])} · T1 {inr(rec["t1"])} · T2 {inr(rec["t2"])}</div>')
        else:
            cls = {"avoid": "avoid", "buy": "buy", "sell": "sell"}.get(sv.get("cls"), "")
            why = res["when"] if res else ""
            body = f'<div class="w">{esc(sv["word"])}</div><div class="d">No call now. {esc(_short(why))}</div>'
        cards.append(f'<div class="c {cls}">{head}{body}</div>')
    md('<div class="ml-idx">' + "".join(cards) + "</div>")


def render_instrument(now: pd.Timestamp) -> None:
    c1, c2 = st.columns(2)
    choice = c1.selectbox("Symbol", symbol_options(), index=0, key="t_sym")
    custom = c2.text_input("Or type any NSE symbol", value="", placeholder="e.g. DMART", key="t_custom")
    c3, c4 = st.columns([3, 2])
    tf = c3.radio("Timeframe", TF_CHOICES, index=DEFAULT_TF_INDEX, horizontal=True, key="t_tf")
    sym = (custom.strip().upper() or choice)
    in_wl = sym in wl_list
    if c4.button("Remove from watchlist" if in_wl else "Add to watchlist", key="t_wl"):
        journal.set_watchlist([s for s in wl_list if s != sym] if in_wl else wl_list + [sym])
        st.rerun()
    with st.spinner(f"Reading {sym}…"):
        v = build_view(sym, tf, now)
    rec, res = v["rec"], v["res"]
    show_tf = rec["tf"] if rec else tf
    raw = v["frames"].get(show_tf)
    if raw is None or len(raw) == 0:
        note("No price data came back for this symbol. Check the NSE code (for example RELIANCE) or wait a minute - Yahoo may be busy.", "warn")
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
    # everything below is detail: one collapsed row each
    render_day_levels(dlv, sym, show_tf, now, "trade")
    if rec is not None:
        scorecard_view(rec.get("scorecard"), rec["score"], float(min_score), "Why this call - every factor checked")
        fno_block(rec, sym)
    elif res is not None and res.get("scorecard"):
        scorecard_view(res["scorecard"], res.get("score"), float(min_score), "Why no call - every factor checked")
    with st.expander("Zones, volume and price action (live - may change; a locked call never does)"):
        advanced_view(sym, show_tf, v["frames"], now)


# ---- the Trades tab (suggestion box) ----------------------------------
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
    if r.get("kind") == "btst":
        by = _tfmt(r.get("exit_by") or r.get("expires_at"), issued)
        if r["state"] == "ACTIVE":
            return f'{sug} · bought at the close, {inr(r.get("fill_price") or r["entry"])} · exit by <b>{esc(by)}</b>'
        return (f'{sug} · bought {inr(r.get("fill_price") or r["entry"])} · closed <b>{esc(_tfmt(r.get("exit_time"), issued))}</b> '
                f'at {inr(r.get("exit_price"))}')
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
    tf_chip = '<span class="ml-chip tf">BTST</span>' if r.get("kind") == "btst" else f'<span class="ml-chip tf">{esc(r["tf"])}</span>'
    pnl = r["pnl_amount"] if r["state"] == "CLOSED" else J.open_pnl(r)
    det_cls = "win" if (pnl or 0) > 0 and r.get("fill_price") else "loss" if (pnl or 0) < 0 else ""
    det = esc(d["detail"])
    if pnl is not None and r.get("fill_price") is not None and r["state"] == "CLOSED":
        det = f'{esc(d["badge"].title())} · P&amp;L <b>{esc(money(pnl))}</b>'
    elif pnl is not None and r["state"] == "ACTIVE":
        det = f'Running P&amp;L <b>{esc(money(pnl))}</b>'
    f = r.get("fno") or {}
    opt = (f'<div class="opt"><b>{esc(f.get("headline", ""))}</b> · strike {esc(f.get("strike_text", ""))}</div>' if f else "")
    kind = ("act" if r["state"] == "ACTIVE" else "wait" if r["state"] == "PENDING"
            else "" if r.get("fill_price") is not None else "skip")
    return (f'<div class="ml-call {kind}"><div class="top"><span class="sym">{esc(r["symbol"])}</span>'
            f'{tf_chip}{chip}<span class="ml-badge {esc(d["tone"])}">{esc(d["badge"])}</span></div>'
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
    title = f"End-of-day report - {sel:%a %d %b}" + (" (so far - market still open)" if live_day else "")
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
        b1.download_button("Download report (text)", data=J.day_report_text(rep), file_name=f"market_lens_report_{sel:%Y-%m-%d}.txt",
                           mime="text/plain", key="dl_eod_txt")
        b2.download_button("Download trades (CSV)", data=pd.DataFrame(rep["rows"]).to_csv(index=False),
                           file_name=f"market_lens_trades_{sel:%Y-%m-%d}.csv", mime="text/csv", key="dl_eod_csv")
        st.caption("Brokerage, taxes and slippage are not deducted. P&L is for the stock / index itself, not for option premiums.")


def render_trades() -> None:
    """Trades tab: every suggestion of a day (intraday calls), in four plain sections, plus the day report."""
    now = J.ist_now()
    scanner.track_if_stale(now)
    recs = journal.intraday_records()
    today = now.date()
    sel = st.date_input("Date", value=today, max_value=today, key="box_date", format="DD/MM/YYYY")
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
    c1, c2 = st.columns([1, 3])
    if c1.button("Check now", key="scan_now", help="Scanning is automatic. This only forces a check right now."):
        with st.spinner("Scanning…"):
            out = scanner.scan_once()
        st.caption(f"Scanned {out['scanned']} · new calls {len(out['issued'])}" + (f" · {out['errors'][0]}" if out["errors"] else ""))
    c2.caption(f"Scanning is automatic: {', '.join(scanner.cfg['tfs'])} on {len(scanner.cfg['symbols'])} symbols"
               + (" · by the background job" if journal.job_alive() else "") + (" · market closed" if not AD.session_open(now) else ""))

    rows = [r for r in recs if J.issued_date(r) == sel]
    if not rows:
        note("No suggestions on this date. A call appears only when every check passes - most of the day there is nothing "
             "to do, and that is fine.")
    else:
        md(f'<div class="ml-note accent">{day_narrative(rep)}</div>')

    def _k(r, key):
        return str(r.get(key) or r.get("issued_at") or "")
    active = sorted([r for r in rows if r["state"] == "ACTIVE"], key=lambda r: _k(r, "entry_time"), reverse=True)
    waiting = sorted([r for r in rows if r["state"] == "PENDING"], key=lambda r: _k(r, "issued_at"), reverse=True)
    closed = sorted([r for r in rows if r["state"] == "CLOSED" and r.get("fill_price") is not None],
                    key=lambda r: _k(r, "exit_time"), reverse=True)
    skipped = sorted([r for r in rows if r["state"] == "CLOSED" and r.get("fill_price") is None],
                     key=lambda r: _k(r, "issued_at"), reverse=True)
    _sec("act", "Active - executed, running now", len(active))
    _cards(active, now, "No active trade.")
    _sec("wait", "Waiting - order placed, not executed yet", len(waiting))
    _cards(waiting, now, "No waiting order.")
    _sec("done", "Closed", len(closed))
    _cards(closed, now, "No closed trade yet.")
    if skipped:
        _sec("skip", "Never executed - expired or dropped", len(skipped))
        _cards(skipped, now, "")
    render_eod(rep, sel, now)
    with st.expander("Performance - all days", expanded=False):
        performance_view([r for r in recs if r.get("source", "live") == "live"], "live")


def render_trade() -> None:
    now = J.ist_now()
    ms = market_now(now)
    market_banner(ms)
    market_warning(ms, now)
    if PO.phase(now)["key"] in ("preopen", "preopen2"):
        note("The pre-open session is running. See Market → Pre-open for the global cues, news and the pre-open order book. "
             "New calls start only after 9:30 AM.", "accent")
    index_cards(now)
    render_instrument(now)
    st.caption("These rules are NOT back-tested on real market data. Paper-trade them first and keep your risk small.")


# --------------------------------------------------------------------------
# tab 4 - Analyze (the full engine read-out; the headline comes from the same reading as the Trade tab)
# --------------------------------------------------------------------------
def render_analyze():
    c1, c2, c3 = st.columns([2, 2, 1])
    choice = c1.selectbox("Symbol", symbol_options(), index=0, key="a_sym")
    custom = c2.text_input("Or type any NSE symbol", value="", placeholder="e.g. DMART", key="a_custom")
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
    sv = AD.stance(sym, primary, done, now, res)
    v = res["verdict"]
    if sv["ok"] and sv["cls"] == "avoid":
        md(f'<div class="ml-banner avoid"><div class="ml-avoid-title">{esc(sym)} · {esc(sv["word"])}</div>'
           f'<div class="ml-sub">{esc(sv["line"])}</div></div>')
    elif sv["ok"]:
        md(banner_html(f"{sym} · {sv['word']}", sv["cls"], "", False, sv["line"]))
    else:
        md(banner_html(f"{sym} · {v['stance']}", "buy" if v["stance"] == "BULLISH" else "sell" if v["stance"] == "BEARISH" else "",
                       "", False, v["action"]))
    if not _is_index(sym):
        ms = market_now(now)
        if ms and ms.get("ok") and ms["bad"]:
            note(f"NIFTY 50 is {ms['word'].lower()} right now - new stock calls are paused unless the stock trends strongly on its own.", "warn")
    st.caption(f"Based on closed candles up to {res['asof']:%d %b %H:%M} ({primary}). The Trade tab holds the actual entry / "
               "stop-loss / target calls - they are decided there and then locked.")
    mtf = res["mtf"]
    day = sv.get("day") if sv.get("ok") else None
    day_tile = ((day["label"], f"{day['chg_pct']:+.2f}% vs yesterday") if (day and day.get("available")) else ("n/a", "intraday timeframes only"))
    tiles([("Price", inr(res["price"]), ""), ("Today", day_tile[0], day_tile[1]),
           ("Trend reading", f"{res['bias']['score']:+.0f}", res["bias"]["label"] + " (slow - looks back 20-50 candles)"),
           ("Confluence", f"{res['confidence']['score']:.0f}/100", res["confidence"]["label"]),
           ("Phase", res["phase"]["phase"].split(" (")[0], res["phase"]["sub"]),
           ("Volatility", res["volatility"]["regime"], f"ATR {inr(res['volatility']['atr_pct'])}% of price"),
           ("Timeframe alignment", f"{mtf['alignment_pct']:.0f}%" if E.isnum(mtf["alignment_pct"]) else "n/a", mtf["label"])])
    dlv = day_levels_for(frames[primary], frames.get("1d"), primary, now, sym, "analyze")
    chart_block("analyze", frames[primary], primary, [], None, sym, dlv)
    render_day_levels(dlv, sym, primary, now, "analyze")
    conf = res["confidence"]
    with st.expander("Verdict and trend", expanded=True):
        st.write(v["summary"])
        st.write(f"**Agreeing:** {', '.join(conf['agree']) or 'none'}")
        st.write(f"**Conflicting:** {', '.join(conf['conflict']) or 'none'}")
        if conf["penalties"]:
            st.write("**Reduced by:** " + "; ".join(conf["penalties"]))
        st.write(res["bias"]["summary"])
        st.write(res["trend"]["stack"])
        if len(mtf["matrix"]):
            html_table(mtf["matrix"])
        st.caption("Confluence counts how many independent signals agree. It is not a win-rate.")
    with st.expander("Momentum, phase and volatility"):
        st.write(res["momentum"]["summary"])
        st.write(res["phase"]["summary"])
        st.write(res["volatility"]["summary"])
    with st.expander("Structure and zones"):
        s_ = res["structure"]
        st.write(f"**{s_['status']}** · {s_['summary']}")
        st.write(res["zones"]["summary"])
        st.write(mtf["summary"])
    with st.expander("Volume and context"):
        st.write(res["liquidity"]["summary"])
        for line in res["context"]["lines"]:
            st.write("• " + line)


# --------------------------------------------------------------------------
# tab 5 - BTST (buy near the close, sell next morning - recorded automatically between 3:15 and 3:30 PM)
# --------------------------------------------------------------------------
def _btst_cards(rows: list, now: pd.Timestamp, empty: str) -> None:
    _cards(sorted(rows, key=lambda r: r["issued_at"], reverse=True), now, empty)


def _btst_day_table(recs: list) -> pd.DataFrame:
    out = []
    for day in J.date_options(recs):
        s_ = J.day_stats(recs, day)
        out.append({"Date": f"{day:%a %d %b}", "Calls": s_["suggestions"], "Buy": s_["buy_calls"], "Sell": s_["sell_calls"],
                    "Holding": s_["running"], "Closed": s_["closed"], "Won": s_["wins"], "Lost": s_["losses"],
                    "Net P&L (Rs)": round(s_["realised"], 2)})
    return pd.DataFrame(out)


def render_btst():
    now = J.ist_now()
    recs = journal.btst_records()
    last = journal.get_settings().get("btst_last") or {}
    cap = int(btst_max)
    ws = BTS.window_state(now)
    today_s = f"{now:%Y-%m-%d}"
    if not btst_on:
        note("BTST recording is switched off (Settings → BTST).", "warn")
    elif ws == "OPEN":
        note("The BTST window is open (3:15 - 3:30 PM). Calls are checked and recorded automatically - you do not need to press anything.", "good")
    elif ws == "BEFORE":
        note("BTST calls are checked and recorded automatically between 3:15 and 3:30 PM, after the whole day (price, volume, "
             "last hour, Nifty) can be read. Nothing is issued before that.")
    elif ws == "AFTER":
        note("Today's BTST window is over. Calls recorded today are listed below; the next check is the next trading day at 3:15 PM.")
    else:
        note("Weekend - the next BTST check is the next trading day at 3:15 PM.")
    today_rows = [r for r in recs if J.issued_date(r) == now.date()]
    holding = [r for r in recs if r["state"] == "ACTIVE"]
    closed = [r for r in recs if r["state"] == "CLOSED" and r.get("fill_price") is not None]
    p = J.performance(closed, float(capital))
    tiles([("Today's calls", f"{len(today_rows)} of {cap}", "most per day"),
           ("Holding overnight", f"{len(holding)}", "exit by 10:30 AM next trading day"),
           ("Closed calls", f"{len(closed)}", f"{p['wins']} won · {p['losses']} lost" if closed else "none yet"),
           ("Win rate", f"{p['win_rate']:.0f}%" if p["win_rate"] is not None else "–", ""),
           ("Net P&L", money(p["net"]) if closed else "₹0", "all BTST calls", "win" if p["net"] > 0 else "loss" if p["net"] < 0 else "")])

    dates = J.date_options(recs) or [now.date()]
    if now.date() not in dates:
        dates = [now.date()] + dates
    sel = st.selectbox("Date", dates, format_func=lambda d: f"{d:%a %d %b %Y}", key="btst_date")
    rows = [r for r in recs if J.issued_date(r) == sel]
    _sec("act", "Calls", len(rows))
    _btst_cards(rows, now, "No BTST call on this date.")
    if not rows and last.get("date") == f"{sel:%Y-%m-%d}":
        st.markdown(f"**Why none:** the {last.get('time', '')} check read {last.get('scanned', 0)} symbols and "
                    f"{last.get('passed', 0)} passed every check. {last.get('market', '')}")
        near = last.get("near") or []
        if near:
            html_table(pd.DataFrame([{"Symbol": n["symbol"], "Side": "BUY" if n["side"] == "long" else "SELL (PUT)", "Score": n["score"],
                                      "Stopped by": n["why"]} for n in near]))
            st.caption("The closest misses. A call needs EVERY check to pass: price, volume, last hour, Nifty, room to move, risk size.")
    elif not rows and sel == now.date() and ws in ("BEFORE", "WEEKEND"):
        st.caption("The check has not run yet today.")
    if len(recs):
        st.markdown("**Day by day**")
        html_table(_btst_day_table(recs), max_rows=60)
    if closed:
        with st.expander("Performance - all BTST calls", expanded=False):
            performance_view(closed, "btst")

    with st.expander("Check candidates now (nothing is recorded)", expanded=False):
        st.caption("A preview using today's candles so far. The real, recorded check runs by itself from 3:15 PM, when the day is "
                   "almost complete - volume is projected to a full day, so earlier previews are less reliable.")
        if st.button("Check now", key="btst_preview_btn"):
            with st.spinner(f"Reading {len(universe)} symbols, both sides… (about 20-60 seconds)"):
                syms = list(dict.fromkeys(list(universe) + ["NIFTY 50"]))
                try:
                    prefetch(syms, ["1d", "15m"])
                except Exception:
                    pass
                scan = BTS.scan(syms, lambda x: fetch(x, "1d"), lambda x: fetch(x, "15m"), fetch("NIFTY 50", "1d"), J.ist_now(),
                                float(capital), float(risk_pct), float(threshold), float(cost_pct), 6)
            st.session_state["btst_preview"] = scan
        pv = st.session_state.get("btst_preview")
        if pv:
            st.caption(f"{pv['market'].get('note', '')} Read at {pv['time']:%H:%M} · {pv['scanned']} symbols · {pv['passed']} passed.")
            table = []
            for r in sorted([r for r in pv["results"] if r.get("score") == r.get("score") and r["score"] >= 45],
                            key=lambda r: (r["passed"], r["score"]), reverse=True)[:25]:
                fno = (r["plan"] or {}).get("fno", {}).get("headline", "")
                table.append({"Symbol": r["symbol"], "Side": "BUY" if r["side"] == "long" else "SELL (PUT)", "Score": round(r["score"]),
                              "Result": "Passes" if r["passed"] else "Blocked", "Idea": fno,
                              "Main reason": "" if r["passed"] else (r["blockers"][0] if r["blockers"] else "")})
            if table:
                html_table(pd.DataFrame(table), max_rows=30)
            else:
                note("No symbol scores anywhere near the bar right now.")
    st.caption("BTST holds a position overnight: gaps, news and results can jump past any stop-loss. Quantity here is smaller than for an "
               "intraday call. Check results and news dates yourself - this tool cannot see them.")

ML_DONE.append(3)        # end of part 3 - if this line is missing, the file was cut off while copying
