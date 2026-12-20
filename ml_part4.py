# Market Lens - part 4 of 5 (continues ml_part3.py). Loaded by app.py - do not run on its own.
# --------------------------------------------------------------------------
# TRADES: A Suggestion Box · B Active · C Waiting · D Closed · E totals · F P&L · G win rate · H results · I history · J BTST
# Everything is by date (the date box at the top).
# --------------------------------------------------------------------------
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
    if r.get("outcome") == "SUGGESTION":
        return f'{sug} · <b>not executed</b> - {esc(SC._m(r["score"]))} marks, below the execution marks'
    if r.get("kind") == "btst":
        by = _tfmt(r.get("exit_by") or r.get("expires_at"), issued)
        if r["state"] == "ACTIVE":
            return f'{sug} · bought at the close, {inr(r.get("fill_price") or r["entry"])} · exit by <b>{esc(by)}</b>'
        return (f'{sug} · bought {inr(r.get("fill_price") or r["entry"])} · closed <b>{esc(_tfmt(r.get("exit_time"), issued))}</b> '
                f'at {inr(r.get("exit_price"))}')
    filled = r.get("fill_price") is not None or r["state"] == "ACTIVE"
    if r["state"] == "PENDING":
        return (f'{sug} · <b>waiting</b> - price has to come to {inr(r["entry"])} · valid till <b>{esc(_tfmt(r.get("expires_at"), issued))}</b>')
    ex = f'executed <b>{esc(_tfmt(r.get("entry_time") or issued, issued))}</b> at {inr(r.get("fill_price") or r["entry"])}'
    if r["state"] == "ACTIVE":
        return f'{sug} · {ex} · running for <b>{esc(J.held_text(J.held_minutes(r, now)))}</b>'
    if filled:
        return (f'{sug} · {ex} · closed <b>{esc(_tfmt(r.get("exit_time"), issued))}</b> at {inr(r.get("exit_price"))} · '
                f'held <b>{esc(J.held_text(J.held_minutes(r, now)))}</b>')
    return f'{sug} · <b>never executed</b> ({esc(J.status_word(r).lower())}) · ended <b>{esc(_tfmt(r.get("exit_time"), issued))}</b>'


def trade_card(r: dict, now: pd.Timestamp) -> str:
    d = J.describe(r, now)
    buy = r["side"] == "long"
    chip = f'<span class="ml-chip {"buy" if buy else "sell"}">{"▲ BUY" if buy else "▼ SELL"}</span>'
    tf_chip = '<span class="ml-chip tf">BTST</span>' if r.get("kind") == "btst" else f'<span class="ml-chip tf">{esc(r["tf"])}</span>'
    pnl = r["pnl_amount"] if r["state"] == "CLOSED" else J.open_pnl(r)
    det_cls = "win" if (pnl or 0) > 0 and r.get("fill_price") else "loss" if (pnl or 0) < 0 and r.get("fill_price") else ""
    det = esc(d["detail"])
    if pnl is not None and r.get("fill_price") is not None and r["state"] == "CLOSED":
        det = f'{esc(d["badge"].title())} · P&amp;L <b>{esc(money(pnl))}</b>'
    elif pnl is not None and r["state"] == "ACTIVE":
        det = f'Running P&amp;L <b>{esc(money(pnl))}</b>'
    f = r.get("fno") or {}
    opt = (f'<div class="opt"><b>{esc(f.get("headline", ""))}</b> · strike {esc(f.get("strike_text", ""))}</div>' if (f and has_fno(r["symbol"])) else "")
    ch = r.get("chain") or {}
    if ch:                                                   # NIFTY / BANK NIFTY: the stop and targets came from the option-chain file
        try:
            up_t = pd.Timestamp(ch["uploaded_at"]).strftime("%H:%M")
        except Exception:
            up_t = "?"
        opt += (f'<div class="opt">Stop-loss: {esc(r.get("stop_reason", ""))}<br>Option chain {esc(ch.get("bias", ""))} '
                f'({ch.get("score", 0):+.0f}) · file of {esc(up_t)}</div>')
    kind = ("act" if r["state"] == "ACTIVE" else "wait" if r["state"] == "PENDING" else "sug" if r.get("outcome") == "SUGGESTION"
            else "" if r.get("fill_price") is not None else "skip")
    marks = f'<span class="ml-pill {"exe" if r.get("execute", True) and r.get("outcome") != "SUGGESTION" else "sug"}">{esc(SC._m(r["score"]))} marks</span>'
    return (f'<div class="ml-call {kind}"><div class="top"><span class="sym">{esc(r["symbol"])}</span>{tf_chip}{chip}{marks}'
            f'<span class="ml-badge {esc(d["tone"])}">{esc(d["badge"])}</span></div>'
            f'<div class="lv">Entry <b>{inr(r["entry"])}</b> · SL <b>{inr(r["stop"])}</b> · T1 <b>{inr(r["t1"])}</b> · T2 <b>{inr(r["t2"])}</b> · Qty {r["qty"]}</div>'
            f'{opt}<div class="det {det_cls}">{det}</div><div class="tm">{times_html(r, now)}</div></div>')


def _sec(cls: str, title: str, n: int) -> None:
    md(f'<div class="ml-sec {cls}">{esc(title)} <span class="n">{n}</span></div>')


def _cards(items: list, now: pd.Timestamp, empty: str, with_parts: bool = False, limit: int = 60) -> None:
    if not items:
        md(f'<div class="ml-note">{esc(empty)}</div>')
        return
    for r in items[:limit]:
        md(trade_card(r, now))
        if with_parts and r.get("parts"):
            with st.expander(f"Why {SC._m(r['score'])} marks - {r['symbol']} at {hm(r['issued_at'])}"):
                md(parts_html(r["parts"]))
                d_ = r.get("data") or {}
                if d_:
                    st.caption("The four parts are DATA1 candle volume, DATA2 price volume, DATA3 price action and support / resistance (S&R). "
                               "Buyer / seller dominance is an estimate.")
                if r.get("vol_source"):
                    st.caption("Volume: " + r["vol_source"])
                if r.get("chain"):
                    st.caption("Stop-loss: " + str(r.get("stop_reason", "")) + " · Target 1: " + str(r.get("t1_reason", ""))
                               + " · Target 2: " + str(r.get("t2_reason", "")))
                if r.get("invalid"):
                    st.caption(r["invalid"])
    if len(items) > limit:
        st.caption(f"Showing the latest {limit} of {len(items)}.")


def eod_notes(rep: dict) -> list:
    out = []
    s_, pf, ex = rep["stats"], rep["perf"], rep["exits"]
    if s_["suggestions"] >= 3 and (s_["buy_calls"] == 0 or s_["sell_calls"] == 0):
        out.append(f"All {s_['suggestions']} suggestions were {'BUY' if s_['sell_calls'] == 0 else 'SELL'} side - together they were one bet on the market moving one way.")
    stops = ex.get("Stop-loss", 0)
    if stops >= 2 and pf["trades"] and stops / pf["trades"] >= 0.6:
        out.append("Most closed trades ended at the stop-loss - this is what a choppy / sideways day looks like.")
    if rep["avg_hold_min"] is not None and rep["avg_hold_min"] < 45 and pf["losses"] > pf["wins"]:
        out.append(f"Trades lasted only {J.held_text(rep['avg_hold_min'])} on average - price reversed soon after entry.")
    if pf["trades"] and pf["net"] < 0 and rep["open_pnl"] > abs(pf["net"]):
        out.append("The running trades are in profit and currently cover the realised loss - that is not final until they close.")
    return out


def render_eod(rep: dict, sel, now: pd.Timestamp) -> None:
    pf = rep["perf"]
    live_day = sel == now.date() and AD.session_open(now)
    with st.expander(f"End-of-day report - {sel:%a %d %b}" + (" (so far - market still open)" if live_day else ""), expanded=False):
        if rep["stats"]["suggestions"] == 0:
            note("No suggestions on this date, so there is nothing to report.")
            return
        pft = pf["profit_factor"]
        tiles([("Profit factor", "no loss" if (pft is not None and math.isinf(pft)) else f"{pft:.2f}" if pft is not None else "–", "won ÷ lost"),
               ("Expectancy", money(pf["expectancy"]) if pf["expectancy"] is not None else "–", f"{pf['expectancy_r']:+.2f}R per trade" if pf["expectancy_r"] is not None else ""),
               ("Best / worst", f"{money(pf['best'])} / {money(pf['worst'])}" if pf["best"] is not None else "–", ""),
               ("Max drawdown", f"-₹{pf['max_dd']:,.0f}" if pf["max_dd"] else "₹0", ""),
               ("Total R", f"{rep['total_r']:+.2f}R", "sum of every trade's R"), ("Average holding", J.held_text(rep["avg_hold_min"]), "closed trades")])
        for line in eod_notes(rep):
            st.markdown("• " + line)
        if rep["exits"]:
            st.markdown("**How the trades ended**")
            html_table(pd.DataFrame([{"Ended by": k, "Trades": v} for k, v in rep["exits"].items()]))
        for key, label in (("by_side", "Side"), ("by_tf", "Timeframe"), ("by_hour", "Entry hour"), ("by_symbol", "Symbol")):
            if rep[key]:
                st.markdown(f"**By {label.lower()}**")
                html_table(pd.DataFrame(rep[key]).rename(columns={"Group": label}))
        b1, b2 = st.columns(2)
        b1.download_button("Download report (text)", data=J.day_report_text(rep), file_name=f"market_lens_report_{sel:%Y-%m-%d}.txt", mime="text/plain", key="dl_eod_txt")
        b2.download_button("Download trades (CSV)", data=pd.DataFrame(rep["rows"]).to_csv(index=False), file_name=f"market_lens_trades_{sel:%Y-%m-%d}.csv",
                           mime="text/csv", key="dl_eod_csv")
        st.caption("Brokerage, taxes and slippage are not deducted. P&L is for the stock / index itself, not for option premiums.")


def _day_table(recs: list) -> pd.DataFrame:
    out = []
    for day in J.date_options(recs):
        s_ = J.day_stats(recs, day)
        sug_only = sum(1 for r in recs if J.issued_date(r) == day and r.get("outcome") == "SUGGESTION")
        out.append({"Date": f"{day:%a %d %b %Y}", "Suggestions": s_["suggestions"], "Executed": s_["trades"], "Running": s_["running"], "Waiting": s_["pending"],
                    "Closed": s_["closed"], "Profit": s_["wins"], "Loss": s_["losses"], "Not executed": s_["not_entered"], "Suggestion only": sug_only,
                    "Net P&L (₹)": round(s_["realised"], 2)})
    return pd.DataFrame(out)


def render_btst_section(sel, now: pd.Timestamp) -> None:
    """J: end-of-day BTST suggestions - recorded only when the same four-part strategy is met. No time window."""
    recs = journal.btst_records()
    rows = sorted([r for r in recs if J.issued_date(r) == sel], key=lambda r: r["issued_at"], reverse=True)
    eyebrow("BTST suggestions - end of the day")
    if not btst_on:
        note("End-of-day BTST is switched off (Dashboard → Settings → Scanner).", "warn")
    elif now.weekday() >= 5:
        note("Weekend - the next BTST check is on the next trading day, from 3:00 PM.")
    elif now.hour < 15 and sel == now.date():
        note("BTST is read at the end of the day, from 3:00 PM, when the day's candles are in. There is no 3:15 - 3:30 window any more - "
             "a BTST suggestion appears only when the strategy is met.")
    holding = [r for r in recs if r["state"] == "ACTIVE"]
    sug_only = [r for r in rows if r.get("outcome") == "SUGGESTION"]
    calls = [r for r in rows if r.get("outcome") != "SUGGESTION"]
    closed = [r for r in calls if r["state"] == "CLOSED" and r.get("fill_price") is not None]
    p = J.performance(closed, capital)
    tiles([("BTST suggestions", f"{len(rows)}", f"{len(sug_only)} suggestion only · {len(calls)} executed"),
           ("Holding overnight", f"{len(holding)}", "all days - exit by 10:30 AM next trading day"),
           ("Closed", f"{len(closed)}", f"{p['wins']} won · {p['losses']} lost" if closed else "none yet"),
           ("Net P&L", money(p["net"]) if closed else "₹0", f"win rate {p['win_rate']:.0f}%" if p["win_rate"] is not None else "this date",
            "win" if p["net"] > 0 else "loss" if p["net"] < 0 else "")])
    _cards(rows, now, "No BTST suggestion on this date.", with_parts=True)
    last = journal.get_settings().get("btst_last") or {}
    if not rows and last.get("date") == f"{sel:%Y-%m-%d}":
        st.markdown(f"**Why none:** the {last.get('time', '')} check read {last.get('scanned', 0)} symbols and {last.get('passed', 0)} met the strategy.")
        if last.get("near"):
            st.caption("Closest: " + ", ".join(last["near"]))
    if len(recs):
        st.markdown("**BTST day by day**")
        html_table(_day_table(recs), max_rows=60)
    st.caption("BTST holds a position overnight: gaps, news and results can jump past any stop-loss. The overnight stop is at least half a daily range wide. "
               "Real-life note: after 3:30 PM you cannot buy at the day's closing price - treat the entry as the next morning's open.")


def render_trades() -> None:
    now = J.ist_now()
    scanner.track_if_stale(now)
    recs = journal.intraday_records()
    today = now.date()
    sel = st.date_input("Date", value=today, max_value=today, key="box_date", format="DD/MM/YYYY")
    if isinstance(sel, (list, tuple)):
        sel = sel[0] if sel else today
    sel = sel or today
    rep = J.day_report(recs, sel, capital, now)
    s = rep["stats"]
    rows = sorted([r for r in recs if J.issued_date(r) == sel], key=lambda r: r["issued_at"], reverse=True)
    sug_only = sum(1 for r in rows if r.get("outcome") == "SUGGESTION")

    c1, c2 = st.columns([1, 3])
    if c1.button("Check now", key="scan_now", help="Scanning is automatic. This only forces a check right now."):
        with st.spinner("Scanning…"):
            out = scanner.scan_once()
        st.caption(f"Scanned {out['scanned']} · executed {len(out['issued'])} · suggestions {len(out['suggested'])}" + (f" · {out['errors'][0][:90]}" if out["errors"] else ""))
    c2.caption(f"Scanning is automatic: {', '.join(scanner.cfg['tfs'])} on {len(scanner.cfg['symbols'])} symbols" + (" · by the background job" if journal.job_alive() else "")
               + (" · market closed" if not AD.session_open(now) else ""))

    # E - totals
    eyebrow(f"Totals - {sel:%a %d %b %Y} (intraday)")
    tiles([("Suggestions", f"{s['suggestions']}", f"{s['buy_calls']} buy · {s['sell_calls']} sell side", ""),
           ("Activated", f"{s['trades']}", f"{sug_only} suggestion only"), ("Running", f"{s['running']}", "open now"),
           ("Waiting", f"{s['pending']}", "order not yet filled"), ("Closed", f"{s['closed']}", "target / stop / square-off")], accent_first=True)
    # F, G, H
    total = s["realised"] + s["unrealised"]
    pf_ = rep["perf"]
    tiles([("Profit and loss", money(total) if s["trades"] else "₹0", f"closed {money(s['realised'])} · running {money(s['unrealised'])}", "win" if total > 0 else "loss" if total < 0 else ""),
           ("Win rate", f"{s['win_rate']:.0f}%" if s["win_rate"] is not None else "–", f"{s['wins']} won of {s['closed']} closed"),
           ("Profit trades", f"{s['wins']}", f"gross {money(pf_['gross_profit'])}", "win" if s["wins"] else ""),
           ("Loss trades", f"{s['losses']}", f"gross {money(pf_['gross_loss'])}", "loss" if s["losses"] else ""),
           ("Not executed", f"{s['not_entered']}", f"{sug_only} suggestion only · {s['not_entered'] - sug_only} expired / dropped")])
    if rows:
        md(f'<div class="ml-note accent"><b>{s["suggestions"]}</b> suggestion(s) on this date: {s["trades"]} executed - {s["wins"]} profit, {s["losses"]} loss, '
           f'{s["flats"]} flat, {s["running"]} running; {s["pending"]} waiting; {s["not_entered"]} not executed. Closed {esc(money(pf_["net"] if pf_["trades"] else 0.0))} · '
           f'running {esc(money(rep["open_pnl"]))}.</div>')
    holding_btst = [r for r in journal.btst_records() if r["state"] == "ACTIVE"]
    if holding_btst and sel == today:
        note(f"{len(holding_btst)} BTST position(s) are being held overnight - see the BTST section below.", "accent")

    def _k(r, key):
        return str(r.get(key) or r.get("issued_at") or "")
    active = sorted([r for r in rows if r["state"] == "ACTIVE"], key=lambda r: _k(r, "entry_time"), reverse=True)
    waiting = sorted([r for r in rows if r["state"] == "PENDING"], key=lambda r: _k(r, "issued_at"), reverse=True)
    closed = sorted([r for r in rows if r["state"] == "CLOSED" and r.get("fill_price") is not None], key=lambda r: _k(r, "exit_time"), reverse=True)

    # A - the Suggestion Box (everything the strategy produced on this date)
    _sec("", "Suggestion Box - every idea that met the strategy (80+ marks)", len(rows))
    if not rows:
        note("No suggestion on this date. A suggestion appears only when the four parts add up to the suggestion marks - most of the day there is "
             "nothing to do, and that is fine.")
    _cards(rows, now, "", with_parts=True) if rows else None
    # B, C, D
    _sec("act", "Active calls - executed, running now", len(active))
    _cards(active, now, "No active call.")
    _sec("wait", "Waiting - order placed, not executed yet", len(waiting))
    _cards(waiting, now, "No waiting order.")
    _sec("done", "Closed trades - target, stop-loss or square-off", len(closed))
    _cards(closed, now, "No closed trade yet.")
    # I - history
    _sec("skip", "Trade history", len(rows))
    if rows:
        tr = pd.DataFrame(rep["rows"])
        marks = [round(float(r["score"]), 1) for r in sorted(rows, key=lambda x: x.get("issued_at") or "")]
        if len(marks) == len(tr):
            tr.insert(2, "Marks", marks)
        html_table(tr, max_rows=200)
    else:
        note("No trade history on this date.")
    if len(recs):
        with st.expander("Day by day - every date", expanded=False):
            html_table(_day_table(recs), max_rows=90)
            st.caption("Pick any date in the Date box above to see that day's suggestions, trades and history.")
    render_eod(rep, sel, now)
    render_btst_section(sel, now)
    live_closed = [r for r in journal.all() if r.get("source", "live") == "live"]
    with st.expander("Performance - all days (intraday + BTST)", expanded=False):
        performance_view(live_closed, "trades", explain=False)

ML_DONE.append(4)        # end of part 4 - if this line is missing, the file was cut off while copying
