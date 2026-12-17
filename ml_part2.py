# Market Lens - part 2 of 4 (continues ml_part1.py). Loaded by app.py - do not run on its own.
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
            scan_scope=str(ss.get("s_scope", "both")), day_stop=int(ss.get("s_daystop", J.DAY_STOP_LIMIT)),
            same_side=int(ss.get("s_sameside", J.MAX_SAME_SIDE)), filter_level=str(ss.get("s_filter", "balanced")),
            first_entry=str(ss.get("s_first", AD.DEFAULT_FIRST_ENTRY)),
            btst_on=bool(ss.get("s_btst", True)), btst_max=int(ss.get("s_btstmax", BTS.MAX_PER_DAY)))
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
        note(f"Your calls, watchlist and settings are saved permanently on {stg['where']} - a restart or a new deployment "
             f"will not erase them.{saved}", "good")
    elif stg["persistent"]:
        note(f"⚠ GitHub saving has a problem: {stg['push_error'] or stg['sync_error']} Everything is still kept on this server "
             "and will be sent again when it works.", "warn")
    else:
        note("⚠ Data is NOT permanent yet: it lives only on this free server and is lost when the app restarts. "
             "Do the 2-minute setup below to save it on your own GitHub.", "warn")
        st.markdown(
            "1. GitHub app/website → **Settings → Developer settings → Personal access tokens → Fine-grained tokens → "
            "Generate new token**. Repository access: *Only select repositories* → your Market Lens repo. Permissions → "
            "**Contents: Read and write**. Copy the token.\n"
            "2. Streamlit Cloud → your app → **⋮ → Settings → Secrets** and paste:\n"
            "```\nGITHUB_TOKEN = \"paste-the-token\"\nGITHUB_REPO = \"your-username/your-repo\"\n```\n"
            "3. Save, then **Reboot app**. Calls are then written to a separate branch called `data` in that repository.")
    hb = journal.job_heartbeat
    if journal.job_alive():
        st.caption(f"Background job (GitHub Actions) last ran at {hm(hb)} - calls are found even when this page is closed.")
    elif hb:
        st.caption(f"Background job last ran {hm(hb)} on {J._ts(hb):%d %b}. It runs every 10 minutes on market days; "
                   "GitHub can delay it.")
    else:
        st.caption("Background job has not run yet - see Settings → How it works → 'Keep it running when the page is closed'.")
    if STORE.get("token") and not STORE.get("repo"):
        st.caption("GITHUB_TOKEN is set but GITHUB_REPO is missing in Secrets.")


def backup_panel() -> None:
    """Settings → Data & backup (called from the last part, after the watchlist section)."""
    storage_panel()
    st.markdown("**Journal backup**")
    st.download_button("Download journal backup", data=journal.export_text(), file_name="market_lens_journal.json",
                       mime="application/json", key="dl_backup")
    up = st.file_uploader("Restore from a backup file", type=["json"], key="restore_file")
    if up is not None and st.button("Restore calls from this file", key="restore_btn"):
        try:
            added = journal.import_text(up.getvalue().decode("utf-8"))
            st.success(f"Restored {added} call(s).")
        except Exception as exc:
            st.error(f"That file could not be read: {exc}")
    if st.button("Erase journal…", key="wipe_btn"):
        ask_erase("journal")
    if st.session_state.get("erase_open_journal"):          # only for very old Streamlit (no popup support)
        if st.checkbox("Yes, erase everything", key="wipe_chk") and st.button("Erase now", key="wipe_now"):
            journal.clear()
            st.session_state["erase_open_journal"] = False
            st.rerun()
    if journal.load_error:
        st.caption(journal.load_error)


md('<div class="ml-brand"><svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#8B5CF6" stroke-width="2.4" '
   'stroke-linecap="round"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5 21 21"/>'
   '<path d="M7.5 12.5l2-2.2 1.6 1.5 2.4-3" stroke="#E8DCC4" stroke-width="1.8"/></svg>'
   '<span class="ml-name">Market <b>Lens</b></span></div>'
   '<div class="ml-tag">See the trade, not the chart.</div>')

_flash = st.session_state.pop("flash", None)
if _flash:
    st.success(_flash)

status_slot = st.empty()                      # filled below, once the settings are known
TAB_NAMES = ["Trade", "Trades", "Market", "Analyze", "Strategy", "BTST", "Back-test", "Settings"]
tab_t, tab_tr, tab_m, tab_a, tab_s, tab_b, tab_bt, tab_set = st.tabs(TAB_NAMES)

# ---- Settings tab (filled first so every other tab can read the values; the rest of it is added in the last part) ----
with tab_set:
    with st.expander("Trading rules", expanded=False):
        c1, c2 = st.columns(2)
        capital = c1.number_input("Capital (₹)", min_value=1000, value=int(_sv("capital", 100000)), step=5000, key="s_capital",
                                  on_change=save_settings)
        risk_pct = c2.number_input("Risk per trade (% of capital)", min_value=0.1, max_value=5.0,
                                   value=float(_sv("risk_pct", 1.0)), step=0.1, key="s_risk", on_change=save_settings)
        min_score = st.slider("Minimum confidence score for a call", min_value=60, max_value=85,
                              value=min(85, max(60, int(_sv("min_score", AD.MIN_SCORE)))), step=1, key="s_score", on_change=save_settings)
        c5, c6 = st.columns(2)
        day_stop = c5.number_input("Safety stop: stop-losses per side per day (0 = off)", min_value=0, max_value=10,
                                   value=int(_sv("day_stop", J.DAY_STOP_LIMIT)), step=1, key="s_daystop", on_change=save_settings,
                                   help="After this many stop-losses on one side (buy or sell) in a day, no new calls on THAT side until tomorrow. "
                                        "The other side stays open.")
        same_side = c6.number_input("Max running calls on one side (0 = off)", min_value=0, max_value=12,
                                    value=int(_sv("same_side", J.MAX_SAME_SIDE)), step=1, key="s_sameside", on_change=save_settings,
                                    help="All-buy or all-sell calls are really one bet on the market. This stops them piling up.")
        _filters = {"balanced": "Balanced (recommended)", "strict": "Strict - blocks more days", "off": "Off - only the trend-strength test"}
        c7, c8 = st.columns(2)
        filter_level = c7.selectbox("Sideways / choppy-day filter", list(_filters),
                                    index=list(_filters).index(_sv("filter_level", "balanced")) if _sv("filter_level", "balanced") in _filters else 0,
                                    format_func=lambda k: _filters[k], key="s_filter", on_change=save_settings,
                                    help="How readily the day is called choppy. Strict blocks more calls (and more losing trades, and some good ones).")
        _firsts = ["09:30", "09:45", "10:00", "10:15", "10:30"]
        first_entry = c8.selectbox("No new calls before", _firsts,
                                   index=_firsts.index(_sv("first_entry", AD.DEFAULT_FIRST_ENTRY)) if _sv("first_entry", AD.DEFAULT_FIRST_ENTRY) in _firsts else 3,
                                   key="s_first", on_change=save_settings,
                                   help="The day cannot be judged sideways or trending in its first minutes, so early calls are guesses.")
    with st.expander("Scanner and display", expanded=False):
        scan_on = st.checkbox("Auto-scanner ON (finds and records calls by itself)", value=bool(_sv("scan_on", True)), key="s_scan",
                              on_change=save_settings)
        scan_tfs = st.multiselect("Scanner timeframes", TF_CHOICES, default=[t for t in _sv("scan_tfs", ["15m"]) if t in TF_CHOICES] or ["15m"],
                                  key="s_tfs", on_change=save_settings)
        _scopes = list(FD.SCAN_SCOPES)
        scan_scope = st.selectbox("What the scanner watches", _scopes, index=_scopes.index(_sv("scan_scope", "both")) if _sv("scan_scope", "both") in _scopes else 0,
                                  format_func=lambda k: FD.SCAN_SCOPES[k], key="s_scope", on_change=save_settings)
        live_mode = st.checkbox("Refresh the Trade tab every 60 seconds", value=bool(_sv("live_mode", True)), key="s_live", on_change=save_settings)
        st.caption("More timeframes / symbols = more Yahoo requests. 15m on the Nifty 50 is a good start. "
                   "The background job on GitHub uses these same settings.")
    with st.expander("BTST (overnight calls)", expanded=False):
        btst_on = st.checkbox("Record BTST calls automatically between 3:15 and 3:30 PM", value=bool(_sv("btst_on", True)), key="s_btst",
                              on_change=save_settings)
        b1, b2 = st.columns(2)
        btst_max = b1.number_input("Most BTST calls per day", min_value=1, max_value=6, value=int(_sv("btst_max", BTS.MAX_PER_DAY)),
                                   step=1, key="s_btstmax", on_change=save_settings)
        cost_pct = b2.number_input("Assumed round-trip cost (%)", min_value=0.0, max_value=2.0,
                                   value=float(_sv("cost_pct", 0.25)), step=0.05, key="s_cost", on_change=save_settings)
        threshold = st.slider("Minimum BTST score", min_value=50, max_value=90, value=min(90, max(50, int(_sv("threshold", 70)))),
                              step=5, key="s_thr", on_change=save_settings)

wl_list = journal.get_watchlist() or []
universe = FD.scan_universe(scan_scope, wl_list)
scanner.configure(enabled=bool(scan_on), symbols=universe, tfs=[t for t in (scan_tfs or ["15m"])],
                  capital=float(capital), risk_pct=float(risk_pct), min_score=float(min_score),
                  btst_on=bool(btst_on), btst_score=float(threshold), btst_cost=float(cost_pct), btst_max=int(btst_max))
journal.set_limits(max_open=int(_sv("max_open", J.MAX_OPEN)), day_stop=int(day_stop), same_side=int(same_side))
DS.set_level(filter_level)
AD.set_first_entry(first_entry)
scanner.start()

_now0 = J.ist_now()
_open = AD.session_open(_now0)
_sc = scanner.status
_by_job = journal.job_alive()
_stg0 = journal.storage_status()
_scan_txt = "background job" if (_by_job and scan_on) else "running" if (scanner.alive() and scan_on) else "off"
_saved_ok = bool(_stg0["persistent"] and not _stg0["push_error"])
with status_slot.container():
    md(f'<div class="ml-status"><span class="ml-dot {"on" if _open else ""}"></span><b>{"Market open" if _open else "Market closed"}</b>'
       f' · IST {esc(f"{_now0:%a %d %b %H:%M}")} · Scanner: <b>{_scan_txt}</b>'
       + (f' (last {esc(hm(_sc["last_scan"]))})' if (_sc.get("last_scan") is not None and not _by_job) else "")
       + (' · <b>Saved</b>' if _saved_ok else ' · <b>⚠ Not permanent</b>')
       + " · Yahoo data can lag ~15 min</div>")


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
def _is_index(sym: str) -> bool:
    return sym.upper() in INDEX_MAP or sym.startswith("^")


def has_fno(sym: str) -> bool:
    return _is_index(sym) or sym.upper() in NIFTY50


def fno_line(rec_or_plan: dict, sym: str) -> str:
    """The F&O contract to buy, as one banner line (indices and F&O stocks only)."""
    f = rec_or_plan.get("fno") or {}
    if not f or not has_fno(sym):
        return ""
    return (f'<div class="ml-fno">{esc(f.get("headline", ""))} <span>· strike {esc(f.get("strike_text", ""))} '
            f'({esc(f.get("strike_kind", ""))}) · exit by the {"index" if _is_index(sym) else "stock"} price</span></div>')


def banner_html(side_word=None, side_cls="", action="", action_quiet=False, sub="", extra="") -> str:
    side = f'<div class="ml-side">{esc(side_word)}</div>' if side_word else ""
    act = f'<div class="ml-act{" quiet" if action_quiet else ""}">{esc(action)}</div>' if action else ""
    return f'<div class="ml-banner {side_cls}">{side}{act}<div class="ml-sub">{esc(sub)}</div>{extra}</div>'


def plan_grid(rec: dict) -> None:
    if _is_index(rec["symbol"]):
        qty_tile = ("Index units", f"{rec['qty']:,}", "sized by risk - lots are in the F&O section", "")
    else:
        qty_tile = ("Quantity", f"{rec['qty']:,}", f"capital ₹{(rec.get('capital_used') or 0):,.0f}", "")
    tiles([("Entry", inr(rec["entry"]), "", ""), ("Stop-loss", inr(rec["stop"]), "", ""),
           ("Target 1", inr(rec["t1"]), f"{rec['rr_t1']:.1f}x the risk", ""),
           ("Target 2", inr(rec["t2"]), f"{rec['rr_t2']:.1f}x the risk", ""),
           qty_tile,
           ("Max loss", f"₹{rec['risk_amount']:,.0f}", "if the stop-loss hits", "")], accent_first=True)


def render_locked(rec: dict, now: pd.Timestamp) -> None:
    d = J.describe(rec, now)
    buy = rec["side"] == "long"
    word = "▲ BUY SIDE · CALL" if buy else "▼ SELL SIDE · PUT"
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
    md(banner_html(word, cls, action, action_quiet=rec["state"] == "CLOSED", sub=sub, extra=fno_line(rec, rec["symbol"])))
    plan_grid(rec)
    issued_day = pd.Timestamp(rec["issued_at"]).strftime("%d %b")
    st.caption(f"Levels locked at {hm(rec['issued_at'])} on {issued_day} ({rec['tf']}) - entry, stop-loss and targets will not "
               f"change until the call finishes. Confidence {rec['score']:.0f}/100 (grade {rec['grade']}).")
    if rec["state"] in J.OPEN_STATES:
        if st.button("Drop this call (I will not take it)", key=f"drop_{rec['id']}"):
            journal.cancel(rec["id"], J.ist_now())
            st.rerun()


def render_decision(res: dict, last) -> None:
    act = res["action"]
    when = res["when"]
    if act == "AVOID":
        why = "".join(f"<li>{esc(b)}</li>" for b in res["blockers"][:3])
        md(f'<div class="ml-banner avoid"><div class="ml-avoid-title">⚠ {esc(AD.AVOID_TEXT)}</div>'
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


def _save_lot(sym: str) -> None:
    try:
        lots = dict(journal.get_settings().get("lots") or {})
        lots[sym] = int(st.session_state.get(f"lot_{sym}", 1))
        journal.update_settings(lots=lots)
    except Exception:
        pass


def fno_calculator(rec: dict, sym: str, f: dict) -> None:
    """Rough option prices at the stop-loss / targets and how many lots the risk allows. The LEVELS stay those of the
    index / stock - only the premium is estimated."""
    with st.expander("F&O premium helper - lots and rough option prices"):
        st.caption(f"Every level (entry, stop-loss, targets) is on the {'index' if _is_index(sym) else 'stock'} itself - you exit "
                   "by those levels. Type the lot size and the premium of the strike you picked, to see the money side.")
        c1, c2 = st.columns(2)
        saved = (SET.get("lots") or {})
        lot = c1.number_input("Lot size (see your broker)", min_value=1, value=int(saved.get(sym, 1) or 1), step=1,
                              key=f"lot_{sym}", on_change=_save_lot, args=(sym,))
        try:
            prem = c2.number_input("Option premium now (₹ per unit)", min_value=0.0, value=None, step=0.5,
                                   key=f"prem_{rec['id']}", placeholder="from the option chain")
        except TypeError:                           # old Streamlit: no empty number box
            prem = c2.number_input("Option premium now (₹ per unit)", min_value=0.0, value=0.0, step=0.5, key=f"prem_{rec['id']}")
        if not prem or prem <= 0:
            st.caption("Waiting for the premium. Nothing is guessed.")
            return
        o = AD.option_exits(rec["side"], rec["entry"], rec["stop"], rec["t1"], rec["t2"], int(lot), float(prem),
                            f.get("strike_kind", "ATM"), float(capital), float(risk_pct))
        html_table(pd.DataFrame([
            {"When": "Entry", f"{sym} level": rec["entry"], "Option premium (estimate)": o["premium"]},
            {"When": "Stop-loss hit", f"{sym} level": rec["stop"], "Option premium (estimate)": o["p_sl"]},
            {"When": "Target 1 hit", f"{sym} level": rec["t1"], "Option premium (estimate)": o["p_t1"]},
            {"When": "Target 2 hit", f"{sym} level": rec["t2"], "Option premium (estimate)": o["p_t2"]}]))
        tiles([("Cost of 1 lot", f"₹{o['cost_lot']:,.0f}", f"{o['lot_size']} units x ₹{o['premium']:,.2f}"),
               ("Loss at stop-loss", f"-₹{o['loss_lot']:,.0f}", "per lot (estimate)", "loss"),
               ("Gain at Target 1", f"₹{o['gain_t1_lot']:,.0f}", "per lot (estimate)", "win"),
               ("Gain at Target 2", f"₹{o['gain_t2_lot']:,.0f}", "per lot (estimate)", "win"),
               ("Lots within your risk", f"{o['lots']}", f"risk ₹{o['budget']:,.0f} · cash allows {o['lots_cash']}")])
        if o["lots"] == 0:
            note(f"Even 1 lot would lose about ₹{o['loss_lot']:,.0f} at the stop-loss - more than your risk of ₹{o['budget']:,.0f}. "
                 "Skip this one, pick a cheaper strike, or raise the risk % in Settings.", "warn")
        st.caption(f"Estimate only: the premium is assumed to move about {o['delta']:.1f} of the {'index' if _is_index(sym) else 'stock'}'s move. "
                   "Time decay, volatility and the bid-ask gap are ignored, so the real premium will differ - exit by the levels, not by the premium.")


def fno_block(rec: dict, sym: str) -> None:
    f = rec.get("fno") or {}
    if not f:
        return
    if not has_fno(sym):
        note("F&O: check that this stock has options in your broker's F&O list before using the idea below.")
    with st.expander(f"F&O: {f.get('headline', 'how to take this trade')}"):
        for line in f.get("lines", []):
            st.markdown("• " + line)
    fno_calculator(rec, sym, f)


def scorecard_view(rows, score, min_sc, title="Why - every factor checked") -> None:
    if not rows:
        return
    with st.expander(f"{title}" + (f" · score {score:.0f}/100" if score is not None and math.isfinite(score) else ""), expanded=False):
        icon = {"pass": "Pass", "warn": "Check", "fail": "Fail"}
        out = []
        for r in rows:
            pts = f"{r['pts']:.0f}/{r['max']}" if r.get("pts") is not None else "check"
            out.append({"Result": icon.get(r["status"], ""), "Aspect": r["aspect"], "Points": pts, "What was found": r["note"]})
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
        why_full = journal.side_reason(res["plan"]["side"], now)
        if why_full:                                    # a good idea, but too many calls already lean the same way
            res.update(action="NO_TRADE", headline="ON HOLD", when=why_full)
            res["blockers"] = list(res.get("blockers") or []) + [why_full]
        else:
            out["rec"] = journal.issue(res["plan"], now)
    if out["rec"] is None:
        out["last"] = journal.latest_for(sym, tf)
    return out


# ---- the market's state: banner + warning pop-up ------------------------------------
@st.cache_data(ttl=90, show_spinner=False)
def _market_now(minute_key: str):
    """The Nifty's state, from the same two tests the advisor uses before it gives any call."""
    now = pd.Timestamp(minute_key)
    try:
        bench = {k: fetch("NIFTY 50", k) for k in ("15m", "1d")}
        done = AD.completed(bench, now)
        eng = E.analyze(done, "15m", None)
        sv = AD.stance("NIFTY 50", "15m", done, now, eng)
    except Exception as exc:
        return {"ok": False, "why": str(exc)[:120]}
    if not sv.get("ok"):
        return {"ok": False, "why": "Nifty data is not available right now."}
    return {"ok": True, "state": sv["state"]["state"], "label": sv["state"]["label"], "bad": bool(sv["bad"]),
            "reasons": list(sv["reasons"]), "word": sv["word"], "cls": sv["cls"], "line": sv["line"]}


def market_now(now: pd.Timestamp):
    """None when the market is closed (nothing to warn about)."""
    if not AD.session_open(now):
        return None
    return _market_now(f"{now:%Y-%m-%d %H:%M}")


def market_banner(ms) -> None:
    """One line about the market, from the same reading (AD.stance) that the Analyze tab headline uses."""
    if not ms or not ms.get("ok"):
        return
    if ms["bad"]:
        items = "".join(f"<li>{esc(r)}</li>" for r in ms["reasons"][:3])
        md(f'<div class="ml-warnbox"><div class="t">⚠ {esc(AD.AVOID_TEXT)}</div>'
           f'<div style="font-size:.9rem;margin-top:.2rem"><b>NIFTY 50: {esc(ms["word"])}.</b> New calls are blocked while this lasts '
           "(only a stock trending strongly on its own can pass). Buying or selling in a market that is going nowhere keeps "
           f"hitting stop-losses.</div><ul>{items}</ul></div>")
    else:
        note(f"NIFTY 50: {ms['word']}. {ms['line']}", "accent")


def _warning_body(key: str, ms: dict) -> None:
    st.markdown(f"### ⚠ {AD.AVOID_TEXT}")
    st.markdown(f"The Nifty is **{ms['label'].lower()}** right now.")
    for r in ms["reasons"][:4]:
        st.markdown("• " + r)
    st.markdown("New calls are blocked while this lasts. If you already hold a call, keep its stop-loss exactly where it is "
                "and do not add new trades by hand.")
    if st.button("OK, I understand", type="primary", key="sw_ok"):
        st.session_state["sw_ack"] = key
        st.rerun()


def market_warning(ms, now: pd.Timestamp) -> None:
    """Pop-up when the market turns sideways / choppy. It comes back (at most 3 refreshes) until you tap OK; the red banner stays."""
    ss = st.session_state
    if not ms or not ms.get("ok") or not ms.get("bad"):
        ss.pop("sw_ack", None)
        ss.pop("sw_shown", None)
        return
    if not hasattr(st, "dialog"):
        return
    key = f"{now:%Y-%m-%d}|{ms['state']}"
    if ss.get("sw_ack") == key:
        return
    n = (ss.get("sw_shown") or {}).get(key, 0)
    if n >= 3:
        return
    ss["sw_shown"] = {key: n + 1}
    try:
        st.dialog("Market warning")(_warning_body)(key, ms)
    except Exception:
        pass                                            # another pop-up is open: the banner still shows the warning

ML_DONE.append(2)        # end of part 2 - if this line is missing, the file was cut off while copying
