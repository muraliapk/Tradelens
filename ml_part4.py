# Market Lens - part 4 of 4 (continues ml_part3.py). Loaded by app.py - do not run on its own.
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


def render_market_indices() -> None:
    c1, c2 = st.columns([1, 3])
    if c1.button("Refresh", key="mk_refresh"):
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
    md('<div class="ml-h">Watchlist</div>')
    wl = journal.get_watchlist() or []
    st.caption(f"The scanner currently watches {len(universe)} symbols (Settings → Scanner and display). "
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
    if b1.button("Add all Nifty 50", key="wl_n50"):
        journal.set_watchlist(wl + [s for s in FD.NIFTY50 if s not in wl])
        st.rerun()
    if b2.button("Clear watchlist", key="wl_clear", disabled=not wl):
        journal.set_watchlist([])
        st.rerun()
    if not wl:
        note("Your watchlist is empty. Add symbols above, or tap Add to watchlist on the Trade tab.")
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
    st.caption("A call appears in the Trades tab only when every check passes - a symbol with no call just means 'nothing to do'.")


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
    md('<div class="ml-h">Back-test</div>')
    st.caption("Replays the SAME rules the live scanner uses over past candles, one step at a time, using only candles that had "
               "already closed at each moment (no peeking ahead). Calls and results are saved here separately from your live journal.")
    running = bt_runner.running()
    stat = dict(bt_runner.status)
    with st.expander("What to test", expanded=not running and not bt_journal.all()):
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
            st.download_button("Download trades (CSV)", data=csv, file_name="market_lens_backtest.csv", mime="text/csv", key="bt_csv")
    note("How far to trust this: it is the rules run on Yahoo's free candles. No brokerage, taxes or slippage; today's Nifty 50 list "
         "is used for the past (stocks that fell out are missing - this flatters results); entries assume you got the suggested "
         "price. A good back-test does not promise future profit, and fewer than ~30 trades proves little. Use it to compare "
         "settings and to see how bad a bad patch can get (max drawdown).", "accent")
    if st.button("Clear saved back-test…", key="bt_wipe"):
        ask_erase("backtest")


# --------------------------------------------------------------------------
# tab 7 - guide
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# tab - Pre-open market status
# --------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def load_preopen(bucket: str):
    return PO.build(pd.Timestamp(bucket))


def _po_news(items: list) -> None:
    for it in items:
        icon = '<span class="ml-pos">▲</span>' if it["tone"] > 0 else '<span class="ml-neg">▼</span>' if it["tone"] < 0 else '<span class="ml-flat">●</span>'
        when = f" · {it['time']:%d %b %H:%M}" if it.get("time") is not None else ""
        hint = f'<div style="font-size:.84rem;margin-top:.15rem"><i>→ {esc(it["hint"])}</i></div>' if it.get("hint") else ""
        title = esc(it["title"])
        if it.get("link"):
            title = f'<a href="{esc(it["link"])}" target="_blank" rel="noopener">{title}</a>'
        md(f'<div class="ml-note">{icon} {title}<div style="font-size:.78rem;color:{MUTED}">{esc(it.get("source", ""))}{esc(when)}</div>{hint}</div>')


def render_preopen() -> None:
    now = J.ist_now()
    md('<div class="ml-h">Pre-open market status</div>')
    ph = PO.phase(now)
    pre = ph["key"] in ("preopen", "preopen2")
    if st.button("Refresh now", key="po_refresh"):
        load_preopen.clear()
    stamp = now.floor("1min" if pre else "5min")
    try:
        with st.spinner("Collecting global cues, news and volume…"):
            d = load_preopen(f"{stamp:%Y-%m-%d %H:%M}")
    except Exception as exc:
        note(f"The pre-open data could not be collected ({exc}). Tap Refresh in a minute.", "warn")
        return
    now_txt, built_txt = f"{now:%a %d %b %H:%M}", f"{d['built_at']:%H:%M}"
    md(f'<div class="ml-status"><b>{esc(ph["text"])}</b> · IST {esc(now_txt)} · collected {esc(built_txt)}</div>')
    with st.container(border=True):
        st.markdown("**What the data says** - a description of the mood, not a forecast")
        for ln in d.get("summary", []):
            st.markdown("• " + ln)
    cues, nws = d.get("cues") or {}, d.get("news") or {}
    rx, vb, nse = d.get("reaction") or {}, d.get("volume") or {}, d.get("nse") or {}
    items = [("Global mood", cues.get("label", "No data"), f"score {cues['score']:+.0f}" if cues.get("used") else ""),
             ("News tone", nws.get("label", "-"), f"{nws.get('positive', 0)} positive · {nws.get('negative', 0)} negative" if nws.get("items") else "")]
    if rx.get("ok"):
        items.append(("Nifty opening", f"{rx['gap']:+.2f}%", "gap vs yesterday's close", "win" if rx["gap"] > 0 else "loss" if rx["gap"] < 0 else ""))
    if vb.get("ok"):
        items.append(("Volume vs normal", f"{vb['median']:.2f}x", f"{vb['label']} · {vb['advancers']}/{vb['of']} stocks up"))
    if nse.get("ok") and nse.get("advances") is not None:
        items.append(("Pre-open advance / decline", f"{nse['advances']} / {nse['declines']}", "F&O stocks (NSE)"))
    tiles(items)

    with st.expander("Global cues (last close)", expanded=True):
        tab = cues.get("table")
        if tab is not None and len(tab):
            perf_rows_html(tab, cols=("Day %", "1W %"))
            if cues.get("missing"):
                st.caption("No data from Yahoo for: " + ", ".join(cues["missing"]) + ".")
        else:
            note("Global cues could not be loaded from Yahoo right now.")

    with st.expander("How the Nifty reacted on similar nights (history)", expanded=True):
        h = d.get("history") or {}
        if h.get("ok"):
            t = h["table"].copy()
            t[""] = ["◀ like last night" if i == h.get("current") else "" for i in range(len(t))]
            html_table(t)
            st.caption(f"Based on about {h['years']} years of Nifty and S&P 500 daily candles. 'Opened higher %' counts days the Nifty "
                       "opened above the previous close. Past behaviour is a tendency, not a promise.")
        else:
            note(h.get("why") or "History is not available.")

    with st.expander("NSE pre-open order book (F&O stocks)", expanded=pre):
        if "nse" not in d:
            note("NSE fills this table only during the pre-open session, 9:00 - 9:15 AM. Open this tab in that window.")
        elif nse.get("ok"):
            t = nse["table"].copy()
            if "Buy qty (total)" in t and "Sell qty (total)" in t:
                t["Buy ÷ sell"] = (t["Buy qty (total)"] / t["Sell qty (total)"]).round(2)
            top = t.sort_values("Matched quantity", ascending=False).head(12)
            st.markdown("**Most traded in the pre-open (matched quantity)**")
            html_table(top)
            movers = t.dropna(subset=["Change %"]).sort_values("Change %")
            if len(movers) >= 6:
                st.markdown("**Biggest indicative moves**")
                html_table(pd.concat([movers.head(3), movers.tail(3)]))
            st.caption(f"NSE time stamp: {nse.get('time') or '-'}. 'Buy ÷ sell' above 1 means more buy orders than sell orders are waiting.")
        else:
            note(f"NSE did not answer ({nse.get('error') or d['errors'].get('nse', 'no reply')}). NSE often refuses cloud servers, and "
                 "Yahoo has no pre-open order book, so this part can stay empty. Check the pre-open table in your broker app.")

    with st.expander("How the volume is building (10 Nifty heavyweights)", expanded=not pre):
        if vb.get("ok"):
            md(f'<div class="ml-note accent">Volume so far is <b>{vb["median"]:.2f}x</b> of a normal day at this time - '
               f'<b>{esc(vb["label"])}</b>. {vb["advancers"]} of {vb["of"]} stocks are up.</div>')
            html_table(vb["table"])
            st.caption("Compared with the average of the previous ≤10 days up to the same time of day (15-minute candles).")
        elif ph["key"] in ("before", "preopen", "preopen2", "weekend"):
            note("Trading volume starts building at 9:15 AM. This table fills in after the open.")
        else:
            note(vb.get("why") or "Volume data is not available right now.")

    with st.expander("How the market reacted after the open", expanded=not pre):
        if rx.get("ok"):
            for ln in rx["reads"]:
                st.markdown("• " + ln)
        else:
            note(rx.get("why") or "This appears once the market opens at 9:15 AM.")

    with st.expander(f"Market news ({len(nws.get('items') or [])})", expanded=True):
        if nws.get("items"):
            _po_news(nws["items"])
            st.caption("Tone (▲ / ▼) is read from keywords in the headline only - it can be wrong. The line under a headline is a "
                       "general rule of thumb for that kind of news, not a prediction.")
        else:
            note(nws.get("error") or "No headlines found right now.")
    if d.get("errors"):
        st.caption("Some sources failed: " + "; ".join(f"{k}: {v}" for k, v in d["errors"].items()))
    st.caption("Limits: Yahoo (free) has no pre-open order book and no index volume. NSE's own table opens 9:00 - 9:15 AM and may be "
               "blocked from this server. The Nifty's reaction and the volume build-up use Yahoo candles, which can lag ~15 minutes.")


def render_guide():
    st.markdown(
        """
**A normal day**
1. **Trade** - the top line is the market's state (for example *NIFTY 50: FALLING DAY* or *SIDEWAYS - AVOID*). Under it, NIFTY 50 and
   BANK NIFTY show whether there is an F&O call. Pick any symbol below for its own call. A call shows **BUY SIDE · CALL** or
   **SELL SIDE · PUT**, the contract to buy (for example *BUY BANKNIFTY 56000 PE*), and Entry, Stop-loss, Target 1, Target 2, Quantity,
   Max loss. Once issued the levels are **locked** and never move.
2. **Trades** - every suggestion of a date, in four lists: Active, Waiting, Closed, Never executed, with the time each was suggested,
   executed and closed. Under them: the end-of-day report and overall performance.
3. **BTST** - recorded automatically between 3:15 and 3:30 PM (see below). Day-by-day history is in the same tab.
4. **Market** - indices, sectors and the pre-open status. **Analyze** - the full reading of one symbol. **Back-test** - the same rules on past candles.
   **Strategy** - a separate rule set (candle volume + volume by price + price action + S1 / S2 / R1 / R2) with its own back-test; it does not change the calls above.
5. **Settings** - capital and risk, safety limits, scanner, BTST, watchlist, backup.

**Buy side and sell side (F&O)**
- BUY side = price expected to rise: buy the stock, or buy a **Call (CE)**. SELL side = price expected to fall: sell the stock (intraday
  only in cash) or buy a **Put (PE)**. Only option *buying* is suggested - never writing.
- On a **falling day** sell-side ideas are allowed even if the bigger trend is up (the quantity is cut to 75%), and buy ideas wait. On a
  **rising day** it is the other way round. A sideways or zig-zag day blocks both sides.
- Strike: at-the-money for fast intraday trades, one strike in-the-money for slower ones. Choose the nearest strike in your broker's option
  chain. Exit by the **index / stock** price levels - every level here is on the underlying, not on the premium.
- The **F&O premium helper** (inside a call) takes the lot size and the premium you see and shows rough premiums at the stop-loss and targets,
  the cost of a lot and how many lots fit your risk. It is an estimate (delta about 0.5-0.6; time decay ignored).

**BTST (buy near the close, sell next morning)**
Between 3:15 and 3:30 PM the whole day is read: where it closed in its range, volume against its 20-day average (projected to a full day),
the volume-vs-candle-size reading of the day and of the last hour, trend, RSI, ADX, breakout of the 20-day range, room to the next
support / resistance, the Nifty, the symbol's own past results with this rule. Every check must pass. A strong close gives a
**BUY (Call)** call; a weak close gives a **SELL (Put)** call - a stock cannot be sold overnight in cash, so it is a PUT. At most 3 calls a
day, quantity 75% of an intraday call. Each call is followed the next morning: stop-loss, Target 1 (half booked), Target 2, or a **morning
exit at 10:30 AM**. A gap can open beyond the stop-loss - then it fills at the open, not at the stop.

**Sideways and choppy days**
Before any call the Nifty and the symbol are judged two ways: is the trend weak, and has *today* been a zig-zag day. If so, a red box and a
pop-up say *Please avoid trading, Market is unpredictable* and new calls are blocked (only a stock trending strongly on its own can pass).
The Analyze tab headline uses the same reading, so the two tabs always agree: the trend indicators look back 20-50 candles and can still
say "bullish" after a day of going nowhere - the headline then says SIDEWAYS - AVOID and mentions the trend reading. Settings let you
change how strict this is, the first minute of the day for new calls (default 10:15 AM), the safety stop (stop-losses per **side** per day,
default 3) and the cap on running calls per side (default 4).

**Today's support and resistance**
On 5m / 15m / 1h charts two supports (green) and two resistances (red) are drawn from the day's **open price** as thin lines to the 3:30 PM
close. When a candle **closes** beyond the outer line, two new supports and resistances are drawn around the new price, the old lines
fade, and the history stays in the box under the chart. A quick spike that does not close beyond a line changes nothing.

**What is checked before any intraday call**
Market hours and data freshness · sideways / choppy market · the bigger timeframe's trend (relaxed when today's move is clear) · Nifty's
trend and today's move · this timeframe's trend · support / resistance strength · a confirming candle · volume and volume spread ·
reward:risk (1.5+) · stop distance · volatility · not chasing · your quantity · the safety limits. Anything failing = no call.
Not checked: news, results dates, global cues, circuit / ban lists - look at those yourself.

**How results are counted**
Half the quantity is booked at Target 1, the stop for the rest moves to the entry, and the rest exits at Target 2, back at the entry, or at the
3:15 PM square-off (intraday) / 10:30 AM next morning (BTST). If one candle touches both the stop and a target, the stop is assumed first.
Brokerage, taxes and slippage are not deducted; P&L is for the stock or index itself, not the option premium. **Win rate** = winners ÷
finished trades · **Profit factor** = money won ÷ money lost · **Expectancy** = average result per trade · **Max drawdown** = biggest fall
from a profit peak.

**Moving the chart**
Drag to look at older candles, pinch to zoom, or tap 1D / 1W / 1M. This never changes a call. The round **➜** button (bottom-right of the
chart) returns to the live candles. On a phone, touch the page just outside the chart to scroll.

**Saving your data and keeping the scanner running**
Calls, watchlist and settings are saved to a private branch called `data` in your own GitHub repository once `GITHUB_TOKEN` and
`GITHUB_REPO` are in the Streamlit app's Secrets (Settings → Data and backup). A free Streamlit app sleeps when nobody opens it, so the
file `.github/workflows/market-lens-scan.yml` makes GitHub run `scan_job.py` every 10 minutes on market days (and a few extra times between
3:15 and 3:30 PM for BTST): it finds calls, records them and follows running calls. GitHub's timer can be a few minutes late and Yahoo
may refuse a GitHub server - the status line and Settings show when the job last ran.

**Be careful**
- The filters, volume-spread rules, day levels and BTST checks are rule-based heuristics, not calibrated on real data. They reduce bad
  trades; they cannot remove them. Run the Back-test and paper-trade before real money.
- Yahoo data is free and can lag up to ~15 minutes. Confirm the live price in your broker before ordering.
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


def render_market() -> None:
    """Market tab: the indices / sectors map, or the pre-open status (opens on Pre-open while the pre-open session runs)."""
    pre_now = PO.phase(J.ist_now())["key"] in ("preopen", "preopen2")
    view = st.radio("Show", ["Indices and sectors", "Pre-open status"], index=1 if pre_now else 0, horizontal=True, key="mk_view")
    if view == "Pre-open status":
        render_preopen()
    else:
        render_market_indices()


with tab_t:
    in_fragment(render_trade, 60 if live_mode else None)
with tab_tr:
    in_fragment(render_trades, 60 if live_mode else None)
with tab_m:
    in_fragment(render_market)
with tab_a:
    in_fragment(render_analyze)
with tab_s:
    in_fragment(render_strategy)
with tab_b:
    in_fragment(render_btst)
with tab_bt:
    in_fragment(render_backtest, 3 if bt_runner.running() else None)
with tab_set:
    with st.expander("Watchlist", expanded=False):
        render_watchlist()
    with st.expander("Data and backup", expanded=False):
        backup_panel()
    with st.expander("How it works", expanded=False):
        render_guide()

md('<div class="ml-foot">Educational Purpose Only · Market Lens is not a SEBI-registered advisor · nothing here is financial or '
   "trading advice · Stock and F&amp;O trading involve high risk.</div>")

ML_DONE.append(5)        # end of part 5 - if this line is missing, the file was cut off while copying
