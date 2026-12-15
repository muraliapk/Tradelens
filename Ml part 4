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


def render_market() -> None:
    c1, c2 = st.columns([1, 3])
    if c1.button("🔄 Refresh", key="mk_refresh"):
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
    md('<div class="ml-h">⭐ Your watchlist</div>')
    wl = journal.get_watchlist() or []
    st.caption(f"The scanner currently watches {len(universe)} symbols (Settings → What the scanner watches). "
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
    if b1.button("➕ Add all Nifty 50", key="wl_n50"):
        journal.set_watchlist(wl + [s for s in FD.NIFTY50 if s not in wl])
        st.rerun()
    if b2.button("Clear watchlist", key="wl_clear", disabled=not wl):
        journal.set_watchlist([])
        st.rerun()
    if not wl:
        note("Your watchlist is empty. Add symbols above, or tap ☆ Add to watchlist on the Trade tab.")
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
    st.caption("A call appears in the Suggestion Box only when every check passes - a symbol with no call just means 'nothing to do'.")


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
    md('<div class="ml-h">🧪 Back-test</div>')
    st.caption("Replays the SAME rules the live scanner uses over past candles, one step at a time, using only candles that had "
               "already closed at each moment (no peeking ahead). Calls and results are saved here separately from your live journal.")
    running = bt_runner.running()
    stat = dict(bt_runner.status)
    with st.expander("⚙️ What to test", expanded=not running and not bt_journal.all()):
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
            st.download_button("⬇️ Download trades (CSV)", data=csv, file_name="market_lens_backtest.csv", mime="text/csv", key="bt_csv")
    note("How far to trust this: it is the rules run on Yahoo's free candles. No brokerage, taxes or slippage; today's Nifty 50 list "
         "is used for the past (stocks that fell out are missing - this flatters results); entries assume you got the suggested "
         "price. A good back-test does not promise future profit, and fewer than ~30 trades proves little. Use it to compare "
         "settings and to see how bad a bad patch can get (max drawdown).", "accent")
    if st.button("🗑️ Clear saved back-test…", key="bt_wipe"):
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
        icon = "🟢" if it["tone"] > 0 else "🔴" if it["tone"] < 0 else "⚪"
        when = f" · {it['time']:%d %b %H:%M}" if it.get("time") is not None else ""
        hint = f'<div style="font-size:.84rem;margin-top:.15rem"><i>→ {esc(it["hint"])}</i></div>' if it.get("hint") else ""
        title = esc(it["title"])
        if it.get("link"):
            title = f'<a href="{esc(it["link"])}" target="_blank" rel="noopener">{title}</a>'
        md(f'<div class="ml-note">{icon} {title}<div style="font-size:.78rem;color:{MUTED}">{esc(it.get("source", ""))}{esc(when)}</div>{hint}</div>')


def render_preopen() -> None:
    now = J.ist_now()
    md('<div class="ml-h">🌅 Pre-open market status</div>')
    ph = PO.phase(now)
    pre = ph["key"] in ("preopen", "preopen2")
    if st.button("🔄 Refresh now", key="po_refresh"):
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

    with st.expander("🌍 Global cues (last close)", expanded=True):
        tab = cues.get("table")
        if tab is not None and len(tab):
            perf_rows_html(tab, cols=("Day %", "1W %"))
            if cues.get("missing"):
                st.caption("No data from Yahoo for: " + ", ".join(cues["missing"]) + ".")
        else:
            note("Global cues could not be loaded from Yahoo right now.")

    with st.expander("📚 How the Nifty reacted on similar nights (history)", expanded=True):
        h = d.get("history") or {}
        if h.get("ok"):
            t = h["table"].copy()
            t[""] = ["◀ like last night" if i == h.get("current") else "" for i in range(len(t))]
            html_table(t)
            st.caption(f"Based on about {h['years']} years of Nifty and S&P 500 daily candles. 'Opened higher %' counts days the Nifty "
                       "opened above the previous close. Past behaviour is a tendency, not a promise.")
        else:
            note(h.get("why") or "History is not available.")

    with st.expander("📋 NSE pre-open order book (F&O stocks)", expanded=pre):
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

    with st.expander("📈 How the volume is building (10 Nifty heavyweights)", expanded=not pre):
        if vb.get("ok"):
            md(f'<div class="ml-note accent">Volume so far is <b>{vb["median"]:.2f}x</b> of a normal day at this time - '
               f'<b>{esc(vb["label"])}</b>. {vb["advancers"]} of {vb["of"]} stocks are up.</div>')
            html_table(vb["table"])
            st.caption("Compared with the average of the previous ≤10 days up to the same time of day (15-minute candles).")
        elif ph["key"] in ("before", "preopen", "preopen2", "weekend"):
            note("Trading volume starts building at 9:15 AM. This table fills in after the open.")
        else:
            note(vb.get("why") or "Volume data is not available right now.")

    with st.expander("⚡ How the market reacted after the open", expanded=not pre):
        if rx.get("ok"):
            for ln in rx["reads"]:
                st.markdown("• " + ln)
        else:
            note(rx.get("why") or "This appears once the market opens at 9:15 AM.")

    with st.expander(f"📰 Market news ({len(nws.get('items') or [])})", expanded=True):
        if nws.get("items"):
            _po_news(nws["items"])
            st.caption("Tone (🟢 / 🔴) is read from keywords in the headline only - it can be wrong. The line under a headline is a "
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
**How Market Lens works**
1. Open the **Trade** tab, pick a symbol and a timeframe (5m / 15m / 1h for intraday, 1d for swing). 15m is the default everywhere.
2. The big banner says **BUY SIDE** or **SELL SIDE** and *when*: **ENTER NOW**, **PLACE A LIMIT ORDER**, **WAIT**,
   **NO TRADE**, **ON HOLD**, or **Please avoid trading, Market is unpredictable** (sideways / choppy market).
3. The plan shows **Entry, Stop-loss, Target 1, Target 2, Quantity and Max loss**. The chart draws only those four lines.
4. Once a call is issued its levels are **locked** - they never move. It stays until the stop-loss or targets are hit, it
   expires, or you drop it.
5. Every call is written into the **Suggestion Box** with the time it came, and later updated with what happened.
   Pick a date above the box to see that day's **summary**, then the trades in separate lists: **Active** (executed, running),
   **Waiting** (order placed, not executed yet) and **Closed**. Each card shows when it was **suggested, executed and closed**,
   the prices, and how long it was held. Calls that never got executed are listed apart.
6. The **End-of-day report** (under the box) gives win rate, net profit / loss, profit factor, expectancy, drawdown, total R,
   holding time, and a split by side / timeframe / entry hour / stock. You can download it as text or CSV.

**Sideways and choppy days (why a warning pops up)**
Before any call, the Nifty is judged two ways: is the trend weak (ADX, moving averages, path efficiency), and has *today* been a
zig-zag day (price criss-crossing the day's average, closing back inside the opening range, a small range for the day).
If the market is sideways or choppy a red box and a pop-up say **Please avoid trading, Market is unpredictable** and new calls are
blocked - except a stock that is trending strongly on its own. The pop-up returns on the next refreshes (up to 3) until you tap OK;
the red box stays. The **volume spread** (price range vs volume of each candle) is checked too: a rise on thin volume, an
up-move that fails on heavy volume, or heavy selling at the lows all count against a call.
How strict this is can be changed in Settings (**Sideways / choppy-day filter**: Balanced, Strict or Off). New calls also
wait until **10:15 AM** by default (**No new calls before**): in the first minutes the day cannot be judged, so early calls are guesses.
Two safety limits in Settings: the **daily safety stop** (default 3 stop-losses, then no new calls that day) and the **same-side cap**
(default 4 calls on one side, because all-buy or all-sell calls are really one bet on the market). Set 0 to switch either off.

**Today's support & resistance**
On 5m / 15m / 1h charts, 2 strong supports (green) and 2 strong resistances (red) are drawn from the day's **open price** as thin
dash-dot lines that run to the 3:30 PM close. Their values, strength and the reason each matters are in the box under the chart.
When a candle **closes** beyond the outer line (R2 or S2 - or the first line, if you choose that option in the box), two new
supports and two new resistances are drawn around the new price, the old lines fade, and the history stays in the box. A quick
spike that does not close beyond a line does not move them. The lines are recalculated from the day's candles, so a refresh never
changes them.

**Pre-open tab**
Global cues (US, Asia, crude, dollar, gold, VIX) turned into one mood, how the Nifty reacted on past days that followed a similar
S&P 500 night, market news with a keyword tone, NSE's pre-open order book when NSE answers (9:00 - 9:15 AM only), and after the open
the Nifty's opening reaction and how volume is building against a normal day. It describes the mood - it does not predict the day.
Yahoo has no pre-open order book or index volume, and NSE may refuse this server, so some boxes can be empty.

**Moving the chart**
Drag the chart to look at older candles, pinch (or scroll the mouse wheel) to zoom, or tap **1D / 1W / 1M** above it. Moving the
chart only changes what you see - the call is decided from the data and is never changed by where the chart is. The round **➜**
button on the chart's bottom-right corner takes you back to the live candles in one touch. On a phone, touch the page just outside
the chart to scroll the page itself.

**What is checked before any call (all of it, every time)**
Market hours and data freshness · sideways / choppy market (the Nifty and the stock) · the bigger timeframe's trend · Nifty's
trend · this timeframe's trend · strength of the support / resistance zone · a confirming candle · volume and volume spread ·
reward:risk (at least 1.5) · stop distance · volatility · not chasing an extended move · your quantity · the daily stop and
same-side limits. Anything failing = no call.
Not checked: news, results dates, global cues, circuit / ban lists - look at those yourself.

**Buy side / sell side and F&O**
- BUY side = the price is expected to go up: buy the stock, or buy a **Call (CE)** in F&O.
- SELL side = the price is expected to go down: sell the stock (intraday only in cash), or buy a **Put (PE)** in F&O.
- The F&O card gives the strike to pick (at-the-money for fast intraday trades, one strike in-the-money for slower ones). Strike
  gaps differ per stock and NSE revises them, so choose the nearest strike in your broker's option chain. Exit by the
  **stock's or index's** price levels - every level here (entry, stop-loss, targets, day support / resistance) is on the underlying.
  Only option **buying** is suggested.
- The **F&O premium helper** (inside the call) takes the lot size (from your broker) and the premium you see in the option chain,
  and shows a rough premium at the stop-loss and the targets, the cost of a lot, and how many lots fit within your risk. It assumes
  the premium moves about half (ATM) or 0.6 (ITM) of the underlying's move, and ignores time decay and volatility - an estimate only.
  Nifty and Bank Nifty are scanned too; their quantity is shown in index units, sized by risk.

**How results are counted**
Half the quantity is booked at Target 1; the stop for the rest moves to the entry; the rest exits at Target 2, back at the
entry, or at the 3:15 PM square-off (intraday). If one candle touches both the stop and a target, the stop is assumed first.
"ENTER NOW" calls are assumed filled at the suggested price. Brokerage, taxes and slippage are not deducted, and the P&L is for
the stock itself (option premiums will move differently).
- **Win rate** = winning trades ÷ finished trades · **Profit factor** = money won ÷ money lost (above 1 = profitable) ·
  **Expectancy** = average profit or loss per trade · **Max drawdown** = the biggest fall from a profit peak.

**Market and Watchlist**
The **Market** tab shows Nifty 50, Bank Nifty, Financial Services, Midcap and the VIX, plus sector performance (today / 1 week /
1 month / 3 months). The **Watchlist** tab keeps your own symbols (also ☆ on the Trade tab); they are scanned in the background and
listed first in the symbol lists.

**Back-test**
The Back-test tab replays the same rules over the last 1-6 months of past candles and records every call it would have made, with
the same win rate / profit factor / expectancy / drawdown numbers. Yahoo gives only ~60 days of 15m and 5m candles, so for 6 months
use 1h and 1d. It is an estimate, not a promise.

**BTST (buy near the close, sell next morning)**
Around 3:00 PM IST open the BTST tab and tap Scan now. Read the Nifty trend line first, check the flags and the room to the next
resistance, buy near the close with the stop in the plan, and exit next morning at the targets or by about 10:30 AM.

**Saving your data (so a restart erases nothing)**
Calls, watchlist and settings are saved to a private branch called `data` in your own GitHub repository once you add `GITHUB_TOKEN`
and `GITHUB_REPO` in the Streamlit app's Secrets (Settings → "How to make the data permanent"). The status line at the top says
**💾 saved** when it works and **⚠️ not permanent** when it does not.

**Keep it running when the page is closed**
A free Streamlit app sleeps when nobody opens it, so it cannot scan by itself. The file `.github/workflows/market-lens-scan.yml`
makes GitHub run `scan_job.py` every 10 minutes on market days: it finds calls, records them and follows running calls to the
target or stop-loss, then saves to the same `data` branch. Open the page any time and everything is already there. GitHub's timer can
be a few minutes late, and Yahoo may sometimes refuse a GitHub server - the Settings panel shows when the job last ran.

**Be careful with**
- The sideways / choppy test, the volume-spread rules and the day levels are rule-based heuristics. They reduce bad trades; they cannot
  remove them. A few stop-losses in one day do not prove the rules are wrong, and a few wins do not prove they are right.
- The rules are rule-based. Run the Back-test and paper-trade before using real money.
- Yahoo data is free and can lag up to ~15 minutes. Always confirm the live price in your broker before ordering.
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


tab_t, tab_p, tab_a, tab_b, tab_m, tab_w, tab_bt, tab_g = st.tabs(
    ["🎯 Trade", "🌅 Pre-open", "📊 Analyze", "🌙 BTST", "🏛️ Market", "⭐ Watchlist", "🧪 Back-test", "ℹ️ Guide"])
with tab_t:
    in_fragment(render_trade, 60 if live_mode else None)
with tab_p:
    in_fragment(render_preopen, 60 if PO.phase(J.ist_now())["key"] in ("preopen", "preopen2") else None)
with tab_a:
    in_fragment(render_analyze)
with tab_b:
    in_fragment(render_btst)
with tab_m:
    in_fragment(render_market)
with tab_w:
    in_fragment(render_watchlist)
with tab_bt:
    in_fragment(render_backtest, 3 if bt_runner.running() else None)
with tab_g:
    render_guide()

md('<div class="ml-foot">Educational Purpose Only · Market Lens is not a SEBI-registered advisor · nothing here is financial or '
   "trading advice · Stock and F&amp;O trading involve high risk.</div>")

ML_DONE.append(4)        # end of part 4 - if this line is missing, the file was cut off while copying
