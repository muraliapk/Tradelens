# Market Lens - part 5 of 5 (continues ml_part4.py). Loaded by app.py - do not run on its own.
# --------------------------------------------------------------------------
# MARKET: current performance · pre-open · sentiment · FII / DII timing · news (major news is recorded by date)
# --------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def load_market():
    return FD.performance_table(FD.MARKET_INDICES), FD.performance_table(FD.SECTOR_INDICES), datetime.now(IST)


@st.cache_data(ttl=300, show_spinner=False)
def load_preopen(bucket: str):
    return PO.build(pd.Timestamp(bucket))


@st.cache_data(ttl=300, show_spinner=False)
def load_news(bucket: str):
    return PO.news(14)


@st.cache_data(ttl=1800, show_spinner=False)
def load_fii(bucket: str):
    return FL.fii_dii()


@st.cache_data(ttl=3600, show_spinner=False)
def load_profile(day: str):
    return FL.time_profile(FD.history_many(PO.HEAVY, "15m"))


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
    return f'<span class="{"ml-pos" if v > 0.005 else "ml-neg" if v < -0.005 else "ml-flat"}">{v:+.2f}%</span>'


def perf_rows_html(df: pd.DataFrame, cols=("Day %", "1W %", "1M %", "3M %")) -> None:
    head = "<th>Name</th><th>Price</th>" + "".join(f"<th>{esc(c.replace(' %', ''))}</th>" for c in cols)
    rows = []
    for _, r in df.iterrows():
        price = _num(r["Price"])
        rows.append(f"<tr><td>{esc(r['Name'])}</td><td>{esc(inr(price)) if price is not None else 'no data'}</td>" + "".join(f"<td>{pct_html(r[c])}</td>" for c in cols) + "</tr>")
    md(f'<div class="ml-scroll"><table class="ml-table"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def bars_html(df: pd.DataFrame, col: str) -> None:
    vals = [(r["Name"], _num(r[col])) for _, r in df.iterrows()]
    vals = [(n, v) for n, v in vals if v is not None]
    if not vals:
        return
    top = max(abs(v) for _, v in vals) or 1.0
    rows = [f'<div class="ml-bar-row"><div>{esc(n)}</div><div class="ml-bar-track"><div class="ml-bar {"pos" if v >= 0 else "neg"}" '
            f'style="width:{max(3.0, abs(v) / top * 100):.0f}%"></div></div><div class="ml-bar-val">{pct_html(v)}</div></div>'
            for n, v in sorted(vals, key=lambda x: x[1], reverse=True)]
    md('<div class="ml-bars">' + "".join(rows) + "</div>")


def render_market_indices() -> None:
    c1, c2 = st.columns([1, 3])
    if c1.button("Refresh", key="mk_refresh"):
        load_market.clear()
    with st.spinner("Reading the indices from Yahoo…"):
        idx, sec, at = load_market()
    if idx["Price"].isna().all() and sec["Price"].isna().all():
        load_market.clear()
        note("Yahoo did not return any index data right now (it may be busy). Tap Refresh in a minute.", "warn")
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
    dayv = [v for v in (_num(x) for x in sec["Day %"]) if v is not None]
    if dayv:
        best = sec.loc[sec["Day %"].astype(float).idxmax(), "Name"]
        worst = sec.loc[sec["Day %"].astype(float).idxmin(), "Name"]
        note(f"{sum(1 for v in dayv if v > 0)} of {len(dayv)} sectors are up today. Strongest: {best}. Weakest: {worst}. Sectors moving together with Nifty is a "
             "healthy trend; a lone sector moving is a rotation.", "accent")
    eyebrow("Sector performance")
    per = st.radio("Show", ["Today", "1 week", "1 month", "3 months"], horizontal=True, key="mk_period", label_visibility="collapsed")
    bars_html(sec, {"Today": "Day %", "1 week": "1W %", "1 month": "1M %", "3 months": "3M %"}[per])
    with st.expander("Full table - indices and sectors", expanded=False):
        perf_rows_html(idx)
        st.write("")
        perf_rows_html(sec.sort_values("Day %", ascending=False, na_position="last"))
    miss = [n for n, p in zip(sec["Name"], sec["Price"]) if _num(p) is None]
    if miss:
        st.caption("No data from Yahoo right now for: " + ", ".join(miss) + ".")
    st.caption("Day = vs the previous close · 1W = 5 trading days · 1M = 21 · 3M = 63. A map of the market - it does not create suggestions by itself.")


def _po_news(items: list) -> None:
    for it in items:
        icon = '<span class="ml-pos">▲</span>' if it.get("tone", 0) > 0 else '<span class="ml-neg">▼</span>' if it.get("tone", 0) < 0 else '<span class="ml-flat">●</span>'
        when = f" · {pd.Timestamp(it['time']):%d %b %H:%M}" if it.get("time") not in (None, "") else ""
        hint = f'<div style="font-size:.84rem;margin-top:.15rem"><i>→ {esc(it["hint"])}</i></div>' if it.get("hint") else ""
        title = esc(it["title"])
        if it.get("link"):
            title = f'<a href="{esc(it["link"])}" target="_blank" rel="noopener">{title}</a>'
        md(f'<div class="ml-note">{icon} {title}<div style="font-size:.78rem;color:{MUTED}">{esc(it.get("source", ""))}{esc(when)}</div>{hint}</div>')


def render_preopen() -> None:
    now = J.ist_now()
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
    now_txt, built_txt = now.strftime("%a %d %b %H:%M"), d["built_at"].strftime("%H:%M")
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
    with st.expander("How the Nifty reacted on similar nights (history)", expanded=False):
        h = d.get("history") or {}
        if h.get("ok"):
            t = h["table"].copy()
            t[""] = ["◀ like last night" if i == h.get("current") else "" for i in range(len(t))]
            html_table(t)
            st.caption(f"Based on about {h['years']} years of Nifty and S&P 500 daily candles. Past behaviour is a tendency, not a promise.")
        else:
            note(h.get("why") or "History is not available.")
    with st.expander("NSE pre-open order book (F&O stocks)", expanded=pre):
        if "nse" not in d:
            note("NSE fills this table only during the pre-open session, 9:00 - 9:15 AM. Open this tab in that window.")
        elif nse.get("ok"):
            t = nse["table"].copy()
            if "Buy qty (total)" in t and "Sell qty (total)" in t:
                t["Buy ÷ sell"] = (t["Buy qty (total)"] / t["Sell qty (total)"]).round(2)
            st.markdown("**Most traded in the pre-open (matched quantity)**")
            html_table(t.sort_values("Matched quantity", ascending=False).head(12))
            st.caption(f"NSE time stamp: {nse.get('time') or '-'}. 'Buy ÷ sell' above 1 means more buy orders than sell orders are waiting.")
        else:
            note(f"NSE did not answer ({nse.get('error') or d['errors'].get('nse', 'no reply')}). NSE often refuses cloud servers and Yahoo has no pre-open "
                 "order book, so this can stay empty. Check the pre-open table in your broker app.")
    with st.expander("How the volume is building (10 Nifty heavyweights)", expanded=False):
        if vb.get("ok"):
            md(f'<div class="ml-note accent">Volume so far is <b>{vb["median"]:.2f}x</b> of a normal day at this time - <b>{esc(vb["label"])}</b>. '
               f'{vb["advancers"]} of {vb["of"]} stocks are up.</div>')
            html_table(vb["table"])
        else:
            note(vb.get("why") or "Trading volume starts building at 9:15 AM. This fills in after the open.")
    with st.expander("How the market reacted after the open", expanded=False):
        if rx.get("ok"):
            for ln in rx["reads"]:
                st.markdown("• " + ln)
        else:
            note(rx.get("why") or "This appears once the market opens at 9:15 AM.")
    if d.get("errors"):
        st.caption("Some sources failed: " + "; ".join(f"{k}: {v}" for k, v in d["errors"].items()))


def sentiment_signals(d: dict, idx: pd.DataFrame, sec: pd.DataFrame) -> tuple:
    """A transparent count: each free-data signal votes +1 / -1 / 0. (label, [lines])."""
    votes, lines = 0, []
    cues, nws, rx = (d or {}).get("cues") or {}, (d or {}).get("news") or {}, (d or {}).get("reaction") or {}
    if cues.get("used"):
        v = 1 if cues["score"] >= 10 else -1 if cues["score"] <= -10 else 0
        votes += v
        lines.append(f"Global cues: {cues.get('label', '')} (score {cues['score']:+.0f}) → {'+1' if v > 0 else '-1' if v < 0 else '0'}")
    if nws.get("items"):
        diff = nws.get("positive", 0) - nws.get("negative", 0)
        v = 1 if diff >= 2 else -1 if diff <= -2 else 0
        votes += v
        lines.append(f"News tone: {nws.get('label', '')} ({nws.get('positive', 0)} positive, {nws.get('negative', 0)} negative) → {'+1' if v > 0 else '-1' if v < 0 else '0'}")
    try:
        row = idx[idx["Name"] == "Nifty 50"].iloc[0]
        day = _num(row["Day %"])
        if day is not None:
            v = 1 if day >= 0.3 else -1 if day <= -0.3 else 0
            votes += v
            lines.append(f"Nifty today: {day:+.2f}% → {'+1' if v > 0 else '-1' if v < 0 else '0'}")
    except Exception:
        pass
    dayv = [x for x in (_num(a) for a in sec["Day %"]) if x is not None]
    if len(dayv) >= 5:
        share = sum(1 for x in dayv if x > 0) / len(dayv)
        v = 1 if share >= 0.65 else -1 if share <= 0.35 else 0
        votes += v
        lines.append(f"Breadth: {sum(1 for x in dayv if x > 0)} of {len(dayv)} sectors up → {'+1' if v > 0 else '-1' if v < 0 else '0'}")
    try:
        vx = _num(idx[idx["Name"].str.contains("VIX")].iloc[0]["Day %"])
        if vx is not None:
            v = -1 if vx >= 5 else 1 if vx <= -5 else 0
            votes += v
            lines.append(f"India VIX (fear gauge): {vx:+.1f}% → {'+1' if v > 0 else '-1' if v < 0 else '0'}")
    except Exception:
        pass
    label = ("Positive" if votes >= 3 else "Mildly positive" if votes >= 1 else "Neutral / mixed" if votes == 0 else "Mildly negative" if votes >= -2 else "Negative")
    return label, lines


def render_sentiment() -> None:
    now = J.ist_now()
    stamp = now.floor("5min")
    idx, sec, at = load_market()
    try:
        d = load_preopen(f"{stamp:%Y-%m-%d %H:%M}")
    except Exception:
        d = {}
    label, lines = sentiment_signals(d, idx, sec)
    rx = (d or {}).get("reaction") or {}
    cues = (d or {}).get("cues") or {}
    eyebrow("Pre-open performance and sentiment")
    tiles([("Market sentiment", label, "rule-based count of the signals below", "win" if "ositive" in label else "loss" if "egative" in label else ""),
           ("Global mood", cues.get("label", "No data"), f"score {cues['score']:+.0f}" if cues.get("used") else ""),
           ("Nifty opening gap", f"{rx['gap']:+.2f}%" if rx.get("ok") else "–", "vs yesterday's close" if rx.get("ok") else "after 9:15 AM",
            "win" if rx.get("ok") and rx["gap"] > 0 else "loss" if rx.get("ok") and rx["gap"] < 0 else "")], accent_first=True)
    for ln in lines:
        st.markdown("• " + ln)
    for ln in (d or {}).get("summary", [])[:3]:
        st.markdown("• " + ln)
    st.caption("Sentiment is a plain count of free-data signals (global cues, news tone, Nifty, sector breadth, India VIX). It describes the mood - it is not a forecast.")

    eyebrow("FII and DII - published figures")
    fii = load_fii(f"{now:%Y-%m-%d %H}")
    if fii.get("ok"):
        html_table(pd.DataFrame([{"Who": r["who"], "Date": r["date"], "Bought (₹ cr)": r["buy"], "Sold (₹ cr)": r["sell"], "Net (₹ cr)": r["net"]} for r in fii["rows"]]))
        for ln in FL.flow_read(fii["rows"]):
            st.markdown("• " + ln)
        st.caption("Source: NSE (provisional cash-market figures, published after the close, about 6 - 7 PM IST).")
    else:
        note(f"NSE did not give the FII / DII figures ({fii.get('error') or 'no reply'}). NSE often refuses cloud servers, and publishes the day's numbers only after "
             "the close (about 6 - 7 PM IST). Nothing is guessed here - check NSE's website or your broker app.", "warn")

    eyebrow("When to expect FII and DII entry and exit - ESTIMATE")
    prof = load_profile(f"{now:%Y-%m-%d}")
    if prof.get("ok"):
        for ln in FL.timing_read(prof["table"]):
            st.markdown("• " + ln)
        html_table(prof["table"].round(1))
        st.caption(f"ESTIMATE from the volume pattern of {prof['stocks']} Nifty heavyweights over about {prof['days']} trading days of 15-minute candles: it shows "
                   "WHEN large orders have the volume to trade, not WHO traded. Yahoo has no FII / DII flow by time. Real FII / DII figures appear only after the close, "
                   "so today's entry or exit is visible in the evening data and tomorrow morning's news.")
    else:
        note(prof.get("why") or "The volume pattern could not be loaded right now.")


def news_record(items: list, now: pd.Timestamp) -> None:
    """Major news (a topic that is known to move the market, or a strongly worded headline) is stored by date."""
    try:
        old = journal.get_settings().get("news_log") or {}
        new = FL.record_news(old, items, now)
        if new != old:
            journal.update_settings(news_log=new)
    except Exception:
        pass


def render_news() -> None:
    now = J.ist_now()
    if st.button("Refresh news", key="nw_refresh"):
        load_news.clear()
    nws = load_news(f"{now:%Y-%m-%d %H}:{now.minute // 10}")
    items = nws.get("items") or []
    news_record(items, now)
    eyebrow("Current news - stock market")
    if items:
        tiles([("Headlines", f"{len(items)}", f"{nws.get('positive', 0)} positive · {nws.get('negative', 0)} negative"), ("Tone", nws.get("label", "-"), "from headline keywords"),
               ("Major (recorded)", f"{len(FL.major_items(items))}", "move-the-market topics")])
        _po_news(items)
        st.caption("Tone (▲ / ▼) is read from keywords in the headline only - it can be wrong. The line under a headline is a general rule of thumb, not a prediction.")
    else:
        note(nws.get("error") or "No headlines found right now.")
    eyebrow("Major news record - by date")
    log = journal.get_settings().get("news_log") or {}
    days = sorted(log.keys(), reverse=True)
    if not days:
        note("Nothing recorded yet. Headlines that touch RBI, Fed, crude, FII flows, results and similar topics are saved here by date while the app is open.")
        return
    day = st.selectbox("Date", days, key="nw_day", format_func=lambda k: pd.Timestamp(k).strftime("%a %d %b %Y") + f" - {len(log[k])} item(s)")
    _po_news(sorted(log.get(day) or [], key=lambda x: str(x.get("time") or ""), reverse=True))
    st.caption("Recorded whenever the page is open and the news refreshes (kept 30 days). A headline is 'major' when it mentions a topic known to move the market.")


def render_market() -> None:
    now = J.ist_now()
    pre_now = PO.phase(now)["key"] in ("preopen", "preopen2")
    try:
        news_record((load_news(f"{now:%Y-%m-%d %H}:{now.minute // 10}") or {}).get("items") or [], now)      # major news is recorded whenever this tab is open
    except Exception:
        pass
    view = st.radio("Show", ["Current market", "Option chain", "Pre-open", "Sentiment and FII / DII", "News"], index=2 if pre_now else 0, horizontal=True, key="mk_view", label_visibility="collapsed")
    if view == "Current market":
        render_market_indices()
    elif view == "Option chain":
        render_option_chain()
    elif view == "Pre-open":
        render_preopen()
    elif view == "Sentiment and FII / DII":
        render_sentiment()
    else:
        render_news()


# --------------------------------------------------------------------------
# MARKET > OPTION CHAIN: one NSE option-chain CSV per index (NIFTY 50 and BANK NIFTY are kept apart).
# A newly uploaded file REPLACES the old one - NIFTY / BANK NIFTY decisions always use only the latest file.
# --------------------------------------------------------------------------
def _oi_text(x) -> str:
    x = abs(float(x or 0.0))
    return "%.2f L" % (x / 1e5) if x >= 1e5 else "%.0fk" % (x / 1e3)


def _chg_text(x) -> str:
    x = float(x or 0.0)
    return ("+" if x > 0 else "-" if x < 0 else "") + _oi_text(x)


def _chain_spot(sym: str):
    try:
        return float(get_frames(sym, "15m")["15m"]["Close"].iloc[-1])
    except Exception:
        return None


def _chain_strip(now: pd.Timestamp) -> None:
    sets = journal.get_settings()
    cells = []
    for slot in CH.SLOTS:
        s_ = CH.status(sets.get(CH.KEY[slot]), now, chain_max_age)
        if s_["ok"]:
            cells.append(f'<div class="b ok"><b>{esc(slot)}</b> · in use<br>file of {esc(hm(s_["uploaded_at"]))} · valid until {esc(hm(s_["valid_until"]))}</div>')
        else:
            cells.append(f'<div class="b bad"><b>{esc(slot)}</b> · not in use<br>{esc(s_["why"])}</div>')
    md('<div class="ml-oc">' + "".join(cells) + "</div>")


def _chain_upload(slot: str, now: pd.Timestamp) -> None:
    ss = st.session_state
    up = st.file_uploader(f"Upload the {slot} option-chain file (.csv from NSE)", type=["csv"], key="oc_file_" + slot,
                          help="NSE website > Option Chain > pick the index and expiry > Download (.csv). Upload it as it is - do not rename or edit it. "
                               "A new upload replaces the old file for this index.")
    if up is None:
        return
    try:
        parsed = CH.parse_csv(up.getvalue(), up.name)
        CH.check_upload(parsed, slot, _chain_spot(slot))
    except CH.ChainError as exc:
        st.error(str(exc))
        return
    mark = (getattr(up, "file_id", None), up.name, parsed["sha"])
    if ss.get("oc_done_" + slot) == mark:                # this very upload was already saved (the page just re-ran)
        return
    sets = journal.get_settings()
    old = sets.get(CH.KEY[slot])
    stored = CH.pack(parsed, slot, now, up.name, parsed.get("expiry"))
    try:
        an = CH.analyze(stored, _chain_spot(slot), now, {"chain_max_age": chain_max_age})
        log = (list(sets.get(CH.LOG_KEY) or []) + [CH.log_entry(an, slot, up.name)])[-CH.LOG_KEEP:]
    except CH.ChainError as exc:
        st.error(str(exc))
        return
    journal.update_settings(**{CH.KEY[slot]: stored, CH.LOG_KEY: log})          # the old file is dropped here - only this one is kept
    ss["oc_done_" + slot] = mark
    same = bool(old and old.get("sha") == parsed["sha"])
    ss["oc_flash"] = (f"{slot}: this is the same data as the file already loaded - its time was refreshed to {hm(now)}." if same else
                      f"{slot}: new file loaded at {hm(now)}" + (f" - the file of {hm(old['uploaded_at'])} was replaced." if old else "."))
    st.rerun()


def _walls_table(walls: list) -> None:
    if not walls:
        st.caption("No open interest on this side within range.")
        return
    html_table(pd.DataFrame([{"Strike": f"{w['strike']:,.0f}", "Open interest": _oi_text(w["oi"]), "Change": _chg_text(w["chg"]),
                              "Away": f"{w['dist']:,.0f} pts", "Reading (est.)": w["note"]} for w in walls]))


def _chain_output(slot: str, now: pd.Timestamp) -> None:
    stored = journal.get_settings().get(CH.KEY[slot])
    if not stored or not stored.get("rows"):
        note(f"No file for {slot} yet. Upload today's option-chain CSV above - the analysis appears here and {slot} ideas start using it.", "accent")
        return
    s_ = CH.status(stored, now, chain_max_age)
    spot = _chain_spot(slot)
    try:
        an = CH.analyze(stored, spot, now, {"chain_max_age": chain_max_age})
    except CH.ChainError as exc:
        st.error(str(exc))
        return
    if s_["ok"]:
        note(f"In use: the file uploaded at {hm(s_['uploaded_at'])} ({s_['age_min']:.0f} min ago), valid until {hm(s_['valid_until'])}. "
             f"{slot} decisions read only this file; upload a newer one and it replaces this one at once.", "good")
    else:
        note(f"{s_['why']} Decisions are NOT using this file. The numbers below are from the old file, for reference only.", "warn")
    for n_ in an["notes"]:
        note(n_, "warn")
    ex = an.get("expiry")
    items = [("Chain bias (est.)", f"{an['bias']} · {an['strength']}", f"score {an['bias_score']:+.0f} from PCR, fresh OI and wall layout",
              "win" if an["bias"] == "Bullish" else "loss" if an["bias"] == "Bearish" else ""),
             ("Index level", inr(an["spot"]), an["spot_src"]),
             ("PCR (open interest)", f"{an['pcr_oi']:.2f}" if an.get("pcr_oi") else "n/a", "put OI ÷ call OI"
              + (f" · volume {an['pcr_vol']:.2f}" if an.get("pcr_vol") else "")),
             ("Max pain", inr(an["max_pain"], 0) if an.get("max_pain") else "n/a", "strike where option buyers lose most (est.)"),
             ("Expected move", f"±{an['straddle']:,.0f} pts" if an.get("straddle") else "n/a",
              (f"{an['exp_move_pct']:.2f}% until expiry" if an.get("exp_move_pct") else "") + (f" · {pd.Timestamp(ex):%d %b} expiry" if ex else "")),
             ("A normal day's move", f"~{an['day_move']:,.0f} pts" if an.get("day_move") else "n/a",
              f"from ATM IV {an['iv_atm']:.1f}% (est.)" if an.get("iv_atm") else "")]
    tiles(items)
    for ln in an["lines"]:
        st.markdown("• " + ln)
    eyebrow("Resistance - biggest call open interest above the price")
    _walls_table(an["res_walls"])
    eyebrow("Support - biggest put open interest below the price")
    _walls_table(an["sup_walls"])
    st.caption("Call open interest is read as resistance and put open interest as support - that is an assumption (est.), not a fact: option writers "
               "can also be hedging. A wall that is shedding open interest is weakening; one that is adding is getting stronger.")
    with st.expander(f"What this file changes for {slot} trades", expanded=False):
        fl = max(float(CH.DEFAULTS["chain_noise_frac"]) * float(an["day_move"] or 0.0), 0.0)
        st.markdown(
            "• **Stop-loss** goes behind the nearest big option-chain wall that is far enough from the entry - at least 1.25 ATR or "
            f"{CH.DEFAULTS['chain_noise_frac'] * 100:.0f}% of a normal day's move{(' (about ' + format(fl, ',.0f') + ' points today)') if fl else ''}, "
            "whichever is bigger. It is never tighter than the old price-only stop. A wider stop means a smaller quantity, so the rupee risk stays the same.\n"
            "• **Targets** stop just before the next big wall on the other side, where price usually stalls.\n"
            f"• **A strong lean against the idea** (chain score beyond ±{CH.DEFAULTS['chain_gate']:.0f}) skips it - for example a BUY idea while the chain leans bearish.\n"
            "• **F&O helper** uses a real listed strike and its premium from this file (a snapshot).\n"
            "• The 100 marks (candle volume, price volume, price action, support / resistance) are unchanged.")
    c1, c2 = st.columns(2)
    if c1.button(f"Remove the {slot} file", key="oc_clear_" + slot):
        journal.update_settings(**{CH.KEY[slot]: None})
        st.session_state.pop("oc_done_" + slot, None)
        st.session_state["oc_flash"] = f"{slot}: file removed - {slot} ideas wait for a new upload."
        st.rerun()
    c2.caption(f"File: {stored.get('filename') or '-'} · {len(stored.get('rows') or [])} strikes kept")


def render_option_chain() -> None:
    now = J.ist_now()
    fl = st.session_state.pop("oc_flash", None)
    if fl:
        st.success(fl)
    note("NIFTY 50 and BANK NIFTY ideas are decided with the option-chain file you upload here - one file per index, kept apart. "
         "Upload again whenever you like (say 9:15, then 10:00): the newest file replaces the old one and everything below follows it. "
         "Stocks never use this file.", "accent")
    _chain_strip(now)
    slot = st.radio("Index", list(CH.SLOTS), horizontal=True, key="oc_slot", label_visibility="collapsed")
    _chain_upload(slot, now)
    _chain_output(slot, now)
    log = list(journal.get_settings().get(CH.LOG_KEY) or [])
    if log:
        with st.expander(f"Upload history ({len(log)}) - a record only, decisions never use it", expanded=False):
            html_table(pd.DataFrame([{"Uploaded": hm(x.get("uploaded_at")), "Date": str(x.get("uploaded_at", ""))[:10], "Index": x.get("symbol"),
                                      "Bias": x.get("bias"), "Score": x.get("score"), "PCR": x.get("pcr"), "Max pain": x.get("max_pain")}
                                     for x in reversed(log)]), max_rows=40)
    st.caption("The option chain is a snapshot: it changes all day, so a file older than the validity time (Dashboard > Settings) is ignored. "
               "NSE blocks cloud servers, so the file has to be uploaded by you.")


# --------------------------------------------------------------------------
# WATCHLIST: A the symbols closest to the strategy today (automatic, changes every day) · B back-test
# --------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def load_ranking(bucket: str, syms: tuple, tf: str, cap: float, risk: float, suggest: float, execute: float):
    syms = list(syms)
    try:
        prefetch(syms + [SC.PROXY[x.upper()] for x in syms if x.upper() in SC.PROXY], [tf, "1d"])
    except Exception:
        pass

    def one(s):
        fr = {tf: _safe_fetch(s, tf), "1d": _safe_fetch(s, "1d")}
        if s.upper() in SC.PROXY:
            fr["_proxy"] = _safe_fetch(SC.PROXY[s.upper()], tf)
        return s, fr
    with ThreadPoolExecutor(max_workers=6) as pool:
        frames = dict(pool.map(one, syms))
    frames = {k: v for k, v in frames.items() if v.get(tf) is not None and len(v[tf]) >= 90}
    return SB.rank_watchlist(frames, pd.Timestamp(bucket), tf, cap, risk, {"suggest": suggest, "execute": execute}, top=10, floor=50.0), len(frames)


STATUS_PILL = {"EXECUTION LEVEL": "exe", "SUGGESTION LEVEL": "sug", "ALMOST": "near", "WATCH": ""}


def watch_cards(rows: list) -> None:
    cells = []
    for i, r in enumerate(rows, 1):
        buy = r["side"] == "long" or r.get("side_text") == "BUY"
        needs = "".join(f"<li>{esc(n)}</li>" for n in (r.get("needs") or [])) or "<li>nothing big is missing</li>"
        lv = " · ".join(x for x in (f"S1 {inr(r['S1'])}" if r.get("S1") else "", f"R1 {inr(r['R1'])}" if r.get("R1") else "") if x)
        cells.append(
            f'<div class="ml-part"><div class="h">#{i} {esc(r["symbol"])} <span class="ml-chip {"buy" if buy else "sell"}">{"▲ BUY" if buy else "▼ SELL"}</span>'
            f'<span>{esc(SC._m(r["marks"]))}</span></div><div class="tr"><i style="width:{max(0.0, min(100.0, r["marks"])):.0f}%"></i></div>'
            f'<div class="x"><span class="ml-pill {STATUS_PILL.get(r["status"], "")}">{esc(r["status"].title())}</span> · price {inr(r.get("price"))}'
            + (f"<br>{esc(lv)}" if lv else "") + f'<ul class="ml-list">{needs}</ul></div></div>')
    md('<div class="ml-parts">' + "".join(cells) + "</div>")


def render_watchlist() -> None:
    now = J.ist_now()
    tf = "15m"
    eyebrow("Best to trade today - by the strategy")
    c1, c2 = st.columns([1, 3])
    if c1.button("Refresh list", key="wl_refresh"):
        load_ranking.clear()
    c2.caption(f"Automatic: all {len(universe)} symbols the scanner watches are scored with the same four parts, and the closest to a suggestion are listed. "
               "The list changes as the market moves and from day to day.")
    stamp = now.floor("5min")
    with st.spinner("Scoring the watched symbols… (first time can take 20 - 40 seconds)"):
        try:
            rows, n_ok = load_ranking(f"{stamp:%Y-%m-%d %H:%M}", tuple(universe), tf, capital, risk_pct, suggest_at, execute_at)
        except Exception as exc:
            rows, n_ok = [], 0
            note(f"The list could not be built right now ({exc}). Tap Refresh list in a minute.", "warn")
    if rows:
        watch_cards(rows)
        st.caption(f"{n_ok} symbols had enough {tf} candles. Marks = the best side's total of the four parts (25 each) at the latest closed candle. "
                   "'Needs' = the parts still short of marks. Buyer / seller dominance is estimated; indices use an index-ETF volume proxy.")
        if now.weekday() < 5 and now.hour * 60 + now.minute >= 9 * 60 + 30:      # the day-by-day record
            try:
                log = dict(journal.get_settings().get("watch_log") or {})
                log[f"{now:%Y-%m-%d}"] = [{"symbol": r["symbol"], "marks": round(float(r["marks"]), 1), "side_text": r["side_text"], "status": r["status"],
                                            "price": r.get("price"), "time": f"{now:%H:%M}"} for r in rows]
                for k in sorted(log, reverse=True)[30:]:
                    log.pop(k, None)
                journal.update_settings(watch_log=log)
            except Exception:
                pass
    elif n_ok == 0:
        note("No symbol has enough candles to score yet (Yahoo may be busy, or the market has not produced enough 15-minute candles).")
    else:
        note("No symbol is close to the strategy right now - that is a normal answer.")
    log = journal.get_settings().get("watch_log") or {}
    if log:
        eyebrow("Earlier days")
        day = st.selectbox("Date", sorted(log, reverse=True), key="wl_day", format_func=lambda k: pd.Timestamp(k).strftime("%a %d %b %Y"))
        html_table(pd.DataFrame([{"#": i, "Symbol": x["symbol"], "Side": x["side_text"], "Marks": x["marks"], "Status": x["status"].title(), "Price": x.get("price"),
                                  "Saved at": x.get("time")} for i, x in enumerate(log[day], 1)]))
        st.caption("The last list saved on each trading day while the app was open.")
    with st.expander("Add my own symbols to the watchlist", expanded=False):
        wl = journal.get_watchlist() or []
        with st.form("wl_form", clear_on_submit=True):
            raw_in = st.text_input("Add NSE symbol(s)", placeholder="e.g. DMART, PIDILITIND (comma separated)", key="wl_new")
            add = st.form_submit_button("Add")
        if add and raw_in.strip():
            good, bad = [], []
            for s in raw_in.replace("\n", ",").split(","):
                s = s.strip().upper()
                if s and s not in wl and s not in good:
                    (good if len(_safe_fetch(s, "1d")) >= 30 else bad).append(s)
            if good:
                journal.set_watchlist(wl + good)
                st.success("Added: " + ", ".join(good))
            if bad:
                st.error("No Yahoo data for: " + ", ".join(bad) + " - check the NSE code.")
            if good:
                st.rerun()
        if wl:
            st.caption("Your symbols: " + ", ".join(wl))
            gone = st.multiselect("Remove", wl, key="wl_remove")
            if st.button("Remove selected", key="wl_rm", disabled=not gone):
                journal.set_watchlist([s for s in wl if s not in gone])
                st.rerun()


# ---- back-test --------------------------------------------------------------------------------------------------
BT_DEFAULT = ["RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "SBIN", "ITC", "LT", "AXISBANK", "BHARTIARTL"]


@st.cache_resource(show_spinner=False)
def bt_box() -> dict:
    return {"status": {"state": "idle", "done": 0, "total": 0, "message": ""}, "result": None, "thread": None}


def bt_running() -> bool:
    t = bt_box()["thread"]
    return bool(t is not None and t.is_alive())


def _compact(res: dict, params: dict) -> dict:
    keep = ("suggest", "execute", "btst", "per_symbol", "by_band", "by_side", "by_session", "by_pattern", "by_trend", "by_volatility", "by_alignment",
            "notes", "assumptions", "coverage")
    out = {k: res.get(k) for k in keep}
    rows = []
    for t in sorted(res.get("trades", []), key=lambda x: str(x["signal_time"]), reverse=True)[:300]:
        rows.append({"Signal": str(t["signal_time"])[:16], "Symbol": t["symbol"], "Side": t["signal"], "Pattern": t["level"], "Marks": round(float(t["marks"]), 1),
                     "Band": t["band"], "Entry": round(float(t["entry"]), 2), "Exit": t["exits"], "Net P&L": round(float(t["net"]), 2), "R": round(float(t["r"]), 2)})
    out["trades"] = rows
    out["params"] = params
    out["finished"] = f"{J.ist_now():%Y-%m-%d %H:%M}"
    return J.jsonable(json_safe(out))


def json_safe(x):
    """Replace NaN / infinity (not valid JSON) with None, recursively."""
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _bt_worker(box: dict, jr, params: dict) -> None:
    stt = box["status"]
    try:
        syms = params["symbols"]
        stt.update(state="running", done=0, total=len(syms), message="Downloading 15-minute candles from Yahoo…")
        hist = FD.history_many(syms, "15m")
        prox = {s: SC.PROXY[s.upper()] for s in syms if s.upper() in SC.PROXY}
        proxies = {}
        if prox:
            ph_ = FD.history_many(sorted(set(prox.values())), "15m")
            proxies = {s: ph_[p] for s, p in prox.items() if p in ph_}
        stt["message"] = "Downloading daily candles…"
        dailies = FD.history_many([s for s in syms if s in hist], "1d")
        missing = [s for s in syms if s not in hist]

        def prog(k, n, msg):
            stt.update(done=k, total=n, message=msg)
        res = SB.run({s: hist[s] for s in syms if s in hist}, "15m", {"suggest": params["suggest"], "execute": params["execute"]},
                     {"capital": params["capital"], "risk_pct": params["risk_pct"], "cost_pct": params["cost_pct"], "slip_pct": params["slip_pct"]},
                     proxies, dailies, J.ist_now(), params["btst"], prog)
        if missing:
            res["notes"].append("No Yahoo data for: " + ", ".join(missing))
        box["result"] = res
        comp = _compact(res, params)
        try:
            jr.update_settings(bt_last=comp)
        except Exception:
            pass
        stt.update(state="done", message="Finished")
    except Exception as exc:
        stt.update(state="error", message=f"{type(exc).__name__}: {exc}"[:200])


def _bt_tiles(title: str, s: dict) -> None:
    eyebrow(title)
    if not s or not s.get("trades"):
        note(f"No trade in this group ({(s or {}).get('signals', 0)} signal(s)).")
        return
    pf = s.get("profit_factor")
    tiles([("Trades", f"{s['trades']}", f"{s.get('signals', 0)} signals · {s.get('skipped', 0)} skipped"),
           ("Win rate", f"{100 * s['win_rate']:.0f}%" if s.get("win_rate") is not None else "–", f"{s['wins']} won · {s['losses']} lost"),
           ("Profit factor", "no loss" if (pf is not None and pf == float("inf")) else f"{pf:.2f}" if pf is not None else "–", "won ÷ lost", "win" if (pf or 0) > 1 else "loss" if (pf is not None and pf < 1) else ""),
           ("Net P&L", money(s["net"]), f"after costs {money(-s.get('costs', 0))}", "win" if s["net"] > 0 else "loss" if s["net"] < 0 else ""),
           ("Expectancy", f"{s['expectancy_r']:+.2f}R" if s.get("expectancy_r") is not None else "–", "per trade"),
           ("Max drawdown", f"-₹{s['max_dd']:,.0f}" if s.get("max_dd") else "₹0", f"{s.get('max_dd_pct', 0):.1f}% of capital")])
    if s.get("small_sample"):
        note(f"Only {s['trades']} trade(s) - fewer than {SB.MIN_SAMPLE}. These numbers prove very little; treat them as a first look.", "warn")


def _rows_table(rows, label: str) -> None:
    if rows:
        df = pd.DataFrame(rows).rename(columns={"Group": label})
        for c in ("Win rate %", "Net P&L", "Profit factor", "Avg R"):
            if c in df:
                df[c] = df[c].map(lambda v: None if (v is None or (isinstance(v, float) and not math.isfinite(v))) else round(float(v), 2))
        html_table(df)


def render_backtest() -> None:
    box = bt_box()
    running = bt_running()
    stt = dict(box["status"])
    eyebrow("Back-test - the four-part strategy on past 15-minute candles")
    st.caption("Replays the SAME marks the live scanner uses, one closed candle at a time (no peeking ahead): 80+ marks as suggestions, 90+ marks as executions, "
               "and end-of-day BTST. Costs and slippage are deducted. Yahoo keeps only about 60 days of 15-minute candles, so samples are small.")
    with st.expander("What to test", expanded=not running and box["result"] is None and not (journal.get_settings().get("bt_last"))):
        opts = list(dict.fromkeys(["NIFTY 50", "BANK NIFTY"] + BT_DEFAULT + wl_list + FD.NIFTY50))
        syms = st.multiselect("Stocks / indices", opts, default=[s for s in BT_DEFAULT[:6] if s in opts], key="bt_syms", disabled=running)
        c1, c2 = st.columns(2)
        cost = c1.number_input("Round-trip cost (% of value)", min_value=0.0, max_value=1.0, value=0.06, step=0.01, key="bt_cost", disabled=running)
        slip = c2.number_input("Slippage per market fill (%)", min_value=0.0, max_value=0.5, value=0.02, step=0.01, key="bt_slip", disabled=running)
        btst = st.checkbox("Include end-of-day BTST", value=True, key="bt_btst", disabled=running)
        st.caption(f"Uses your marks: suggestion {SC._m(suggest_at)}, execution {SC._m(execute_at)}, capital ₹{capital:,.0f}, risk {risk_pct:g}% per trade. About 20 - 60 seconds per 10 symbols.")
    if st.button("▶ Run back-test", type="primary", key="bt_run", disabled=running or not syms):
        params = {"symbols": list(syms), "suggest": suggest_at, "execute": execute_at, "capital": capital, "risk_pct": risk_pct, "cost_pct": float(cost),
                  "slip_pct": float(slip), "btst": bool(btst)}
        box["status"].update(state="running", done=0, total=len(syms), message="Starting…")
        box["result"] = None
        th = threading.Thread(target=_bt_worker, args=(box, journal, params), name="marketlens-backtest", daemon=True)
        box["thread"] = th
        th.start()
        st.session_state["bt_was_running"] = True
        st.rerun()
    if running:
        tot = stt.get("total") or 0
        st.progress(min(1.0, stt.get("done", 0) / tot) if tot else 0.03)
        st.caption(f"{stt.get('message', '')}" + (f" ({stt.get('done', 0)}/{tot})" if tot else "") + " - you can look at other tabs; this keeps running.")
        return
    if st.session_state.pop("bt_was_running", False):
        st.rerun()
    if stt.get("state") == "error":
        note(f"The back-test failed: {stt.get('message')}", "warn")
    res = box["result"]
    saved = journal.get_settings().get("bt_last")
    data = res if res is not None else saved
    if not data:
        note("No back-test yet. Choose symbols and tap Run back-test.")
        return
    pr = (saved or {}).get("params") or {}
    if res is None and saved:
        st.caption(f"Showing the last saved run ({saved.get('finished', '')}) - {len(pr.get('symbols', []))} symbols, suggest {pr.get('suggest')}, execute {pr.get('execute')}.")
    elif saved:
        st.caption(f"Finished {saved.get('finished', '')} · {len(pr.get('symbols', []))} symbols.")
    _bt_tiles("80+ marks - suggestions (taken as trades for the test)", data.get("suggest"))
    _bt_tiles("90+ marks - executions", data.get("execute"))
    if (data.get("btst") or {}).get("signals") or (data.get("btst") or {}).get("trades"):
        _bt_tiles("End-of-day BTST", data.get("btst"))
    for key, label, title in (("per_symbol", "Symbol", "By symbol"), ("by_band", "Marks band", "By marks band"), ("by_side", "Side", "By side"),
                              ("by_session", "Time of day", "By time of day"), ("by_pattern", "Pattern", "By price-action pattern")):
        rows = data.get(key)
        if rows:
            st.markdown(f"**{title}**")
            _rows_table(rows, label)
    trades = data.get("trades")
    if res is not None:
        trades = _compact(res, pr).get("trades")
    if trades:
        with st.expander(f"Latest {len(trades)} test trades", expanded=False):
            html_table(pd.DataFrame(trades), max_rows=300)
            st.download_button("Download trades (CSV)", data=pd.DataFrame(trades).to_csv(index=False), file_name="market_lens_backtest.csv", mime="text/csv", key="bt_csv")
    for n in data.get("notes") or []:
        st.caption(n)
    with st.expander("How these numbers were made", expanded=False):
        for a in data.get("assumptions") or []:
            st.markdown("• " + a)
    note("How far to trust this: the marks are rule-based weights that were NOT tuned on this data, and the sample is a few weeks of free Yahoo candles. "
         "A good-looking test does not promise future profit, and fewer than ~30 trades proves little. Use it to see how the strategy behaves and how bad "
         "a bad patch can get - then paper-trade before real money.", "accent")


# --------------------------------------------------------------------------
# page
# --------------------------------------------------------------------------
def in_fragment(fn, every=None) -> None:
    """Run a tab inside a fragment so touching a chart or a button there does not redo the whole page."""
    if hasattr(st, "fragment"):
        (st.fragment(run_every=every)(fn) if every else st.fragment(fn))()
    else:
        fn()


_live = bool(live_mode and AD.session_open(J.ist_now()))
with _keyed_container("main_tabs"):                      # the key lets the stylesheet give every main tab its own colour
    tab_d, tab_t, tab_m, tab_w = st.tabs(["Dashboard", "Trades", "Market", "Watchlist"])
with tab_d:
    in_fragment(render_dashboard, 30 if _live else None)
    render_settings()
with tab_t:
    in_fragment(render_trades, 60 if _live else None)
with tab_m:
    in_fragment(render_market)
with tab_w:
    sub_a, sub_b = st.tabs(["Today's best", "Back-test"])
    with sub_a:
        in_fragment(render_watchlist)
    with sub_b:
        in_fragment(render_backtest, 3 if bt_running() else None)

md('<div class="ml-foot">Educational Purpose Only · Market Lens is not a SEBI-registered advisor · nothing here is financial or trading advice · '
   "Stock and F&amp;O trading involve high risk.</div>")

ML_DONE.append(5)        # end of part 5 - if this line is missing, the file was cut off while copying
