# Market Lens - Strategy tab (loaded by app.py between part 3 and part 4 - do not run on its own).
# The four-component strategy: candle volume + price-based volume + price action + dynamic S1/S2/R1/R2.
# The engines live in vp_engine.py, pa_engine.py, sr_engine.py, strategy.py and strategy_bt.py; this file is only the screen.
import importlib as _il

STRAT_FILES = ("vp_engine", "pa_engine", "sr_engine", "strategy", "strategy_bt")
STRAT_PROBLEM = ""                   # filled when an engine file is missing or cut off: the rest of the app keeps working
_mods = {}
for _m in STRAT_FILES:
    try:
        _mods[_m] = _il.import_module(_m)
        if not getattr(_mods[_m], "LOADED", False):
            STRAT_PROBLEM = f"{_m}.py looks cut off (its last line is missing). Copy the whole file again."
    except Exception as _exc:        # missing file, typing mistake or a file cut off while copying
        STRAT_PROBLEM = f"{_m}.py is missing or broken in the GitHub repository ({type(_exc).__name__}). Upload it next to app.py."
    if STRAT_PROBLEM:
        break
if not STRAT_PROBLEM:
    STR, SBT, VPE = _mods["strategy"], _mods["strategy_bt"], _mods["vp_engine"]

STRAT_PROXY = {"NIFTY 50": "NIFTYBEES", "BANK NIFTY": "BANKBEES"}       # index volume stand-ins (clearly labelled PROXY)
STRAT_TFS = ["15m", "5m", "1h"]
_STATUS_WORD = {True: "Confirms", False: "Disagrees", None: "Not checked"}
_STATUS_CLS = {True: "ml-pass", False: "ml-fail", None: "ml-warn"}
_SIG_CLASS = {"BUY": "buy", "SELL": "sell", "EXIT": "avoid", "HOLD": "", "WAIT": "closed"}


def strat_params() -> dict:
    """Settings from the 'Strategy settings' box (kept for this visit only; the defaults are the tested ones)."""
    ss = st.session_state
    return {"sustain_bars": int(ss.get("stg_sustain", 2)), "vol_confirm": float(ss.get("stg_vol", 1.3)),
            "break_atr": float(ss.get("stg_buf", 0.2)), "rr_min": float(ss.get("stg_rr", 1.5)),
            "first_entry": str(ss.get("stg_first", "09:45")), "last_entry": str(ss.get("stg_last", "14:45")),
            "require_volume": not bool(ss.get("stg_nov", False))}


def strat_data(sym: str, tf: str, now):
    """Closed candles for the symbol (+ a labelled index-ETF volume PROXY for Nifty / Bank Nifty, which have no volume)."""
    raw = fetch(sym, tf)
    if raw is None or len(raw) == 0:
        return None, ""
    df = AD.drop_forming(raw, tf, now)
    src = ""
    if df is not None and len(df) and not VPE.has_volume(df) and sym in STRAT_PROXY:
        try:
            px = fetch(STRAT_PROXY[sym], tf)
            px = AD.drop_forming(px, tf, now) if (px is not None and len(px)) else None
        except Exception:
            px = None
        if px is not None and len(px):
            df2, share = VPE.attach_proxy_volume(df, px)
            if share >= 0.5:
                df, src = df2, f"PROXY - the volume of {STRAT_PROXY[sym]} (an index ETF) is used; it is not the index's own volume"
    return df, src


def _levels_table(res: dict, price: float, atr: float) -> None:
    rows = []
    for nm in ("R2", "R1", "S1", "S2"):
        z = res["levels"].get(nm)
        if not z:
            continue
        sh = z.get("share_est")
        who = "buyers" if z["role"] == "support" else "sellers"
        rows.append({"Level": nm, "Line": inr(z["mid"]), "Zone": f"{inr(z['lo'])} - {inr(z['hi'])}",
                     "Distance": f"{abs(z['mid'] - price) / atr:.1f} ATR" if atr else "-",
                     "Evidence": f"{z['score']:.0f}/100", "Tested": f"{z['reactions']}x",
                     "Est. share": (f"{who} {100 * sh:.0f}% (estimate)" if sh is not None else "no volume"),
                     "Based on": z.get("share_basis", ""), "Built from": z.get("sources", "")})
    if rows:
        html_table(pd.DataFrame(rows))
    else:
        note("No support or resistance has enough evidence right now, so none is drawn (nothing is invented).")


def _signal_card(d: dict, sym: str, tf: str, src: str) -> None:
    sig = d["signal"]
    cls = _SIG_CLASS.get(sig, "")
    conf = (" · confirmed by " + ", ".join(d["confirmed_by"])) if d["confirmed_by"] else ""
    when = d["signal_time"].strftime("%d %b %H:%M")
    md(f'<div class="ml-banner {cls}"><div class="ml-side">{esc(sig)}</div>'
       f'<div class="ml-sub">{esc(d["headline"])}</div>'
       f'<div class="ml-sub" style="font-size:.85rem;opacity:.85">{esc(sym)} · {esc(tf)} · price {esc(inr(d["price"]))} · '
       f'decided at the close of the candle ending {esc(when)} IST{esc(conf)}</div></div>')
    if d["entry"] is not None:
        t1 = d["targets"][0] if d["targets"] else None
        t2 = d["targets"][1] if len(d["targets"]) > 1 else None
        tiles([("Entry", inr(d["entry"]), "near this price", ""), ("Stop-loss", inr(d["stop"]), "candle close beyond it", ""),
               ("Target 1", inr(t1) if t1 else "-", f"{d['rr']:.1f}x the risk" if d["rr"] else "", ""),
               ("Target 2", inr(t2) if t2 else "-", "", ""),
               ("Level", d["level"]["name"] if d["level"] else "-", "", "")], accent_first=True)
        if sig in ("BUY", "SELL") and has_fno(sym) and t1 and t2:
            try:
                f = AD.fno_plan(sym, "long" if sig == "BUY" else "short", d["entry"], d["stop"], t1, t2, tf,
                                float(capital), float(risk_pct))
                md(f'<div class="ml-fno">{esc(f["headline"])} <span>· strike by rule ({esc(f["strike_kind"])}); the expiry and '
                   f'the lot size are NOT decided here - choose them in your broker</span></div>')
                st.caption("Exit by the index / stock levels above, not by the option premium. Option premium, open interest and "
                           "bid / ask are not available in the free data.")
            except Exception:
                pass
    elif sig in ("HOLD", "EXIT") and (d["stop"] is not None or d["targets"]):
        items = []
        if d["stop"] is not None:
            items.append(("Protective stop", inr(d["stop"]), "", ""))
        if d["targets"]:
            items.append(("Next target", inr(d["targets"][0]), "", ""))
        tiles(items)
    if d["why"]:
        st.markdown("**Why**")
        st.markdown("\n".join(f"- {w}" for w in d["why"]))
    comps = d["components"]
    if comps:
        rows = "".join(f'<tr><td>{esc(c["name"])}</td><td class="{_STATUS_CLS[c["status"]]}">{_STATUS_WORD[c["status"]]}</td>'
                       f'<td>{esc(c["text"])}</td></tr>' for c in comps)
        md(f'<div class="ml-scroll"><table class="ml-table"><thead><tr><th>Component</th><th>Check</th><th>What it shows</th></tr></thead>'
           f"<tbody>{rows}</tbody></table></div>")
    if d["blocked"] and sig == "WAIT":
        st.markdown("**Why it is WAIT**\n" + "\n".join(f"- {b}" for b in d["blocked"]))
    if d["entry_condition"]:
        st.markdown(f"**Entry condition:** {d['entry_condition']}")
    if d["invalidation"]:
        st.markdown("**What cancels it**\n" + "\n".join(f"- {x}" for x in d["invalidation"]))
    if src:
        note(src, "warn")
    for tg in d["tags"]:
        if tg == "price-only: weaker evidence":
            note("This signal was allowed without volume data (your setting): the evidence is weaker.", "warn")


def _chart(res: dict, d: dict, dfc: pd.DataFrame, sym: str, tf: str) -> None:
    price, atr = d["price"], d["atr"]
    lines = []
    for nm in ("S1", "S2", "R1", "R2"):
        z = res["levels"].get(nm)
        if z and atr and abs(z["mid"] - price) <= 8 * atr:
            lines.append((nm, float(z["mid"]), CHART_UP if nm.startswith("S") else CHART_DOWN, "#FFFFFF", "dash"))
    if d["signal"] in ("BUY", "SELL") and d["entry"] is not None and len(d["targets"]) > 1:
        lines += plan_lines(d["entry"], d["stop"], d["targets"][0], d["targets"][1], "long" if d["signal"] == "BUY" else "short")
        lines = [ln for ln in lines if abs(ln[1] - price) <= 10 * atr or ln[0] in ("ENTRY", "STOP-LOSS", "TARGET 1")]
    chart_block("strat", dfc, tf, lines, None, sym)
    st.caption("Only the active S1 / S2 (green dashes) and R1 / R2 (red dashes) are drawn. Earlier levels are never drawn here; "
               "they are kept in the research log below.")


def _research(res: dict) -> None:
    ev = [e for e in res["events"] if e["kind"] in ("init", "update", "fill", "retired", "false break")]
    if not ev:
        st.caption("No level changes recorded yet.")
        return
    rows = []
    for e in reversed(ev[-25:]):
        rows.append({"Time": f"{e['time']:%d %b %H:%M}", "What": e["kind"], "Why": e["reason"],
                     "Levels after": ", ".join(f"{x['name']} {x['mid']:.2f}" for x in e["new"]) if e["new"] else "unchanged"})
    html_table(pd.DataFrame(rows), 25)
    st.caption("Old levels live only in this log (and in the back-test). 'false break' and 'retired' explain why a level was "
               "kept or dropped.")


def _detail(res: dict) -> None:
    rec = res["recent"]
    rows = []
    for ts, r in rec.iloc[::-1].iterrows():
        rows.append({"Candle": f"{ts:%d %b %H:%M}", "Close": inr(r["c"]), "Volume": f"{r['v']:,.0f}" if r["v"] else "-",
                     "Rel. volume": (f"{r['rvol']:.1f}x" if pd.notna(r["rvol"]) else "-"),
                     "Est. buy share": (f"{100 * r['buy_frac']:.0f}%" if res["ctx"]["vol_ok"] else "-"), "Read": r["read"]})
    html_table(pd.DataFrame(rows), 6)
    st.caption("Relative volume = volume ÷ the average of the same time of day on earlier sessions. 'Est.' means ESTIMATE: "
               "Yahoo gives only the total volume of each candle, so who was buying and who was selling is a statistical guess "
               "(from the candle's move and where it closed). Every trade has both a buyer and a seller - this is not real order flow.")
    pf = res["profile"]
    if pf and pf.get("ok"):
        tiles([("Most-traded price (POC)", inr(pf["poc"]), "volume profile peak", ""),
               ("Value area", f"{inr(pf['val'])} - {inr(pf['vah'])}", "70% of the volume", ""),
               ("Candles in profile", f"{pf['bars']}", "last 12 sessions" if pf["vol_ok"] else "time-at-price (no volume)", "")])
        nodes = []
        for z in VPE.profile_summary(pf):
            sh = z["buy_share_est"]
            nodes.append({"High-volume zone": f"{inr(z['lo'])} - {inr(z['hi'])}", "Busy-ness": f"{z['density']:.1f}x",
                          "Est. buy / sell": (f"{100 * sh:.0f}% / {100 * (1 - sh):.0f}%" if sh is not None else "-")})
        if nodes:
            html_table(pd.DataFrame(nodes), 10)
        if pf["lvn"]:
            st.caption("Thin-volume prices (price tends to move fast through them): " + ", ".join(inr(x) for x in pf["lvn"][:6]))


def _bt_view(R: dict) -> None:
    S = R["summary"]
    pf = S["profit_factor"]
    pf_txt = "no loss" if (pf is not None and math.isinf(pf)) else (f"{pf:.2f}" if pf is not None else "-")
    wr = f"{100 * S['win_rate']:.0f}%" if S["win_rate"] is not None else "-"
    tiles([("Signals", f"{S['signals']}", f"{S['trades']} traded · {S['skipped']} skipped", ""),
           ("Win rate", wr, f"{S['wins']} won · {S['losses']} lost · {S['flat']} flat", ""),
           ("Profit factor", pf_txt, "money won ÷ money lost", "win" if (pf and pf > 1) else "loss" if (pf is not None and pf < 1) else ""),
           ("Net profit / loss", money(S["net"]), f"after costs of ₹{S['costs']:,.0f}", "win" if S["net"] > 0 else "loss" if S["net"] < 0 else ""),
           ("Average win / loss", f"{money(S['avg_win'])} / {money(S['avg_loss'])}" if (S["avg_win"] is not None and S["avg_loss"] is not None) else "-",
            f"win is {S['rr_realized']:.2f}x the loss" if S["rr_realized"] else ""),
           ("Max drawdown", f"-₹{S['max_dd']:,.0f}", f"{S['max_dd_pct']:.1f}% of capital", "loss" if S["max_dd"] else ""),
           ("Reward : risk", f"{S['planned_rr']:.1f} planned" if S["planned_rr"] else "-",
            f"{S['rr_realized']:.1f} realised" if S["rr_realized"] else ""),
           ("Expectancy", f"{S['expectancy_r']:+.2f}R" if S["expectancy_r"] is not None else "-", "average result per trade")])
    if S["trades"] == 0:
        note("No signal was produced and traded in this period. That is a valid result: the strategy waits when evidence is incomplete.")
    elif S["small_sample"]:
        note(f"Only {S['trades']} trade(s). Win rate and profit factor are NOT reliable below about {SBT.MIN_SAMPLE} trades, and one "
             "short period can be luck either way. Do not claim an edge from this.", "warn")
    for n_ in R["notes"]:
        note(n_, "warn")
    if S["trades"]:
        order = sorted(R["trades"], key=lambda t: t["exit_time"])
        cum, tot = [], 0.0
        for t in order:
            tot += t["net"]
            cum.append(tot)
        equity_chart({"curve": cum}, "stbt")
        st.markdown("**Performance by market condition** (condition measured from candles up to the signal only)")
        for title, key in (("Trend", "by_trend"), ("Volatility", "by_volatility"), ("Time of day", "by_session"),
                           ("With / against the trend", "by_alignment"), ("Buy / sell", "by_side"), ("Level used", "by_level")):
            rows = R[key]
            if rows:
                st.caption(title)
                html_table(pd.DataFrame([{**r, "Profit factor": ("no loss" if (r["Profit factor"] is not None and math.isinf(r["Profit factor"]))
                                                                 else r["Profit factor"])} for r in rows]))
        st.markdown("**Exits**: " + ", ".join(f"{k} {v}" for k, v in S["exit_reasons"].items()))
        df_t = pd.DataFrame([{"Symbol": t["symbol"], "Side": t["signal"], "Level": t["level"], "Signal": f"{t['signal_time']:%d %b %H:%M}",
                              "Entry": round(t["entry"], 2), "Stop": round(t["stop"], 2), "T1": round(t["t1"], 2), "T2": round(t["t2"], 2),
                              "Exit": f"{t['exit_time']:%d %b %H:%M}", "How it ended": t["exits"], "Net P&L": round(t["net"], 2),
                              "R": round(t["r"], 2), "Trend": t["trend"], "Volatility": t["volatility"]} for t in R["trades"]])
        with st.expander(f"All {len(df_t)} trades"):
            html_table(df_t, 200)
        st.download_button("Download the trades (CSV)", data=df_t.to_csv(index=False), file_name="strategy_backtest_trades.csv",
                           mime="text/csv", key="stg_dl")
    if R["per_symbol"]:
        with st.expander("By symbol"):
            html_table(pd.DataFrame(R["per_symbol"]))
    with st.expander("Exactly what this back-test assumes"):
        st.markdown("\n".join(f"- {a}" for a in R["assumptions"]))


def _backtest_panel(tf: str) -> None:
    opts = symbol_options()
    syms = st.multiselect("Symbols to replay", opts, default=["NIFTY 50", "BANK NIFTY"], key="stg_bt_syms", max_selections=12)
    c1, c2, c3 = st.columns(3)
    cost = c1.number_input("Costs per round trip (%)", min_value=0.0, max_value=1.0, value=0.06, step=0.01, key="stg_cost",
                           help="Brokerage + taxes as a % of the entry value. An assumption - not your broker's real charges.")
    slip = c2.number_input("Slippage per fill (%)", min_value=0.0, max_value=0.5, value=0.02, step=0.01, key="stg_slip")
    exit_sig = c3.checkbox("Exit on the strategy's EXIT signal", value=True, key="stg_exitsig")
    if st.button(f"Run the back-test ({tf}, about the last 60 days)", type="primary", key="stg_bt_run", disabled=not syms):
        bar = st.progress(0.0, text="Downloading candles from Yahoo…")
        try:
            hist = FD.history_many(list(syms), tf)
            proxies = {}
            for s in syms:
                if s in STRAT_PROXY:
                    proxies[s] = FD.history_long(STRAT_PROXY[s], tf)
            bt = {"capital": float(capital), "risk_pct": float(risk_pct), "cost_pct": float(cost), "slip_pct": float(slip),
                  "exit_on_signal": bool(exit_sig)}

            def prog(k, n, msg):
                bar.progress(min(1.0, (k + 1) / max(1, n)), text=msg)
            R = SBT.run({s: d for s, d in hist.items() if len(d)}, tf, strat_params(), bt, proxies=proxies, now=J.ist_now(),
                        volume_alias=STRAT_PROXY, progress=prog)
            R["missing"] = [s for s in syms if s not in hist or len(hist[s]) == 0]
            st.session_state["stg_bt_result"] = R
        except Exception as exc:
            st.session_state["stg_bt_result"] = None
            note(f"The back-test could not finish: {exc}", "warn")
        bar.empty()
    R = st.session_state.get("stg_bt_result")
    if R:
        if R.get("missing"):
            note("No candles from Yahoo for: " + ", ".join(R["missing"]), "warn")
        _bt_view(R)
    else:
        st.caption("Replays the strategy candle by candle over the past candles (nothing from the future is used), then shows the "
                   "win rate, profit factor, net profit / loss, average win and loss, maximum drawdown, reward : risk and results by market condition.")


def _how_it_works() -> None:
    st.markdown(
        "**The four components - all four must agree before BUY or SELL**\n"
        "1. *Candle volume*: every closed candle is read with its open, high, low, close, volume, body, wicks and relative volume "
        "(compared with the same time of day on earlier sessions). Colour alone never decides anything - where the candle closed, its wicks "
        "and its volume are read together.\n"
        "2. *Price volume*: the volume of the last 12 sessions is spread over the prices where it traded (a volume profile) to find busy and "
        "thin price areas and the estimated buyer / seller share at each level.\n"
        "3. *Price action*: a reversal needs a trigger candle at the level (hammer, engulfing, strong candle, or a failed break) AND a later "
        "candle closing beyond its high / low. One candle is never a signal.\n"
        "4. *Dynamic support / resistance*: S1 and S2 are the nearest valid supports below price, R1 and R2 the nearest valid resistances above. "
        "A support needs evidence of buyers AT that zone; a resistance needs evidence of sellers.\n\n"
        "**When the levels change** - only after a significant break that passes ALL of: a close beyond the zone, volume confirmation, price "
        "sustaining beyond it, a new volume distribution, and supporting price action. A failed break changes nothing. A broken resistance is "
        "never turned into a support by itself: price must come back, and buyers must defend it. If fewer than four levels are valid, fewer are drawn.\n\n"
        "**Outputs** - BUY, SELL, HOLD, EXIT, WAIT. At resistance a confirmed bearish reversal means EXIT (if you are long) or SELL; a break that "
        "holds with buying means HOLD, never a premature sell. At support it is the mirror. Choose what you hold in the box above so HOLD / EXIT make sense.\n\n"
        "**What is real and what is estimated** - open, high, low, close, volume, relative volume, candle shape and the levels' tests are measured. "
        "Buyer / seller dominance is an ESTIMATE from candle data (every trade has both a buyer and a seller; Yahoo has no bid / ask or "
        "trade-by-trade data), so real delta, cumulative delta and order flow are not shown. Nifty and Bank Nifty have no volume on Yahoo: an "
        "index-ETF volume PROXY is used when it can be downloaded, and it is labelled.\n\n"
        "**Limits** - Yahoo data is free and can be delayed; the tab uses closed candles only and does not give a 2-3 minute early warning (that "
        "needs live data and an always-on server). Option premium, open interest, expiry and lot size are not available - choose them in your "
        "broker. The strategy is NEW and unproven on real markets: run the back-test and paper-trade first. Educational use only.")


def render_strategy() -> None:
    st.markdown("**Strategy** - volume + price action + support / resistance, all four must agree")
    if STRAT_PROBLEM:
        note("The Strategy tab cannot start: " + STRAT_PROBLEM + " All files needed: " + ", ".join(f + ".py" for f in STRAT_FILES) +
             ". The other tabs work normally.", "warn")
        return
    note("This is a separate rule set. It does not change the Trade tab. It has not been proven on real markets: run the back-test below and "
         "paper-trade before using real money.")
    c1, c2, c3 = st.columns([2, 2, 1])
    choice = c1.selectbox("Symbol", symbol_options(), index=0, key="stg_sym")
    custom = c2.text_input("Or type any NSE symbol", value="", placeholder="e.g. RELIANCE", key="stg_custom")
    tf = c3.selectbox("Timeframe", STRAT_TFS, index=0, key="stg_tf")
    sym = custom.strip().upper() or choice
    hold = st.radio("What do you hold in this symbol right now?", ["Nothing", "Long (bought)", "Short (sold)"], horizontal=True,
                    key="stg_hold", help="Market Lens cannot see your orders. This only decides whether the answer reads BUY / SELL, HOLD or EXIT.")
    position = {"Nothing": "none", "Long (bought)": "long", "Short (sold)": "short"}[hold]
    now = J.ist_now()
    with st.spinner(f"Loading {sym}…"):
        dfc, src = strat_data(sym, tf, now)
    if dfc is None or len(dfc) == 0:
        note(f"No {tf} candles received for {sym}. Check the symbol (NSE code such as RELIANCE) - Yahoo may be busy.", "warn")
        _backtest_panel(tf)
        return
    try:
        res = STR.evaluate(dfc, tf, strat_params(), position, None, src)
    except Exception as exc:
        note(f"The strategy could not run on this data: {exc}", "warn")
        return
    if not res["ok"] or res["decision"] is None:
        note("Not enough candles yet for the strategy: " + (res.get("why") or "need more sessions") +
             ". 15-minute candles from Yahoo cover about 20 trading days; the first 5 sessions are used to build the first levels.", "warn")
        _backtest_panel(tf)
        return
    d = res["decision"]
    last_end = d["signal_time"]
    age = (now - last_end).total_seconds() / 60.0
    if AD.session_open(now) and age > 25:
        extra = (f" This {d['signal']} was decided {age:.0f} minutes ago: treat it as expired unless price is still near the entry." if d["signal"] in ("BUY", "SELL") else "")
        note(f"The latest closed candle ended {age:.0f} minutes ago - Yahoo may be delayed. Check the live price in your broker before acting.{extra}", "warn")
    elif not AD.session_open(now):
        st.caption(f"Market closed - this is the state at the last closed candle ({last_end:%d %b %H:%M}).")
    _signal_card(d, sym, tf, src)
    _chart(res, d, dfc, sym, tf)
    st.markdown("**Active levels**")
    _levels_table(res, d["price"], d["atr"])
    with st.expander("Level changes (research log)"):
        _research(res)
    with st.expander("Candle volume and volume by price"):
        _detail(res)
    with st.expander("Strategy settings (advanced)"):
        s1, s2, s3 = st.columns(3)
        s1.number_input("Closes to sustain a break", min_value=1, max_value=5, value=2, step=1, key="stg_sustain")
        s2.number_input("Volume to confirm a break (x normal)", min_value=1.0, max_value=3.0, value=1.3, step=0.1, key="stg_vol")
        s3.number_input("Break buffer (ATR)", min_value=0.05, max_value=1.0, value=0.2, step=0.05, key="stg_buf")
        s4, s5, s6 = st.columns(3)
        s4.number_input("Minimum reward : risk", min_value=1.0, max_value=4.0, value=1.5, step=0.1, key="stg_rr")
        s5.selectbox("No new trade before", ["09:30", "09:45", "10:00", "10:15", "10:30"], index=1, key="stg_first")
        s6.selectbox("No new trade after", ["13:30", "14:00", "14:30", "14:45", "15:00"], index=3, key="stg_last")
        st.checkbox("Allow signals when there is no volume data (weaker evidence)", value=False, key="stg_nov")
        st.caption("The defaults are the tested ones. Changing them and re-testing until the numbers look good only fools you.")
    with st.expander("Back-test this strategy"):
        _backtest_panel(tf)
    with st.expander("How this tab works, and what is estimated"):
        _how_it_works()


ML_DONE.append(4)        # end of the Strategy tab file - if this line is missing, the file was cut off while copying
