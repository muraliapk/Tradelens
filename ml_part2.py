# Market Lens - part 2 of 5 (continues ml_part1.py). Loaded by app.py - do not run on its own.
# --------------------------------------------------------------------------
# settings (kept on GitHub through the journal, so they survive restarts)
# --------------------------------------------------------------------------
inject_css()
disclaimer_gate()
journal, scanner, STORE = get_services()
SET = journal.get_settings()


def _sv(name, default):
    v = SET.get(name, default)
    return default if v is None else v


def _ss(key, name, default):
    """The widget's value if the page already has one, otherwise what was saved last time."""
    v = st.session_state.get(key)
    return _sv(name, default) if v is None else v


def save_settings() -> None:
    ss = st.session_state
    try:
        get_services()[0].update_settings(
            capital=float(ss.get("s_capital", 100000)), risk_pct=float(ss.get("s_risk", 1.0)),
            suggest_at=float(ss.get("s_suggest", SC.DEFAULTS["suggest"])), execute_at=float(ss.get("s_execute", SC.DEFAULTS["execute"])),
            live_mode=bool(ss.get("s_live", True)), scan_on=bool(ss.get("s_scan", True)), scan_tfs=list(ss.get("s_tfs") or ["15m"]),
            scan_scope=str(ss.get("s_scope", "both")), btst_on=bool(ss.get("s_btst", True)),
            first_entry=str(ss.get("s_first", SC.DEFAULTS["first_entry"])),
            chain_required=bool(ss.get("s_chain_req", True)), chain_max_age=float(ss.get("s_chain_age", CH.DEFAULTS["chain_max_age"])))
    except Exception:
        pass


capital = float(_ss("s_capital", "capital", 100000))
risk_pct = float(_ss("s_risk", "risk_pct", 1.0))
suggest_at = float(_ss("s_suggest", "suggest_at", SC.DEFAULTS["suggest"]))
execute_at = max(suggest_at, float(_ss("s_execute", "execute_at", SC.DEFAULTS["execute"])))
live_mode = bool(_ss("s_live", "live_mode", True))
scan_on = bool(_ss("s_scan", "scan_on", True))
scan_tfs = [t for t in (_ss("s_tfs", "scan_tfs", ["15m"]) or ["15m"]) if t in SC.INTRADAY] or ["15m"]
scan_scope = str(_ss("s_scope", "scan_scope", "both"))
btst_on = bool(_ss("s_btst", "btst_on", True))
first_entry = str(_ss("s_first", "first_entry", SC.DEFAULTS["first_entry"]))
chain_required = bool(_ss("s_chain_req", "chain_required", True))
chain_max_age = float(_ss("s_chain_age", "chain_max_age", CH.DEFAULTS["chain_max_age"]))
SP = {"suggest": suggest_at, "execute": execute_at, "first_entry": first_entry}      # the strategy settings used everywhere

def chain_params(sym: str, tf: str, frames: dict, now) -> dict:
    """NIFTY 50 / BANK NIFTY only: the latest uploaded option-chain file for this index ({} for every other symbol)."""
    if CH.slot_for(sym) is None:
        return {}
    try:
        spot = float(frames[tf]["Close"].iloc[-1])
    except Exception:
        spot = None
    return CH.params_for(sym, journal.get_settings(), now, spot, chain_required, chain_max_age)


wl_list = journal.get_watchlist() or []
universe = FD.scan_universe(scan_scope, wl_list)
scanner.configure(enabled=bool(scan_on), symbols=universe, tfs=scan_tfs, capital=capital, risk_pct=risk_pct, suggest_at=suggest_at,
                  execute_at=execute_at, first_entry=first_entry, btst_on=bool(btst_on), btst_max=0,
                  chain_required=bool(chain_required), chain_max_age=float(chain_max_age))
journal.set_limits()                                     # no limits of any kind: whatever meets the strategy is suggested
scanner.start()


# --------------------------------------------------------------------------
# data safety: storage, backup, erase
# --------------------------------------------------------------------------
def _erase_body() -> None:
    recs = journal.all()
    done = sum(1 for r in recs if r.get("state") == "CLOSED" and r.get("fill_price") is not None)
    st.markdown(f"This will **permanently erase your journal**: {len(recs)} recorded suggestion(s) / call(s), {done} finished trade(s) and "
                "their profit / loss history. It cannot be undone.")
    st.caption("Tip: close this box and download the journal backup first if you may want the data later.")
    c1, c2 = st.columns(2)
    if c1.button("Yes, erase everything", type="primary", key="erase_yes"):
        journal.clear()
        st.session_state["flash"] = "Erased."
        st.rerun()
    if c2.button("No, keep it", key="erase_no"):
        st.rerun()


def ask_erase() -> None:
    if hasattr(st, "dialog"):
        st.dialog("Erase all data?")(_erase_body)()
    else:
        st.session_state["erase_open"] = True


def storage_panel() -> None:
    stg = journal.storage_status()
    if stg["persistent"] and not stg["push_error"] and not stg["sync_error"]:
        saved = f" Last saved {hm(stg['last_ok'])}." if stg.get("last_ok") else ""
        note(f"Your suggestions, trades, watchlist and settings are saved permanently on {stg['where']} - a restart or a new deployment "
             f"will not erase them.{saved}", "good")
    elif stg["persistent"]:
        note(f"GitHub saving has a problem: {stg['push_error'] or stg['sync_error']} Everything is still kept on this server and will "
             "be sent again when it works.", "warn")
    else:
        note("Data is NOT permanent yet: it lives only on this free server and is lost when the app restarts. Do the 2-minute setup "
             "below to save it on your own GitHub.", "warn")
        st.markdown(
            "1. GitHub app/website → **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**. "
            "Repository access: *Only select repositories* → your Market Lens repo. Permissions → **Contents: Read and write**. Copy the token.\n"
            "2. Streamlit Cloud → your app → **⋮ → Settings → Secrets** and paste:\n"
            "```\nGITHUB_TOKEN = \"paste-the-token\"\nGITHUB_REPO = \"your-username/your-repo\"\n```\n"
            "3. Save, then **Reboot app**. Everything is then written to a separate branch called `data` in that repository.")
    hb = journal.job_heartbeat
    if journal.job_alive():
        st.caption(f"Background job (GitHub Actions) last ran at {hm(hb)} - suggestions are found even when this page is closed.")
    elif hb:
        st.caption(f"Background job last ran {hm(hb)} on {J._ts(hb):%d %b}. GitHub can delay it by a few minutes.")
    else:
        st.caption("Background job has not run yet - it needs the workflow file in the repository (see How it works).")
    if STORE.get("token") and not STORE.get("repo"):
        st.caption("GITHUB_TOKEN is set but GITHUB_REPO is missing in Secrets.")


def backup_panel() -> None:
    storage_panel()
    st.markdown("**Journal backup**")
    st.download_button("Download journal backup", data=journal.export_text(), file_name="market_lens_journal.json",
                       mime="application/json", key="dl_backup")
    up = st.file_uploader("Restore from a backup file", type=["json"], key="restore_file")
    if up is not None and st.button("Restore from this file", key="restore_btn"):
        try:
            st.success(f"Restored {journal.import_text(up.getvalue().decode('utf-8'))} record(s).")
        except Exception as exc:
            st.error(f"That file could not be read: {exc}")
    if st.button("Erase journal…", key="wipe_btn"):
        ask_erase()
    if st.session_state.get("erase_open"):                # only very old Streamlit (no popups)
        if st.checkbox("Yes, erase everything", key="wipe_chk") and st.button("Erase now", key="wipe_now"):
            journal.clear()
            st.session_state["erase_open"] = False
            st.rerun()
    if journal.load_error:
        st.caption(journal.load_error)


# --------------------------------------------------------------------------
# brand header + status strip
# --------------------------------------------------------------------------
md('<div class="ml-brand"><svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#8B5CF6" stroke-width="2.4" '
   'stroke-linecap="round"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5 21 21"/>'
   '<path d="M7.5 12.5l2-2.2 1.6 1.5 2.4-3" stroke="#E8DCC4" stroke-width="1.8"/></svg>'
   '<span class="ml-name">Market <b>Lens</b></span></div><div class="ml-tag">See the trade, not the chart.</div>')
_flash = st.session_state.pop("flash", None)
if _flash:
    st.success(_flash)
_now0 = J.ist_now()
_open = AD.session_open(_now0)
_sc = scanner.status
_by_job = journal.job_alive()
_saved_ok = bool(journal.storage_status()["persistent"] and not journal.storage_status()["push_error"])
_scan_txt = "background job" if (_by_job and scan_on) else "running" if (scanner.alive() and scan_on) else "off"
md(f'<div class="ml-status"><span class="ml-dot {"on" if _open else ""}"></span><b>{"Market open" if _open else "Market closed"}</b>'
   f' · IST {esc(f"{_now0:%a %d %b %H:%M}")} · Scanner <b>{_scan_txt}</b>'
   + (f' (last {esc(hm(_sc["last_scan"]))})' if (_sc.get("last_scan") is not None and not _by_job) else "")
   + (' · <b>Saved</b>' if _saved_ok else ' · <b>Not permanent</b>')
   + f' · Suggest at {SC._m(suggest_at)} · Execute at {SC._m(execute_at)} marks · Yahoo data can lag ~15 min</div>')


def symbol_options() -> list:
    base = ["NIFTY 50", "BANK NIFTY"] + [s for s in wl_list if s not in ("NIFTY 50", "BANK NIFTY")]
    return base + [s for s in FD.NIFTY50 if s not in base]


def _is_index(sym: str) -> bool:
    return sym.upper() in INDEX_MAP or sym.startswith("^")


def has_fno(sym: str) -> bool:
    return _is_index(sym) or sym.upper() in NIFTY50


# --------------------------------------------------------------------------
# reading a symbol: candles, today's lines, the four-part marks (and recording what the strategy produces)
# --------------------------------------------------------------------------
def _safe_fetch(sym: str, tf: str) -> pd.DataFrame:
    try:
        return fetch(sym, tf)
    except Exception:
        return pd.DataFrame()


def get_frames(sym: str, tf: str) -> dict:
    need = {tf, "1d"}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {k: pool.submit(_safe_fetch, sym, k) for k in need}
        frames = {k: f.result() for k, f in futs.items()}
    px = SC.PROXY.get(sym.upper())
    if px and tf in SC.INTRADAY:
        frames["_proxy"] = _safe_fetch(px, tf)
    return frames


def day_sr_for(sym: str, frames: dict, tf: str, now: pd.Timestamp):
    """Today's 2 supports + 2 resistances from the open price (weekend / evening: the last session)."""
    raw = frames.get(tf)
    if tf not in SC.INTRADAY or raw is None or len(raw) == 0:
        return None
    try:
        has_today = bool((raw.index.normalize() == now.normalize()).any())
        past = now.weekday() >= 5 or (now.hour * 60 + now.minute) > 15 * 60 + 30
        full, _src = SC._frame_with_volume(raw, frames.get("_proxy"), sym)
        return DL.day_sr(full, tf, frames.get("1d"), None if (past and not has_today) else now, _is_index(sym))
    except Exception as exc:
        return {"ok": False, "why": f"Today's lines are unavailable right now ({exc}).", "sets": [], "events": [], "active": None}


def day_change(raw: pd.DataFrame, daily):
    """(last price, change, change %) against the previous close."""
    ltp = float(raw["Close"].iloc[-1])
    prev = None
    if daily is not None and len(daily) > 1:
        same = pd.Timestamp(daily.index[-1]).normalize() == pd.Timestamp(raw.index[-1]).normalize()
        prev = float(daily["Close"].iloc[-2] if same else daily["Close"].iloc[-1])
    if not prev:
        return ltp, None, None
    return ltp, ltp - prev, (ltp / prev - 1.0) * 100.0


def trend_label(raw: pd.DataFrame, n: int = 26):
    """(word, css) - a plain reading: how straight the last ~6 hours of 15-minute closes went, and EMA20 against EMA50."""
    try:
        c = raw["Close"].astype(float)
        if len(c) < 60:
            return "No reading", "flat"
        e20, e50 = float(c.ewm(span=20, adjust=False).mean().iloc[-1]), float(c.ewm(span=50, adjust=False).mean().iloc[-1])
        w = c.iloc[-n:]
        path = float(w.diff().abs().sum())
        er = abs(float(w.iloc[-1] - w.iloc[0])) / path if path > 0 else 0.0
        up = float(w.iloc[-1]) > float(w.iloc[0])
        if er >= 0.30 and up and e20 > e50:
            return "Uptrend", "up"
        if er >= 0.30 and (not up) and e20 < e50:
            return "Downtrend", "dn"
        return "Sideways", "flat"
    except Exception:
        return "No reading", "flat"


def build_view(sym: str, tf: str, now: pd.Timestamp) -> dict:
    """A running call is followed (levels locked). Otherwise the four-part marks are read; 80+ is recorded as a suggestion and
    90+ as an executed call - exactly what the scanner does."""
    out = {"sym": sym, "tf": tf, "rec": None, "res": None, "frames": {}, "last": None, "sug": None, "dlv": None}
    frames = get_frames(sym, tf)
    out["frames"] = frames
    rec = journal.open_for(sym)
    if rec is not None:
        bars = frames.get(rec["tf"])
        if bars is None or len(bars) == 0:
            bars = _safe_fetch(sym, rec["tf"])
            frames[rec["tf"]] = bars
        J.track(rec, bars, now)
        journal.update(rec)
        if rec["state"] in J.OPEN_STATES:
            out["rec"] = rec
            out["dlv"] = day_sr_for(sym, frames, rec["tf"], now)
            return out
    res = SC.evaluate(sym, tf, frames, None, now, capital, risk_pct, journal.block_reason(sym, tf, now), None,
                      params=dict(SP, **chain_params(sym, tf, frames, now)))
    out["res"] = res
    plan = res.get("plan")
    if res["action"] in ("ENTER_NOW", "PLACE_LIMIT") and plan:
        out["rec"] = journal.issue(plan, now) or journal.open_for(sym)
    elif res["action"] == "SUGGEST" and plan:
        out["sug"] = journal.issue_suggestion(plan, now)
    if out["rec"] is None:
        out["last"] = journal.latest_for(sym, tf)
    day = res.get("day")
    out["dlv"] = day if (day and day.get("ok")) else day_sr_for(sym, frames, tf, now)
    return out


# --------------------------------------------------------------------------
# strategy read-out components (gauge, the four parts, DATA1 / DATA2 / DATA3 / S&R)
# --------------------------------------------------------------------------
PART_TAGS = {"Candle volume": "DATA1", "Price volume": "DATA2", "Price action": "DATA3", "Support / resistance": "S&R"}


def marks_colour(marks: float) -> str:
    return MINT if marks >= execute_at else PURPLE if marks >= suggest_at else MUTED


def gauge_html(marks, label: str = "", sub: str = "") -> str:
    if marks is None or not isinstance(marks, (int, float)) or not math.isfinite(marks):
        return ""
    col = marks_colour(marks)
    pct = max(0.0, min(100.0, float(marks)))
    return (f'<div class="ml-gwrap"><div class="ml-gauge" style="background:conic-gradient({col} {pct:.1f}%, rgba(232,220,196,.16) 0)">'
            f'<div><b>{esc(SC._m(marks))}</b><small>marks</small></div></div>'
            f'<div style="flex:1 1 200px"><div style="font-weight:800;font-size:1.02rem">{esc(label)}</div>'
            f'<div style="font-size:.84rem;color:{MUTED}">{esc(sub)}</div>'
            f'<div class="ml-marks"><div class="f" style="width:{pct:.1f}%;background:{col}"></div>'
            f'<div class="t" style="left:{suggest_at:.0f}%"><span>{suggest_at:.0f}</span></div>'
            f'<div class="t" style="left:{execute_at:.0f}%"><span>{execute_at:.0f}</span></div></div>'
            f'<div style="font-size:.7rem;color:{MUTED};margin-top:0">{suggest_at:.0f} = suggestion · {execute_at:.0f} = execution</div></div></div>')


def parts_html(parts) -> str:
    """The four parts, 25 marks each: what each one found."""
    if not parts:
        return ""
    cells = []
    for p in parts:
        pts, mx = float(p.get("pts") or 0.0), float(p.get("max") or 25)
        cells.append(f'<div class="ml-part"><div class="h">{esc(PART_TAGS.get(p["name"], ""))} · {esc(p["name"])}<span>{esc(SC._m(pts))}/{mx:.0f}</span></div>'
                     f'<div class="tr"><i style="width:{max(0.0, min(100.0, pts / mx * 100.0)):.0f}%"></i></div>'
                     f'<div class="x">{esc(p.get("text", ""))}</div></div>')
    return '<div class="ml-parts">' + "".join(cells) + "</div>"


def status_pill(rec: dict) -> str:
    """One pill that says what became of a suggestion."""
    word = J.status_word(rec)
    if rec.get("outcome") == "SUGGESTION":
        cls = "sug"
    elif rec["state"] in J.OPEN_STATES:
        cls = "exe"
    else:
        cls = ""
    return f'<span class="ml-pill {cls}">{esc(word)}</span>'


def fno_line(rec_or_plan: dict, sym: str) -> str:
    f = rec_or_plan.get("fno") or {}
    if not f or not has_fno(sym):
        return ""
    return (f'<div class="ml-fno">{esc(f.get("headline", ""))} <span>· strike {esc(f.get("strike_text", ""))} ({esc(f.get("strike_kind", ""))}) '
            f'· exit by the {"index" if _is_index(sym) else "stock"} price</span></div>')


def banner_html(side_word=None, side_cls="", action="", action_quiet=False, sub="", extra="") -> str:
    side = f'<div class="ml-side">{esc(side_word)}</div>' if side_word else ""
    act = f'<div class="ml-act{" quiet" if action_quiet else ""}">{esc(action)}</div>' if action else ""
    return f'<div class="ml-banner {side_cls}">{side}{act}<div class="ml-sub">{esc(sub)}</div>{extra}</div>'


def plan_grid(rec: dict) -> None:
    qty_tile = (("Index units", f"{rec['qty']:,}", "sized by risk - lots are in the F&O helper", "") if _is_index(rec["symbol"])
                else ("Quantity", f"{rec['qty']:,}", f"capital ₹{(rec.get('capital_used') or 0):,.0f}", ""))
    tiles([("Entry", inr(rec["entry"]), "", ""), ("Stop-loss", inr(rec["stop"]), "", ""),
           ("Target 1", inr(rec["t1"]), f"{rec['rr_t1']:.1f}x the risk", ""), ("Target 2", inr(rec["t2"]), f"{rec['rr_t2']:.1f}x the risk", ""),
           qty_tile, ("Max loss", f"₹{rec['risk_amount']:,.0f}", "if the stop-loss hits", "")], accent_first=True)


def _save_lot(sym: str) -> None:
    try:
        lots = dict(journal.get_settings().get("lots") or {})
        lots[sym] = int(st.session_state.get(f"lot_{sym}", 1))
        journal.update_settings(lots=lots)
    except Exception:
        pass


def fno_calculator(rec: dict, sym: str, f: dict) -> None:
    """Rough option prices at the stop-loss / targets and how many lots the risk allows (an estimate - never a live premium)."""
    with st.expander("F&O premium helper - lots and rough option prices"):
        st.caption(f"Every level (entry, stop-loss, targets) is on the {'index' if _is_index(sym) else 'stock'} itself - exit by those levels. "
                   "Type the lot size and the premium of the strike you picked (Yahoo has no live option premium, so nothing is guessed).")
        cq = (f or {}).get("chain_quote") or {}                 # the real strike / premium from the uploaded option-chain file (NIFTY / BANK NIFTY)
        c1, c2 = st.columns(2)
        lot = c1.number_input("Lot size (see your broker)", min_value=1, value=int((SET.get("lots") or {}).get(sym, 1) or 1), step=1,
                              key=f"lot_{sym}", on_change=_save_lot, args=(sym,))
        try:
            prem = c2.number_input("Option premium now (₹ per unit)", min_value=0.0, value=(float(cq["ltp"]) if cq.get("ltp") else None), step=0.5,
                                   key=f"prem_{rec['id']}", placeholder="from the option chain")
        except TypeError:
            prem = c2.number_input("Option premium now (₹ per unit)", min_value=0.0, value=float(cq.get("ltp") or 0.0), step=0.5, key=f"prem_{rec['id']}")
        if cq.get("ltp"):
            st.caption(f"Pre-filled from your option-chain file: {cq['strike']:,.0f} {cq['type']} last price ₹{cq['ltp']:,.2f}"
                       + (f", spread {cq['spread_pct']:.1f}%" if cq.get("spread_pct") is not None else "")
                       + ". It is a snapshot from when you uploaded the file - replace it with the live premium from your broker if it has moved.")
            for w in cq.get("weak") or []:
                st.caption("Liquidity: " + w)
        if not prem or prem <= 0:
            st.caption("Waiting for the premium.")
            return
        o = AD.option_exits(rec["side"], rec["entry"], rec["stop"], rec["t1"], rec["t2"], int(lot), float(prem), f.get("strike_kind", "ATM"),
                            float(capital), float(risk_pct), delta=(cq.get("delta_est") or None))
        html_table(pd.DataFrame([
            {"When": "Entry", f"{sym} level": rec["entry"], "Option premium (est.)": o["premium"]},
            {"When": "Stop-loss hit", f"{sym} level": rec["stop"], "Option premium (est.)": o["p_sl"]},
            {"When": "Target 1 hit", f"{sym} level": rec["t1"], "Option premium (est.)": o["p_t1"]},
            {"When": "Target 2 hit", f"{sym} level": rec["t2"], "Option premium (est.)": o["p_t2"]}]))
        tiles([("Cost of 1 lot", f"₹{o['cost_lot']:,.0f}", f"{o['lot_size']} units x ₹{o['premium']:,.2f}"),
               ("Loss at stop-loss", f"-₹{o['loss_lot']:,.0f}", "per lot (est.)", "loss"), ("Gain at Target 1", f"₹{o['gain_t1_lot']:,.0f}", "per lot (est.)", "win"),
               ("Gain at Target 2", f"₹{o['gain_t2_lot']:,.0f}", "per lot (est.)", "win"),
               ("Lots within your risk", f"{o['lots']}", f"risk ₹{o['budget']:,.0f} · cash allows {o['lots_cash']}")])
        if o["lots"] == 0:
            note(f"Even 1 lot would lose about ₹{o['loss_lot']:,.0f} at the stop-loss - more than your risk of ₹{o['budget']:,.0f}. Skip it, "
                 "pick a cheaper strike, or raise the risk % in Dashboard → Settings.", "warn")
        st.caption(f"Estimate: premium assumed to move about {o['delta']:.2f} of the {'index' if _is_index(sym) else 'stock'}'s move "
                   f"({'est. delta from the neighbouring strikes in your file' if cq.get('delta_est') else 'est. delta'}). "
                   "Time decay and volatility are ignored - exit by the levels, not by the premium.")


# --------------------------------------------------------------------------
# performance numbers
# --------------------------------------------------------------------------
def equity_chart(perf: dict, ns: str) -> None:
    ys = perf["curve"]
    if len(ys) < 2:
        return
    fig = go.Figure(go.Scatter(x=list(range(1, len(ys) + 1)), y=ys, mode="lines", line=dict(color=PURPLE, width=2.4), fill="tozeroy",
                               fillcolor="rgba(139,92,246,.12)", hovertemplate="after trade %{x}: ₹%{y:,.0f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color="#9CA3AF", width=1))
    fig.update_layout(height=230, margin=dict(l=4, r=4, t=8, b=24), showlegend=False, dragmode=False, paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
                      font=dict(color=CHART_TEXT), xaxis=dict(title="trade number", gridcolor=CHART_GRID, color=CHART_TEXT),
                      yaxis=dict(gridcolor=CHART_GRID, color=CHART_TEXT, tickprefix="₹"))
    show_plot(fig, f"equity_{ns}")


def performance_view(recs: list, ns: str, with_curve: bool = True, explain: bool = True) -> dict:
    """Win rate, profit factor, expectancy and max drawdown for the finished trades in `recs`."""
    p = J.performance(recs, float(capital))
    if p["trades"] == 0:
        note("No finished trades yet, so there is nothing to measure. These numbers appear after the first trade closes.")
        return p
    pf = p["profit_factor"]
    pf_txt = "no loss yet" if (pf is not None and math.isinf(pf)) else (f"{pf:.2f}" if pf is not None else "–")
    ex, exr = p["expectancy"], p["expectancy_r"]
    tiles([("Win rate", f"{p['win_rate']:.0f}%", f"{p['wins']} won · {p['losses']} lost · {p['flats']} flat of {p['trades']}"),
           ("Profit factor", pf_txt, p["pf_note"] or "money won ÷ money lost", "win" if (pf is not None and pf > 1.0) else "loss" if (pf is not None and pf < 1.0) else ""),
           ("Expectancy", money(ex), (f"{exr:+.2f}R per trade" if exr is not None else "per trade"), "win" if (ex or 0) > 0 else "loss" if (ex or 0) < 0 else ""),
           ("Max drawdown", f"-₹{p['max_dd']:,.0f}" if p["max_dd"] else "₹0", f"{p['max_dd_pct']:.1f}% of capital" if p.get("max_dd_pct") is not None else "", "loss" if p["max_dd"] else ""),
           ("Net profit / loss", money(p["net"]), f"{p['trades']} trades", "win" if p["net"] > 0 else "loss" if p["net"] < 0 else ""),
           ("Average win / loss", f"{money(p['avg_win'])} / {money(p['avg_loss'])}" if (p["avg_win"] is not None and p["avg_loss"] is not None) else "–",
            f"win is {p['payoff']:.2f}x the loss" if p["payoff"] else ""),
           ("Worst losing streak", f"{p['max_losing_streak']}", "trades lost in a row")])
    if p["trades"] < 30:
        note(f"Only {p['trades']} finished trade(s) so far. Win rate and profit factor are NOT reliable below about 30 trades - a first look, not a verdict.")
    if with_curve:
        equity_chart(p, ns)
    if not explain:
        return p
    with st.expander("What do these numbers mean?"):
        st.markdown("- **Win rate** = winning trades ÷ finished trades. Alone it proves nothing - small wins and big losses can still lose money.\n"
                    "- **Profit factor** = money won ÷ money lost. Above 1 = profitable overall; below 1 = losing.\n"
                    "- **Expectancy** = average profit or loss per trade (also in R, where 1R = the money risked on that trade).\n"
                    "- **Max drawdown** = the biggest fall from a profit peak. Brokerage, taxes and slippage are not deducted.")
    return p


def groups_table(recs: list, key: str, label: str) -> pd.DataFrame:
    groups: dict = {}
    for r in recs:
        groups.setdefault(r.get(key, "?"), []).append(r)
    rows = []
    for g, rs in groups.items():
        p = J.performance(rs, float(capital))
        if p["trades"]:
            rows.append({label: g, "Trades": p["trades"], "Win rate": f"{p['win_rate']:.0f}%", "Net P&L": money(p["net"]), "_n": p["net"]})
    rows.sort(key=lambda d: d["_n"], reverse=True)
    for d in rows:
        d.pop("_n")
    return pd.DataFrame(rows)

ML_DONE.append(2)        # end of part 2 - if this line is missing, the file was cut off while copying
