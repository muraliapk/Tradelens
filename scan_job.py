"""
Market Lens - background job. Runs on GitHub Actions (see .github/workflows/market-lens-scan.yml), so calls keep being
found, tracked and recorded even when nobody has the website open.

Every run (about every 10 minutes during market hours):
  1. loads the journal, watch-list and settings from the `data` branch of your repository,
  2. follows the running calls (entry, target 1 / 2, stop-loss, 3:15 PM square-off),
  3. looks through the watch-list and records new calls that pass every check,
  4. saves everything back and leaves a heartbeat, so the web app knows not to scan twice.

Needs two environment variables (Actions provides both automatically): GITHUB_TOKEN and GITHUB_REPOSITORY.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

import advisor as AD
import daystate as DS
import feed
import journal as J


def build_store():
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if not token or not repo:
        raise SystemExit("GITHUB_TOKEN / GITHUB_REPOSITORY are not set - this job is meant to run on GitHub Actions.")
    return J.GithubStore(token, repo, branch=os.environ.get("MARKET_LENS_BRANCH", "data"), path="journal.json",
                         api=os.environ.get("GITHUB_API_URL", "https://api.github.com"))


def in_job_hours(now: pd.Timestamp) -> bool:
    mins = now.hour * 60 + now.minute
    return now.weekday() < 5 and 9 * 60 <= mins <= 15 * 60 + 50


def main() -> int:
    now = J.ist_now()
    print(f"Market Lens job - IST {now:%a %d %b %Y %H:%M}")
    journal = J.Journal(path=os.path.join(os.environ.get("RUNNER_TEMP", "/tmp"), "ml_journal.json"),
                        remote=build_store(), persist_local=False)
    if journal.sync_error:
        print("WARNING - could not read the data branch:", journal.sync_error)
        return 1
    if not in_job_hours(now):
        print("Outside market hours - nothing to do.")
        return 0
    cfg = journal.get_settings()
    symbols = feed.scan_universe(cfg.get("scan_scope", "both"), journal.get_watchlist())
    tfs = [t for t in (cfg.get("scan_tfs") or ["15m"]) if t in AD.TRADE_TFS]
    scanner = J.Scanner(journal, feed.fetch, feed.prefetch)
    scanner.configure(enabled=bool(cfg.get("scan_on", True)), symbols=symbols, tfs=tfs or ["15m"],
                      capital=float(cfg.get("capital", 100000.0)), risk_pct=float(cfg.get("risk_pct", 1.0)),
                      min_score=float(cfg.get("min_score", AD.MIN_SCORE)),
                      btst_on=bool(cfg.get("btst_on", True)), btst_score=float(cfg.get("threshold", 70)),
                      btst_cost=float(cfg.get("cost_pct", 0.25)), btst_max=int(cfg.get("btst_max", 3)))
    journal.set_limits(max_open=cfg.get("max_open", J.MAX_OPEN), day_stop=cfg.get("day_stop", J.DAY_STOP_LIMIT),
                       same_side=cfg.get("same_side", J.MAX_SAME_SIDE))
    DS.set_level(cfg.get("filter_level", "balanced"))
    AD.set_first_entry(cfg.get("first_entry", AD.DEFAULT_FIRST_ENTRY))
    journal.beat(push=False)                       # saved together with whatever this run finds
    if cfg.get("scan_on", True):
        out = scanner.scan_once(now)
        print(f"Tracked {out['tracked']} running call(s); scanned {out['scanned']} ideas on {len(symbols)} symbols "
              f"({', '.join(tfs) or '15m'}); new calls: {len(out['issued'])}")
        for r in out["issued"]:
            print(f"  NEW  {r['symbol']} {r['tf']} {r['side_text']} entry {r['entry']:.2f} stop {r['stop']:.2f} "
                  f"T1 {r['t1']:.2f} T2 {r['t2']:.2f} (score {r['score']:.0f})")
        if out.get("btst"):
            print(f"  BTST check (3:15-3:30 PM): {out['btst']['scanned']} symbols, {out['btst']['passed']} passed every check")
        for e in out["errors"][:5]:
            print("  note:", e)
        if out["scanned"] == 0 and AD.session_open(now) and symbols:
            print("  No idea could be evaluated - Yahoo may be rate-limiting this server. The next run will try again.")
    else:
        n = scanner.update_open(now)
        print(f"Scanner is switched off in Settings - only followed {n} running call(s).")
        journal.flush()
    journal.flush()
    if journal.push_error:
        print("WARNING - could not save to GitHub:", journal.push_error)
        return 1
    print("Saved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
