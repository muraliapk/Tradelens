"""
Market Lens - background job. Runs on GitHub Actions (see .github/workflows/market-lens-scan.yml), so calls keep being
found, tracked and recorded even when nobody has the website open.

Every run (about every 10 minutes during market hours):
  1. loads the journal, watch-list and settings from the `data` branch of your repository,
  2. follows the running calls (entry, target 1 / 2, stop-loss, 3:15 PM square-off),
  3. looks through the watch-list with the four-part 100-mark strategy: 80+ marks = a SUGGESTION is recorded, 90+ marks =
     the call is EXECUTED (recorded and followed); after 3:00 PM the same check decides the end-of-day BTST,
  4. saves everything back and leaves a heartbeat, so the web app knows not to scan twice.

Needs two environment variables (Actions provides both automatically): GITHUB_TOKEN and GITHUB_REPOSITORY.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

import advisor as AD
import chain as CH
import feed
import journal as J
import scorer as SC


def build_store():
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if not token or not repo:
        raise SystemExit("GITHUB_TOKEN / GITHUB_REPOSITORY are not set - this job is meant to run on GitHub Actions.")
    return J.GithubStore(token, repo, branch=os.environ.get("MARKET_LENS_BRANCH", "data"), path="journal.json",
                         api=os.environ.get("GITHUB_API_URL", "https://api.github.com"))


def in_job_hours(now: pd.Timestamp) -> bool:
    mins = now.hour * 60 + now.minute
    return now.weekday() < 5 and 9 * 60 <= mins <= 17 * 60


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
    tfs = [t for t in (cfg.get("scan_tfs") or ["15m"]) if t in SC.INTRADAY]
    scanner = J.Scanner(journal, feed.fetch, feed.prefetch)
    scanner.configure(enabled=bool(cfg.get("scan_on", True)), symbols=symbols, tfs=tfs or ["15m"],
                      capital=float(cfg.get("capital", 100000.0)), risk_pct=float(cfg.get("risk_pct", 1.0)),
                      suggest_at=float(cfg.get("suggest_at", SC.DEFAULTS["suggest"])),
                      execute_at=float(cfg.get("execute_at", SC.DEFAULTS["execute"])),
                      btst_on=bool(cfg.get("btst_on", True)), btst_max=int(cfg.get("btst_max", 0) or 0),
                      first_entry=str(cfg.get("first_entry", SC.DEFAULTS["first_entry"])),
                      chain_required=bool(cfg.get("chain_required", True)),
                      chain_max_age=float(cfg.get("chain_max_age", CH.DEFAULTS["chain_max_age"])))
    journal.set_limits()                           # no caps and no "stop after N losses" - the strategy alone decides
    journal.beat(push=False)                       # saved together with whatever this run finds
    if cfg.get("scan_on", True):
        out = scanner.scan_once(now)
        print(f"Tracked {out['tracked']} running call(s); scanned {out['scanned']} ideas on {len(symbols)} symbols "
              f"({', '.join(tfs) or '15m'}); executed: {len(out['issued'])}; suggestions: {len(out['suggested'])}")
        for r in out["issued"]:
            print(f"  EXECUTE    {r['symbol']} {r['tf']} {r['side_text']} entry {r['entry']:.2f} stop {r['stop']:.2f} "
                  f"T1 {r['t1']:.2f} T2 {r['t2']:.2f} ({r['score']:.1f} marks)")
        for r in out["suggested"]:
            print(f"  SUGGESTION {r['symbol']} {r['tf']} {r['side_text']} entry {r['entry']:.2f} ({r['score']:.1f} marks)")
        if out.get("btst"):
            print(f"  BTST check (end of day): {out['btst']['scanned']} symbols, {out['btst']['passed']} met the strategy")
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
