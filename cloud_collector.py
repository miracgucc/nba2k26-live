"""Independent polling loops and a single publisher for the live-data branch."""
import csv
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import run_live_auto_scraper as scraper
from league_config import LEAGUE_CONFIGS
from observations_store import _lock as archive_lock
from pull_today_results import pull_today_results

ROOT = Path("observations")
PAIRS = {cfg["files"][kind+"_seed"]: cfg["files"][kind+"_cloud"]
         for cfg in LEAGUE_CONFIGS.values() for kind in ("log","matches")}
started = time.time()
status = {}
stop = threading.Event()


def loop(key, action, minimum):
    while not stop.is_set():
        start = time.monotonic()
        try:
            delay = action()
            status[key] = {"ok": time.time()}
        except Exception as exc:
            print(key, repr(exc), flush=True)
            status[key] = {"ok":status.get(key, {}).get("ok"), "error":type(exc).__name__}
            delay = 4 if minimum == 1 else 30
        stop.wait(max(minimum, delay - (time.monotonic()-start)))


def results(lg):
    last = 0
    def refresh():
        nonlocal last
        deep = time.monotonic()-last > 1800 or not last
        pull_today_results(only_tracked=False, days_back=7 if deep else 1, league=lg)
        if deep:
            last = time.monotonic()
        return 90
    return refresh


def start_workers(domain):
    workers = []
    for lg in LEAGUE_CONFIGS:
        def scan(lg=lg):
            return scraper._scrape_single_league(domain, lg, background=True)
        for key, task, minimum in [(lg, scan, 1), (lg+"_results", results(lg), 10)]:
            thread = threading.Thread(target=loop,args=(key,task,minimum),daemon=True)
            thread.start()
            workers.append(thread)
    return workers


def coverage(cfg, matches, rows):
    days = {}
    seen, valid, complete = set(), set(), set()
    minutes = {}
    for r in rows:
        gid = r["game_id"]
        seen.add(gid)
        minutes.setdefault(gid,set()).add(scraper._extract_minute_num(r["check_time"]))
        if r["check_time"] == f"Q3 - Minute {cfg['decision_min']}":
            def usable(col):
                try:
                    return 1.001 < float(r[col]) < 85
                except (ValueError,TypeError):
                    return False
            if sum(map(usable,cfg["barem_odd_cols"].values())) >= 2:
                valid.add(gid)
    for m in matches:
        gid = m["game_id"]
        complete.add(gid)
        d = days.setdefault(m["date"][:10],dict(total=0,covered=0,missed_games=[],missing_close=[],missing_minutes={}))
        d["total"] += 1
        if gid in valid:
            d["covered"] += 1
        elif gid in seen:
            d["missing_close"].append(gid)
        else:
            d["missed_games"].append(gid)
        gaps = sorted(set(range(cfg["decision_min"]-2,cfg["decision_min"]+1))-minutes.get(gid,set()))
        if gaps:
            d["missing_minutes"][gid] = gaps
    return {"days":days,"awaiting_result":sorted(seen-complete)}


def snapshot():
    report = {"started":started,"generated":time.time(),"workers":status.copy(),"leagues":{}}
    for seed, cloud in PAIRS.items():
        shutil.copyfile(seed, cloud)
    for lg,cfg in LEAGUE_CONFIGS.items():
        def read(kind):
            with open(cfg["files"][kind+"_cloud"],encoding="utf-8-sig") as f:
                return list(csv.DictReader(f))
        report["leagues"][lg] = coverage(cfg,read("matches"),read("log"))
    ROOT.mkdir(exist_ok=True)
    (ROOT/"quality.json").write_text(json.dumps(report),encoding="utf8")


def git(*args, index=False):
    env = os.environ.copy()
    if index:
        env["GIT_INDEX_FILE"] = str(Path(".git/collector.index").resolve())
    return subprocess.check_output(["git",*args],env=env,timeout=90).decode().strip()


def restore():
    git("fetch","--depth=1","origin","live-data")
    previous = git("rev-parse","FETCH_HEAD")
    files = git("ls-tree","--name-only",previous).splitlines()
    if not set(PAIRS.values()).issubset(files) or "observations" not in files:
        raise RuntimeError("Incomplete cloud archive")
    git("checkout",previous,"--",*files)
    git("read-tree",previous,index=True)
    for seed,cloud in PAIRS.items():
        shutil.copyfile(cloud,seed)
    return previous


def publish(previous):
    snapshot()
    git("add","-f","--",*PAIRS.values(),"prematch_result_total_history.json",index=True)
    with archive_lock:
        git("add","-f","--","observations",index=True)
    tree = git("write-tree",index=True)
    commit = git("commit-tree",tree,"-m","Live data and coverage")
    git("push","--force-with-lease=refs/heads/live-data:"+previous,
        "origin",commit+":refs/heads/live-data")
    return commit


def main():
    if not scraper._IS_GH_ACTIONS:
        raise RuntimeError("Cloud worker requires GitHub Actions")
    previous = restore()
    workers = start_workers(scraper.discover_active_domain())
    deadline = time.monotonic()+7200
    try:
        while time.monotonic() < deadline:
            stop.wait(15)
            try:
                previous = publish(previous)
            except subprocess.SubprocessError as exc:
                print("Publish failed",exc,flush=True)
                if git("ls-remote","origin","refs/heads/live-data").split()[0] != previous:
                    raise
    finally:
        stop.set()
        for worker in workers:
            worker.join(timeout=8)
    publish(previous)


if __name__ == "__main__":
    main()

