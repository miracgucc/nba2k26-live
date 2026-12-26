"""Independent polling loops and a single publisher for the live-data branch."""
import csv
from collections import Counter,defaultdict
from archive_repair import repair,usable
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


def coverage(cfg, matches, rows, games=None, fixes=None):
    games, fixes = games or {}, fixes or {}
    days, complete = {}, set()
    seen, minutes, scores = set(), defaultdict(set), defaultdict(list)
    counts = Counter((r["game_id"],r["check_time"]) for r in rows)
    n = cfg["decision_min"]
    for r in rows:
        gid = r["game_id"]
        seen.add(gid)
        m = scraper._extract_minute_num(r["check_time"])
        if r.get("current_score"):
            scores[gid].append((m,r["current_score"]))
        if r["check_time"] == f"Q3 - Minute {m}" and sum(usable(r.get(c)) for c in cfg["barem_odd_cols"].values())>=2:
            minutes[gid].add(m)
    duplicates = {gid for (gid,t),num in counts.items() if num>1}
    for match in matches:
        gid = match["game_id"]
        if gid in complete:
            continue
        complete.add(gid)
        day = match["date"][:10]
        d = days.setdefault(day,dict(total=0,covered=0,missed_games=[],missing_close=[],missing_minutes={},details=[],scanned=0))
        d["total"] += 1
        info = games.get(gid,{})
        gaps = sorted(set(range(n-2,n+1))-minutes[gid])
        bad = False
        prev = (0,0)
        for _,score in sorted(scores[gid]):
            try:
                h,a = map(int,score.split("-"))
                bad |= h<prev[0] or a<prev[1] or h>float(match["home_total"]) or a>float(match["away_total"])
                prev = (h,a)
            except (ValueError,KeyError,TypeError):
                bad = True
        if day < "2026-12-20":
            reason = "Arşiv öncesi"
        elif gid in duplicates or bad or info.get("bad_score") and n not in minutes[gid]:
            reason = "Mükerrer kayıt" if gid in duplicates else "Skor kontrolü gerekli"
        elif n in minutes[gid]:
            d["covered"] += 1
            reason = "Ara dakika eksik" if gaps else "Onarıldı" if gid in fixes else "Eksiksiz"
        elif not info and day <= "2026-12-22":
            reason = "Ham kayıt yok · neden belirsiz"
        elif not info.get("scanned"):
            reason = "Kapanış taraması yok"
        elif info.get("last",0)>=60*(n-2) and info.get("closed") is not None:
            reason = "Oranlar erken kesildi"
        else:
            reason = "Yeterli oran yok"
        if day >= "2026-12-20":
            if gid not in seen:
                d["missed_games"].append(gid)
            elif n not in minutes[gid]:
                d["missing_close"].append(gid)
            if gaps:
                d["missing_minutes"][gid] = gaps
        d["scanned"] += int(bool(info.get("scanned")))
        d["details"].append(dict(id=gid,reason=reason,gaps=gaps,last=info.get("last"),
            closed=info.get("closed"),fixed=sorted(map(int,fixes.get(gid,{})))))
    return {"days":days,"awaiting_result":sorted(seen-complete)}


def snapshot():
    report = {"started":started,"generated":time.time(),"workers":status.copy(),"leagues":{}}
    for lg,cfg in LEAGUE_CONFIGS.items():
        files = cfg["files"]
        folder = ROOT/lg
        folder.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(files["matches_seed"],files["matches_cloud"])
        with open(files["matches_cloud"],encoding="utf-8-sig") as f:
            matches = list(csv.DictReader(f))
        games, fixes = repair(folder,cfg,matches,files["log_seed"])
        shutil.copyfile(files["log_seed"],files["log_cloud"])
        with open(files["log_cloud"],encoding="utf-8-sig") as f:
            report["leagues"][lg] = coverage(cfg,matches,list(csv.DictReader(f)),games,fixes)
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
