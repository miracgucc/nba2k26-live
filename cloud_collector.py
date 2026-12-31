"""Independent polling loops and a single publisher for the live-data branch."""
import csv
from datetime import datetime
from quality_watch import describe,daily
import standby
from active_period import START,prune_csv,keep_prematch
from collections import Counter,defaultdict
from archive_repair import repair,usable
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from check_health import stale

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


def rotation_safe(now):
    """Require fresh snapshots from all three leagues before a planned handoff."""
    for lg,cfg in LEAGUE_CONFIGS.items():
        try:
            scan = json.loads((ROOT/lg/"latest.json").read_bytes())
            age = now - datetime.fromisoformat(scan["observed_utc"]).timestamp()
            if not 0 <= age <= 25:
                return False
            for game in scan["games"]:
                q = game.get("quarter")
                sec = game.get("elapsed_sec")
                if q == 3 or (q == 2 and (not sec or sec >= 120*cfg["quarter_length"]-120)):
                    return False
        except (OSError,ValueError,KeyError,TypeError):
            return False
    return True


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


def _misdated_start(match, score, previous):
    # Only quarantine a proven Q1 repeat after scoring in Q2.
    try:
        first = tuple(float(match[s+"_q1"]) for s in ("home","away"))
        half = tuple(first[i]+float(match[s+"_q2"]) for i,s in enumerate(("home","away")))
        return (score == first and previous != first
                and all(0 <= x <= y <= z for x,y,z in zip(first,previous,half)))
    except (KeyError, TypeError, ValueError):
        return False


def coverage(cfg, matches, rows, games=None, fixes=None):
    games, fixes = games or {}, fixes or {}
    days, complete = {}, set()
    seen, minutes, scores = set(), defaultdict(set), defaultdict(list)
    counts = Counter((r["game_id"],r["check_time"]) for r in rows)
    n = cfg["decision_min"]
    for r in rows:
        if r.get("date",START)[:10] < START:
            continue
        gid = r["game_id"]
        seen.add(gid)
        m = scraper._extract_minute_num(r["check_time"])
        if r.get("current_score"):
            scores[gid].append((m,r["check_time"],r["current_score"]))
        if r["check_time"] == f"Q3 - Minute {m}" and sum(usable(r.get(c)) for c in cfg["barem_odd_cols"].values())>=2:
            minutes[gid].add(m)
    duplicates = {gid for (gid,t),num in counts.items() if num>1}
    for match in matches:
        if match["date"][:10] < START:
            continue
        gid = match["game_id"]
        if gid in complete:
            continue
        complete.add(gid)
        day = match["date"][:10]
        d = days.setdefault(day,dict(total=0,covered=0,missed_games=[],missing_close=[],missing_minutes={},details=[],scanned=0))
        d["total"] += 1
        d.setdefault("insufficient_close",0)
        info = games.get(gid,{})
        gaps = sorted(set(range(n-2,n+1))-minutes[gid])
        bad = False
        prev = (0,0)
        isolated = False
        for _,label,score in sorted(scores[gid]):
            try:
                h,a = map(int,score.split("-"))
                if (label == f"Q2 - Minute {int(2*cfg['quarter_length'])}"
                        and _misdated_start(match, (h,a), prev)):
                    isolated = True
                    continue
                bad |= h<prev[0] or a<prev[1] or h>float(match["home_total"]) or a>float(match["away_total"])
                prev = (h,a)
            except (ValueError,KeyError,TypeError):
                bad = True
        if gid in duplicates or bad or info.get("bad_score") and n not in minutes[gid]:
            reason = "Mükerrer kayıt" if gid in duplicates else "Skor kontrolü gerekli"
        elif n in minutes[gid]:
            d["covered"] += 1
            reason = "Ara dakika eksik" if gaps else "Onarıldı" if gid in fixes else "Eksiksiz"
        elif not info and day <= "2026-12-22":
            reason = "Ham kayıt yok · neden belirsiz"
        elif not info.get("scanned"):
            reason = "Kapanış taraması yok"
        elif info.get("close"):
            reason = "Kapanış kaydı doğrulanamadı"
        else:
            reason = "Kapanış tarandı · iki geçerli oran yok"
            d["insufficient_close"] += 1
        if gid not in seen:
            d["missed_games"].append(gid)
        elif n not in minutes[gid]:
            d["missing_close"].append(gid)
        if gaps:
            d["missing_minutes"][gid] = gaps
        d["scanned"] += int(bool(info.get("scanned")))
        d["details"].append(dict(id=gid,reason=reason,gaps=gaps,last=info.get("last"),q2_isolated=isolated,
            scanned=bool(info.get("scanned")),
            slots=describe(info,n,gaps,fixes.get(gid,{}),day>="2027-01-01"),alerts=info.get("alerts",{}),
            closed=info.get("closed"),fixed=sorted(map(int,fixes.get(gid,{})))))
    return {"days":days,"awaiting_result":sorted(seen-complete),"tracking":daily(days,n)}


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
    (ROOT/"heartbeat.json").write_text(json.dumps({k:report[k] for k in ("started","generated","workers")}),encoding="utf8")
    (ROOT/"quality.json").write_text(json.dumps(report),encoding="utf8")
    public = dict(generated=report["generated"],workers=report["workers"],
                  leagues={lg:v["tracking"] for lg,v in report["leagues"].items()})
    (ROOT/"quality-week.json").write_text(json.dumps(public,ensure_ascii=False),encoding="utf8")


def git(*args, index=False, timeout=90):
    env = os.environ.copy()
    if index:
        env["GIT_INDEX_FILE"] = str(Path(".git/collector.index").resolve())
    return subprocess.check_output(["git",*args],env=env,timeout=timeout).decode().strip()


def restore():
    for attempt in range(4):
        try:
            git("fetch","--depth=1","origin","live-data",timeout=150)
            break
        except subprocess.SubprocessError:
            if attempt==3:
                raise
            time.sleep(3 * 2**attempt)
    previous = git("rev-parse","FETCH_HEAD")
    files = git("ls-tree","--name-only",previous).splitlines()
    if not set(PAIRS.values()).issubset(files) or "observations" not in files:
        raise RuntimeError("Incomplete cloud archive")
    git("checkout",previous,"--",*files)
    git("read-tree",previous,index=True)
    for lg,cfg in LEAGUE_CONFIGS.items():
        for kind in ("log","matches"):
            seed = cfg["files"][kind+"_seed"]
            shutil.copyfile(PAIRS[seed],seed)
            print("Active period",seed,"removed",prune_csv(seed,lg),flush=True)
    history = Path("prematch_result_total_history.json")
    if history.exists():
        records = json.loads(history.read_bytes())
        kept = {k:v for k,v in records.items() if keep_prematch(k,v)}
        if len(kept)!=len(records):
            history.write_text(json.dumps(kept,ensure_ascii=False),encoding="utf8")
    return previous


def deliver(previous, commit, deadline):
    """Reconcile a possibly accepted push, always preserving the original lease."""
    ref = "refs/heads/live-data"
    delay = 2
    while True:
        try:
            git("push","--force-with-lease="+ref+":"+previous,
                "origin",commit+":"+ref,timeout=45)
            return commit
        except subprocess.SubprocessError:
            try:
                remote = git("ls-remote","--exit-code","origin",ref,timeout=12).split()
            except subprocess.SubprocessError:
                remote = []
            if remote and remote[0] == commit:
                return commit
            if remote and remote[0] != previous:
                raise RuntimeError("Another publisher advanced live-data. Refusing to overwrite it.")
            if time.monotonic() >= deadline:
                raise
            print(f"::warning::Publication unconfirmed. Collectors still running. Retry in {delay}s.",flush=True)
            time.sleep(delay)
            delay = min(delay*2,30)


def publish(previous, deadline, confirmed):
    snapshot()
    git("add","-f","--",*PAIRS.values(),"prematch_result_total_history.json",index=True)
    with archive_lock:
        git("add","-f","--","observations",index=True)
        boundary = offsets()
    tree = git("write-tree",index=True)
    commit = git("commit-tree",tree,"-m","Live data and coverage")
    delivered = deliver(previous,commit,deadline)
    confirmed.update(boundary)
    return delivered


def offsets():
    return {p:p.stat().st_size for p in ROOT.glob("*/*.jsonl.gz")}


def preserve_pending(confirmed):
    """Copy only new gzip members beyond the last confirmed snapshot on failure."""
    with archive_lock:
        for path,size in offsets().items():
            start = confirmed.get(path,0)
            if size <= start:
                continue
            dest = Path("pending-scans") / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True,exist_ok=True)
            with path.open("rb") as src, dest.open("wb") as out:
                src.seek(start)
                shutil.copyfileobj(src,out)


def main():
    if not scraper._IS_GH_ACTIONS:
        raise RuntimeError("Cloud worker requires GitHub Actions")
    previous = restore()
    confirmed = offsets()
    workers = start_workers(scraper.discover_active_domain())
    threading.Thread(target=standby.receive,args=(stop,),daemon=True).start()
    requested = False
    earliest = time.monotonic()+4*3600
    deadline = earliest+3600
    quiet_since = None
    try:
        failures = 0
        while time.monotonic() < deadline:
            stop.wait(15)
            try:
                previous = publish(previous,deadline,confirmed)
                failures = 0
                now = time.time()
                if not requested and time.monotonic() >= earliest-1200:
                    try:
                        subprocess.run(["gh","workflow","run","standby.yml","--ref","main"],check=True,timeout=15)
                        requested = True
                    except subprocess.SubprocessError:
                        print("::warning::Standby dispatch failed. Retrying.",flush=True)
                delayed = stale(dict(started=started,generated=now,workers=status.copy()),now)
                if delayed:
                    print("::warning::Delayed workers. Flushing before rotation:",delayed)
                    break
                if time.monotonic() >= earliest:
                    if not rotation_safe(now):
                        quiet_since = None
                    elif quiet_since is None:
                        quiet_since = now
                    elif now-quiet_since >= 30:
                        print("All leagues outside Q3. Rotating collector.",flush=True)
                        break
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                failures += 1
                print("::warning::Snapshot failed:",type(exc).__name__,flush=True)
                if failures >= 4 or time.monotonic() >= deadline:
                    raise
    except Exception:
        stop.set()
        for worker in workers:
            worker.join(timeout=8)
        preserve_pending(confirmed)
        raise
    else:
        stop.set()
        for worker in workers:
            worker.join(timeout=8)
    try:
        publish(previous,time.monotonic()+240,confirmed)
    except Exception:
        preserve_pending(confirmed)
        raise


if __name__ == "__main__":
    main()
