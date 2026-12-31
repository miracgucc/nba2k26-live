"""Independent rotation buffer. Only live Q3 observations, never main CSV files."""
import gzip
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from copy import deepcopy
from league_config import LEAGUE_CONFIGS
from observations_store import _lock

REF = "refs/heads/collector-backup"
_buffer = {}
_lock_buffer = threading.Lock()


def git(*args,raw=False):
    env = dict(os.environ,GIT_INDEX_FILE=str(Path(".git/relay.index").resolve()))
    data = subprocess.check_output(["git",*args],env=env,timeout=60)
    return data if raw else data.decode().strip()


def head():
    row = git("ls-remote","origin",REF)
    if not row:
        return ""
    git("fetch","--no-write-fetch-head","--depth=1","origin",REF+":refs/relay/latest","--force")
    return git("rev-parse","refs/relay/latest")


def send(folder):
    old = head()
    git("read-tree",old or "--empty")
    with _lock:
        for path in folder.glob("*/*.jsonl.gz"):
            git("add","-f","--",str(path))
    tree = git("write-tree")
    if old and git("rev-parse",old+"^{tree}")==tree:
        return
    commit = git("commit-tree",tree,*(["-p",old] if old else []),"-m","Q3 standby observations")
    git("push","origin",commit+":"+REF)


def receive(stop):
    from archive_repair import observe
    offsets = {}
    while not stop.is_set():
        try:
            rev = head()
            for path in git("ls-tree","-r","--name-only",rev).splitlines() if rev else []:
                parts = path.split("/")
                if len(parts)!=4 or parts[0]!="relay" or not path.endswith(".jsonl.gz"):
                    continue
                lg = parts[2]
                if lg not in LEAGUE_CONFIGS or parts[3][:10] < time.strftime("%Y-%m-%d",time.gmtime(time.time()-3*86400)):
                    continue
                sha = git("rev-parse",rev+":"+path)
                last,start = offsets.get(path,("",0))
                if last==sha:
                    continue
                import io
                data = git("cat-file","blob",sha,raw=True)
                with gzip.GzipFile(fileobj=io.BytesIO(data[start:])) as stream:
                    scans = [json.loads(line) for line in stream]
                with _lock_buffer:
                    for scan in scans:
                        for card in scan["games"]:
                            observe(_buffer.setdefault(lg,{}),LEAGUE_CONFIGS[lg],card,scan["observed_utc"])
                    offsets[path]=(sha,len(data))
        except Exception as exc:
            print("::warning::Standby read retry",type(exc).__name__,flush=True)
        stop.wait(60)


def supplement(primary,cfg):
    with _lock_buffer:
        extra = deepcopy(_buffer.get(cfg["key"],{}))
    merged = primary.copy()
    for gid,backup in extra.items():
        info = merged[gid] = deepcopy(primary.get(gid,{"minutes":{}}))
        for key,slot in backup.get("slots",{}).items():
            existing = info.setdefault("slots",{}).setdefault(key,{})
            for field,value in slot.items():
                existing[field] = existing.get(field,0)+value
        for key in ("scanned","bad_score"):
            if backup.get(key):
                info[key] = True
        for key,pair in backup["minutes"].items():
            if key not in info["minutes"]:
                pair["first"]["backup"] = True
                info["minutes"][key] = pair
        if "close" in backup and "close" not in info:
            info["close"] = dict(backup["close"],backup=True)
        for flag,value in backup.get("alerts",{}).items():
            info.setdefault("alerts",{}).setdefault(flag,value)
    return merged


def main():
    import run_live_auto_scraper as scraper
    os.environ["STANDBY_ONLY"]="1"
    folder = Path("relay")/os.environ["GITHUB_RUN_ID"]
    stop = threading.Event()
    def poll(lg):
        while not stop.is_set():
            try:
                delay = scraper._scrape_single_league("",lg,background=True)
            except Exception as exc:
                print("::warning::Standby scan",lg,type(exc).__name__,flush=True)
                delay = 3
            stop.wait(delay)
    workers = [threading.Thread(target=poll,args=(lg,),daemon=True) for lg in LEAGUE_CONFIGS]
    for worker in workers:
        worker.start()
    end = time.monotonic()+120*60
    while time.monotonic()<end:
        stop.wait(45)
        try:
            send(folder)
        except Exception as exc:
            print("::warning::Standby push retry",type(exc).__name__,flush=True)
    stop.set()
    for worker in workers:
        worker.join(15)
    send(folder)


if __name__=="__main__":
    main()
