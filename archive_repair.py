"""Replay real observations only. Keep early prices separate from the closing sample."""
import csv
import io
import gzip
import json
import os
from collections import Counter
from pathlib import Path

from league_config import get_range_from_score
from observations_store import _lock
from quality_watch import count_scan
from update_all_checkpoints import league_lock


def usable(value):
    try:
        return 1.001 < float(value) < 85
    except (TypeError, ValueError):
        return False


def observe(games, cfg, g, stamp):
    q = g.get("quarter")
    sec = g.get("elapsed_sec")
    length = int(cfg["quarter_length"]*60)
    if (g.get("league") != cfg["key"] or q not in (1,2,3)
            or g.get("clock_source") not in ("game","quarter")
            or sec is None or not (q-1)*length <= sec < q*length):
        return
    gid = g["game_id"]
    info = games.setdefault(gid, {"minutes":{}})
    m = sec//60
    close = m == cfg["decision_min"] and sec%60 >= 26
    if close:
        info["scanned"] = True
    slot = count_scan(info,cfg,g,sec)
    odds = {k:v for k,v in g["odds"].items() if k in cfg["barem_odd_cols"] and usable(v)}
    if len(odds)<2:
        if info.get("last") and "closed" not in info:
            info["closed"] = sec
        return
    if not g.get("score_matches_periods") or min(g["home_score"],g["away_score"]) < 0:
        if slot:
            slot["bad"] = True
        if close:
            info["bad_score"] = True
        return
    if slot:
        slot["valid"] += 1
    point = dict(sec=sec, utc=stamp, score=[g["home_score"],g["away_score"]], odds=odds)
    minute = info["minutes"].setdefault(str(m), {"first":point})
    minute["last"] = point
    info["last"] = sec
    info.pop("closed",None)
    if close:
        info.setdefault("close",point)


_cache = {}


def index(folder,cfg):
    games, offsets = _cache.setdefault(folder, ({},{}))
    for path in sorted(folder.glob("*.jsonl.gz")):
        dest = path.with_suffix("").with_suffix(".minutes.json")
        if path not in offsets and dest.exists():
            saved = json.loads(dest.read_bytes())
            offsets[path] = saved["offset"]
            games.update(saved["games"])
        start = offsets.get(path,0)
        with _lock:
            with path.open("rb") as f:
                f.seek(start)
                data = f.read()
        if not data:
            continue
        touched = set()
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            for line in stream:
                scan = json.loads(line)
                for g in scan["games"]:
                    observe(games,cfg,g,scan["observed_utc"])
                    if g["game_id"] in games:
                        touched.add(g["game_id"])
        # UTC midnight can split one game across two files.
        old = json.loads(dest.read_bytes())["games"] if dest.exists() else {}
        old.update({gid:games[gid] for gid in touched})
        end = start+len(data)
        dest.write_text(json.dumps(dict(offset=end,games=old),separators=(",",":")),encoding="utf8")
        offsets[path] = end
    return games


def repair(folder,cfg,matches,log):
    from standby import supplement
    games = supplement(index(folder,cfg),cfg)
    audit = folder/"repairs.json"
    fixes = json.loads(audit.read_bytes()) if audit.exists() else {}
    columns = cfg["barem_odd_cols"]
    updates = 0
    with league_lock(cfg["key"]):
        with open(log,encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = list(reader)
        counts = Counter((r["game_id"],r["check_time"]) for r in rows)
        lookup = {(r["game_id"],r["check_time"]):r for r in rows}
        for match in matches:
            gid = match["game_id"]
            info = games.get(gid,{})
            for minute, pair in info.get("minutes",{}).items():
                m = int(minute)
                point = info.get("close") if m == cfg["decision_min"] else pair["first"]
                if not point:
                    continue
                q = m//int(cfg["quarter_length"])+1
                key = (gid,f"Q{q} - Minute {m}")
                prev = lookup.get(key)
                if counts[key]>1 or (prev and sum(usable(prev[c]) for c in columns.values())>=2):
                    continue
                h,a = point["score"]
                if h>int(float(match["home_total"])) or a>int(float(match["away_total"])):
                    continue
                row = dict(game_id=gid,game_name=match["home_team"]+" vs "+match["away_team"],
                           date=match["date"][:10],check_time=key[1],current_score=f"{h}-{a}",
                           actual_score=match["home_total"]+"-"+match["away_total"],
                           actual_range=get_range_from_score(match["total_score"],cfg["key"]),status="COMPLETED")
                row.update({c:point["odds"].get(b,99) for b,c in columns.items()})
                fixes.setdefault(gid,{})[minute] = dict(utc=point["utc"],sec=point["sec"],original=prev.copy() if prev else None)
                if point.get("backup"):
                    fixes[gid][minute]["backup"] = True
                if prev:
                    prev.update(row)
                else:
                    rows.append(row)
                    lookup[key] = row
                updates += 1
        if updates:
            tmp = str(log)+".repair.tmp"
            with open(tmp,"w",newline="",encoding="utf8") as f:
                writer = csv.DictWriter(f,fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            audit.write_text(json.dumps(fixes),encoding="utf8")
            os.replace(tmp,log)
    return games, fixes

def add_live(log,cfg,row):
    # Do not rewrite or prune historical games while taking a live checkpoint.
    with league_lock(cfg["key"]):
        with open(log,encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = list(reader)
        if any(r["game_id"]==row["game_id"] and r["check_time"]==row["check_time"] for r in rows):
            return
        tmp = str(log)+".live.tmp"
        with open(tmp,"w",newline="",encoding="utf8") as f:
            writer = csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            writer.writerow(row)
        os.replace(tmp,log)
