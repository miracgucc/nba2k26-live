"""Offline import of completed results. No live observations or model inputs."""
import csv
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from active_period import START,REMOVED
from league_config import LEAGUE_CONFIGS

FIRST = date(2026,1,1)
END = date.fromisoformat(START)
TR = timezone(timedelta(hours=3))
ROOT = Path(__file__).resolve().parent/"history_2026"


def combined_results(lg,history,current):
    """Read-only view. Keep live coverage and the frozen study independent."""
    import pandas as pd
    required = {"date","game_id","home_team","away_team","home_total","away_total",
                "total_score","margin","is_ot"} | {f"{s}_q{i}" for s in ("home","away") for i in range(1,5)}
    if not required.issubset(current.columns):
        raise ValueError("Incomplete live result schema")
    frame=current.reindex(columns=history.columns).copy()
    frame["game_id"]=frame.game_id.astype("string").str.strip()
    frame["date"]=frame.date.astype("string").str.strip()
    for col in required-{"game_id","date","home_team","away_team"}:
        frame[col]=pd.to_numeric(frame[col],errors="coerce")
    frame=frame.dropna(subset=list(required))
    frame=frame.loc[(frame.date.str[:10]>=START) & (frame.game_id!="")
                    & ~frame.game_id.isin(REMOVED[lg]) & (frame.total_score>0)
                    & (frame.home_total+frame.away_total==frame.total_score)]
    frame=frame.drop_duplicates("game_id",keep="last")
    if not current.empty and frame.empty and not current.game_id.isin(REMOVED[lg]).all():
        raise ValueError("No complete live rows")
    for col in required-{"game_id","date","home_team","away_team"}:
        frame[col]=frame[col].astype(int)
    result=pd.concat([history.loc[history.date.str[:10]<START],frame],ignore_index=True)
    return result.drop_duplicates("game_id",keep="last").sort_values("date",ascending=False,ignore_index=True)


def windows():
    for i in range(0,(END-FIRST).days,2):
        yield FIRST+timedelta(days=i)


def normalize(lg,g):
    if str(g["champId"]) != LEAGUE_CONFIGS[lg]["champ_id"]:
        raise ValueError("league")
    stamp = datetime.fromtimestamp(g["dateStart"],TR)
    if not FIRST <= stamp.date() < END:
        return None
    if not str(g["id"]).isdigit() or not all((g.get(k) or "").strip() for k in ("opp1","opp2")):
        raise ValueError("identity")
    match = re.fullmatch(r"(\d+):(\d+)\s*\((\d+:\d+(?:,\s*\d+:\d+){3,})\)",(g["score"] or "").strip())
    if not match:
        raise ValueError("periods")
    h,a = int(match[1]),int(match[2])
    quarters = [tuple(map(int,x.split(":"))) for x in match[3].split(",")]
    if h==a or tuple(map(sum,zip(*quarters)))!=(h,a):
        raise ValueError("totals")
    if any(sum(x-y for x,y in quarters[:i]) for i in range(4,len(quarters))):
        raise ValueError("overtime")
    result = dict(game_id="CB-"+str(g["id"]),date=stamp.strftime("%Y-%m-%d %H:%M"),
                  home_team=g["opp1"].strip(),away_team=g["opp2"].strip())
    for i,(x,y) in enumerate(quarters[:4],1):
        result[f"home_q{i}"],result[f"away_q{i}"]=x,y
    result.update(ot_home=sum(x for x,y in quarters[4:]),ot_away=sum(y for x,y in quarters[4:]),
                  home_total=h,away_total=a,total_score=h+a,margin=h-a,is_ot=int(len(quarters)>4),
                  ot_periods=len(quarters)-4,winner=result["home_team" if h>a else "away_team"])
    return result


def build(lg,folder):
    unique = {}
    for day in windows():
        rows=json.loads((folder/f"{lg}{day}.json").read_bytes())
        for g in rows:
            record=normalize(lg,g)
            if record is None:
                continue
            gid=record["game_id"]
            if unique.setdefault(gid,record)!=record:
                raise ValueError(f"Conflicting game {gid}")
    return sorted(unique.values(),key=lambda r:(r["date"],r["game_id"]))


def separate_repeats(rows):
    # Keep the first timestamp. Preserve alternate IDs and times for review.
    seen,kept,aliases = {},[],[]
    for r in rows:
        key = (r["date"][:10],r["home_team"],r["away_team"],
               *(r[f"{side}_q{i}"] for i in range(1,5) for side in ("home","away")),
               r["home_total"],r["away_total"],r["ot_periods"],r["ot_home"],r["ot_away"])
        if key in seen:
            aliases.append(dict(game_id=r["game_id"],date=r["date"],kept_id=seen[key]))
        else:
            kept.append(r)
            seen[key]=r["game_id"]
    return kept,aliases


def export(folder):
    datasets={lg:build(lg,folder) for lg in LEAGUE_CONFIGS}
    ROOT.mkdir(exist_ok=True)
    all_aliases=[]
    for lg,raw in datasets.items():
        rows,aliases=separate_repeats(raw)
        all_aliases.extend(dict(league=lg,**a) for a in aliases)
        if not rows:
            raise ValueError(lg)
        path=ROOT/f"{lg}.csv"
        tmp=path.with_suffix(".tmp")
        with tmp.open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
        print(lg,len(rows),rows[0]["date"],rows[-1]["date"])
    with (ROOT/"aliases.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["league","game_id","date","kept_id"],lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_aliases)


if __name__=="__main__":
    import sys
    export(Path(sys.argv[1]))
