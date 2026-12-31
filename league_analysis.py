"""Read-only discovery statistics with a frozen baseline and a prospective embargo."""
from pathlib import Path
import json
import pandas as pd
from league_config import LEAGUE_CONFIGS, get_range_from_score

ROOT = Path(__file__).parent / "research_563"
PLAN = json.loads((ROOT/"test_plani.json").read_text(encoding="utf8"))
END = pd.Timestamp(PLAN["end_exclusive_tr"])
NAMES = {"nba":"NBA 2K26","nba2k27":"NBA 2K27","euro":"EuroLeague"}

def rank(odds):
    ranked=sorted((v,b) for b,v in odds.items() if 1.001<v<85)
    if len(ranked)<2:return None,None
    first=ranked[0][1] if ranked[0][0]!=ranked[1][0] else None
    second=ranked[1][1] if first and (len(ranked)==2 or ranked[1][0]!=ranked[2][0]) else None
    return first,second
def new_games(lg, matches, logs):
    c = LEAGUE_CONFIGS[lg]
    stamps = pd.to_datetime(matches.date,format="%Y-%m-%d %H:%M",errors="coerce")
    # Only unambiguous match start times after the entire protected interval.
    keep = (stamps >= END) & ~matches.game_id.duplicated(False) & matches.game_id.notna()
    matches = matches[keep & matches.total_score.notna()].set_index("game_id")
    logs = logs[logs.game_id.isin(matches.index)]
    logs = logs[~logs.duplicated(["game_id","check_time"],False)]
    n=c["decision_min"]
    names=list(c["barem_odd_cols"])
    records=[]
    for _,r in logs[logs.check_time.eq(f"Q3 - Minute {n}")].iterrows():
        if r.game_id not in matches.index:continue
        odds={b:r[col] for b,col in c["barem_odd_cols"].items()}
        if sum(1.001<v<85 for v in odds.values())<2:continue
        m=matches.loc[r.game_id]
        f,s=rank(odds)
        act=get_range_from_score(m.total_score,lg)
        if m.home_total+m.away_total!=m.total_score or (pd.notna(r.actual_range) and act!=r.actual_range):continue
        try:
            h,a=map(int,r.current_score.split("-"))
        except (ValueError,AttributeError):
            continue
        valid=all(sum(m[f"{side}_q{i}"] for i in range(1,5))+m["ot_"+side]==m[side+"_total"] for side in ["home","away"])
        q3=m.home_q3+m.away_q3
        q4=m.home_q4+m.away_q4
        reg=sum(m[f"{side}_q{i}"] for i in range(1,5) for side in ["home","away"])
        def hit(b):return int(b==act) if b else None
        records.append(dict(lig=NAMES[lg],id=r.game_id,tarih=m.date,donem="10 Oca sonrası",
            f1=f,f2=s,oran=odds.get(f),sonuc=act,bir=hit(f),iki=hit(s),kapali=hit(f) if f in names[1:-1] else None,
            yon=names.index(act)-names.index(f) if f else None,fark=abs(h-a),toplam=m.total_score,
            lider=int((h-a)*(m.home_total-m.away_total)>0) if h!=a else None,
            q3=q3 if valid else None,q4=q4 if valid else None,degisim=q4-q3 if valid else None,
            uzatma=m.is_ot,ek=m.ot_home+m.ot_away,degisti=int(get_range_from_score(reg,lg)!=act) if valid else None,
            ev=m.home_team,deplasman=m.away_team,ev_sayi=m.home_total,dep_sayi=m.away_total,
            ev_q4=m.home_q4 if valid else None,dep_q4=m.away_q4 if valid else None))
    return pd.DataFrame(records)

def combine(lg, matches, logs):
    base = pd.read_csv(ROOT/"kesif.csv")
    extra = new_games(lg,matches,logs)
    original = base[base.lig.eq(NAMES[lg])].copy()
    if extra.empty:
        return original
    extra = extra[~extra.id.isin(base.id)].copy()
    extra["grup"] = pd.cut(extra.fark,[-1,5,10,15,999],labels=["0–5","6–10","11–15","16+"])
    return pd.concat([original,extra],ignore_index=True)


def movement_rows(lg, games, index):
    n = LEAGUE_CONFIGS[lg]["decision_min"]
    for r in games.itertuples():
        points = index.get(r.id,{}).get("minutes",{})
        for m in range(1,n+1):
            prev = points.get(str(m-1),{}).get("first")
            cur = points.get(str(m),{}).get("first")
            if not prev or not cur:
                continue
            old,_ = rank(prev["odds"])
            new,_ = rank(cur["odds"])
            if not old or not new:
                continue
            price = cur["odds"].get(old)
            yield dict(id=r.id,dakika=m,yeni=new,degisti=int(old!=new),isabet=int(new==r.sonuc),
                       fark=price-prev["odds"][old] if price else None)


def percent(s):
    n=s.count()
    return f"%{100*s.mean():.1f}".replace(".",",") if n else "—"


def rate(s):
    return f"{int(s.sum())}/{s.count()} · {percent(s)}" if s.count() else "—"


def avg(s):
    return f"{s.mean():.1f}".replace(".",",") if s.count() else "—"


def interval(s):
    n,p=s.count(),s.mean()
    if not n:
        return "—"
    z=1.96
    center=(p+z*z/(2*n))/(1+z*z/n)
    delta=z*(p*(1-p)/n+z*z/(4*n*n))**0.5/(1+z*z/n)
    return f"%{100*(center-delta):.1f} – %{100*(center+delta):.1f}".replace(".",",")
