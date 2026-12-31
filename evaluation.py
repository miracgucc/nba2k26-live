"""Fixed comparison, with no access to the live archive before the embargo ends."""
import hashlib
import io
import json
from datetime import datetime, timezone, timedelta
import pandas as pd
from league_analysis import NAMES, ROOT, LEAGUE_CONFIGS, rank, movement_rows, get_range_from_score

TR = timezone(timedelta(hours=3))
START = datetime(2026,12,27,tzinfo=TR)
END = datetime(2027,1,10,tzinfo=TR)
EXPECTED = {"NBA 2K26":464,"NBA 2K27":454,"EuroLeague":423}


def unlocked():
    return datetime.now(TR) >= END


def registry():
    data=(ROOT/"rules_v1.csv").read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(data).hexdigest()!=FINGERPRINT:
        raise ValueError("Koşul dosyası değişmiş.")
    frame=pd.read_csv(io.BytesIO(data))
    if frame.groupby("lig").size().to_dict()!=EXPECTED or not frame.key.is_unique:
        raise ValueError("Koşul listesi eksik.")
    return frame


def lower(b):
    if "Less" in b or "Az" in b:return -1
    if "Fazla" in b or "+" in b:return 999
    return int(b.split("-")[0])


def masks(g):
    f=g.fark
    o=g.oran
    up=g.f2.fillna("0").map(lower)>g.f1.map(lower)
    rules={
    "Skor":{"0–5 fark":f<=5,"6–10 fark":f.between(6,10),"11–15 fark":f.between(11,15),"16+ fark":f>=16,"6–15 fark":f.between(6,15),"6+ fark":f>=6,"0–10 fark":f<=10,"11+ fark":f>=11},
    "Oran":{"F1 <1,85":o<1.85,"F1 1,85–2,10":(o>=1.85)&(o<2.1),"F1 2,10–2,30":(o>=2.1)&(o<2.3),"F1 2,30–2,50":(o>=2.3)&(o<2.5),"F1 ≥2,50":o>=2.5,"F1 <2,10":o<2.1,"F1 ≥2,10":o>=2.1,"F1 <2,30":o<2.3,"F1 ≥2,30":o>=2.3},
    "Yön":{"F2 aşağıda":g.f2.notna()&~up,"F2 yukarıda":up},
    "Geçiş":{"Favori sabit":g.switch==0,"Favori değişti":g.switch==1,"Önceki fiyat düştü":g.delta<0,"Önceki fiyat düşmedi":g.delta>=0,"Son favori korundu":g.yeni==g.f1,"Son favori değişti":g.yeni.notna()&(g.yeni!=g.f1)}}

    return {label:mask for family in rules.values() for label,mask in family.items()}

FINGERPRINT = "9fc0980fdeaf4e8eed7380d20644df6bc244fe6e4fdc373d5810f70123003f09"


def score(lg, g):
    rules=registry()
    rules=rules[rules.lig==NAMES[lg]]
    tests=masks(g)
    targets={}
    for target,hit in [("F1","bir"),("F2","iki")]:
        eligible=g[target.lower()].fillna("").astype(str).str.fullmatch(r"\d+-\d+")
        targets[target]=(eligible,g[hit].eq(1))
    results={}
    for r in rules.itertuples():
        chosen,hit=targets[r.hedef]
        if r.kosul!="Tümü":
            for part in r.kosul.split(" + "):
                chosen=chosen & tests[part]
        results[r.key]=[int(chosen.sum()),int((chosen & hit).sum())]
    return results


def prepare(lg, matches, logs, index):
    cfg=LEAGUE_CONFIGS[lg]
    minute=cfg["decision_min"]
    dates=pd.to_datetime(matches.date,format="%Y-%m-%d %H:%M",errors="coerce")
    selected=matches.loc[(dates>=START.replace(tzinfo=None)) & (dates<END.replace(tzinfo=None))]
    selected=selected.drop_duplicates("game_id",keep=False).set_index("game_id")
    selected=selected[~selected.index.isin(pd.read_csv(ROOT/"kesif.csv",usecols=["id"]).id)]
    close=logs[logs.check_time.eq(f"Q3 - Minute {minute}")].drop_duplicates("game_id",keep=False)
    rows=[]
    for _,r in close[close.game_id.isin(selected.index)].iterrows():
        m=selected.loc[r.game_id]
        try:
            odds={b:float(r[col]) for b,col in cfg["barem_odd_cols"].items()}
            h,a=map(int,r.current_score.split("-"))
            if min(h,a)<0 or h>m.home_total or a>m.away_total or m.total_score!=m.home_total+m.away_total:
                continue
        except (ValueError,TypeError,AttributeError):
            continue
        f,s=rank(odds)
        if not f:
            continue
        actual=get_range_from_score(m.total_score,lg)
        if pd.notna(r.actual_range) and actual!=r.actual_range:
            continue
        rows.append(dict(id=r.game_id,f1=f,f2=s,oran=odds[f],fark=abs(h-a),sonuc=actual,
                         bir=int(actual==f),iki=int(actual==s)))
    g=pd.DataFrame(rows,columns=["id","f1","f2","oran","fark","sonuc","bir","iki"])
    changes={r["id"]:r for r in movement_rows(lg,g,index) if r["dakika"]==minute}
    for col,name in [("switch","degisti"),("delta","fark"),("yeni","yeni")]:
        g[col]=g.id.map({gid:r[name] for gid,r in changes.items()})
    return g,len(selected)


def evaluate(lg, load):
    if not unlocked():
        raise PermissionError("Test kilitli")
    files=LEAGUE_CONFIGS[lg]["files"]
    matches,logs=[pd.read_csv(io.BytesIO(load(files[k+"_cloud"]))) for k in ("matches","log")]
    index={}
    start=START.astimezone(timezone.utc).date()
    end=END.astimezone(timezone.utc).date()
    for day in pd.date_range(start,end):
        name=f"observations/{lg}/{day:%Y-%m-%d}.minutes.json"
        index.update(json.loads(load(name))["games"])
    games,total=prepare(lg,matches,logs,index)
    return dict(total=total,eligible=len(games),movement=int(games.switch.count()),rules=score(lg,games))


def comparison(lg, report=None):
    rows=registry()
    rows=rows[rows.lig==NAMES[lg]].copy()
    rows["base"]=100*rows.isabet/rows.n
    rows["main"]=(rows.n>=30)&(rows.ilk_n>=10)&(rows.son_n>=10)
    if report is not None:
        if not unlocked():
            raise PermissionError("Test kilitli")
        if set(report["rules"])!=set(rows.key):
            raise ValueError("Eksik sonuç")
        pairs=rows.key.map(report["rules"])
        rows["test_n"]=pairs.map(lambda p:p[0])
        rows["test_h"]=pairs.map(lambda p:p[1])
        if not ((rows.test_h>=0)&(rows.test_h<=rows.test_n)&(rows.test_n<=report["eligible"])).all():
            raise ValueError("Geçersiz sonuç")
        n=rows.test_n.where(rows.test_n>0)
        p=rows.test_h/n
        rows["test"]=100*p
        rows["diff"]=rows.test-rows.base
        z=1.96
        mid=(p+z*z/(2*n))/(1+z*z/n)
        w=z*(p*(1-p)/n+z*z/(4*n*n))**0.5/(1+z*z/n)
        rows["low"]=100*(mid-w)
        rows["high"]=100*(mid+w)
    return rows
