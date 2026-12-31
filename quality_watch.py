"""Only clock, capture and availability metadata. No settlement or prediction inputs."""
from datetime import date,timedelta

_clocks = {}


def clock_check(lg, gid, sec, now, alternate=None):
    state = _clocks.setdefault(lg,{})
    if len(state)>128:
        state.pop(next(iter(state)))
    prev, changed, seen = state.get(gid,(sec,now,now))
    flag = None
    if sec < prev:
        flag = "reverse"
    elif sec-prev > max(35, 2*(now-seen)+10):
        flag = "jump"
    elif sec == prev and now-changed >= 35:
        flag = "stationary"
    state[gid] = (sec,changed if sec == prev else now,now)
    if not flag:
        return {}
    check = "unavailable"
    if isinstance(alternate,(int,float)) and alternate>0:
        check = "agree" if abs(alternate-sec)<=5 else "disagree"
    return dict(clock_alert=flag,clock_check=check)


def count_scan(info,cfg,g,sec):
    n = cfg["decision_min"]
    m = sec//60
    if g.get("quarter")==3 and g.get("clock_alert"):
        alerts = info.setdefault("alerts",{})
        key = g["clock_alert"]
        if alerts.get(key)!="disagree":
            alerts[key] = g.get("clock_check","unavailable")
    if not n-2<=m<=n or (m==n and sec%60<26):
        return
    slot = info.setdefault("slots",{}).setdefault(str(m),dict(scans=0,locked=0,valid=0))
    slot["scans"] += 1
    slot["locked"] += int(bool(g.get("locked_count")))
    return slot


def describe(info,n,gaps,fixes,monitored=False):
    out = {}
    for m in range(n-2,n+1):
        key = str(m)
        slot = info.get("slots",{}).get(key,{})
        if m not in gaps:
            label = "Yedek" if fixes.get(key,{}).get("backup") else "Geçerli"
        elif slot.get("valid"):
            label = "Kayıt kontrolü"
        elif slot.get("bad"):
            label = "Skor doğrulanamadı"
        elif slot.get("locked"):
            label = "Kilit gözlendi"
        elif slot.get("scans"):
            label = "Oran yetersiz"
        else:
            label = "Tarama yok" if monitored or info.get("slots") else "Tarama belirsiz"
        out[key] = dict(status=label,scans=slot.get("scans",0 if monitored else None))
    return out


def daily(days,n):
    totals = []
    for i in range(7):
        day = (date(2027,1,1)+timedelta(days=i)).isoformat()
        if day not in days:
            continue
        xs = days[day]["details"]
        row = {"Tarih":day,"Maç":len(xs),"Tam":sum(not x["gaps"] for x in xs),
               "Kapanış":sum(n not in x["gaps"] for x in xs),
               "Skor kontrolü":sum(x["reason"]=="Skor kontrolü gerekli" for x in xs),
               "Saat uyarısı":sum(bool(x.get("alerts")) for x in xs),
               "Akış farkı":sum("disagree" in x.get("alerts",{}).values() for x in xs)}
        for m in range(n-2,n+1):
            row[f"{m}. dk taranan"] = sum(x["slots"][str(m)]["scans"]>0 for x in xs)
            row[f"{m}. dk geçerli"] = sum(m not in x["gaps"] for x in xs)
        for alert in ("stationary","jump","reverse"):
            row[alert] = sum(alert in x["alerts"] for x in xs)
        for label in ("Tarama yok","Tarama belirsiz","Kilit gözlendi","Oran yetersiz","Yedek","Skor doğrulanamadı","Kayıt kontrolü"):
            row[label] = sum(s["status"]==label for x in xs for s in x.get("slots",{}).values())
        totals.append(row)
    return totals
