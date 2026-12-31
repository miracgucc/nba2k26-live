"""Read-only monitor for the three GitHub collectors."""
from html import escape
import io
import json
import time
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from check_health import stale
from active_period import START,REMOVED
from history_archive import combined_results
from league_config import LEAGUE_CONFIGS

st.set_page_config(page_title="CyberLeague | Basketbol", page_icon="🏀", initial_sidebar_state="collapsed", layout="wide")
ROOT = "https://raw.githubusercontent.com/miracgucc/nba2k26-live/"
TR = timezone(timedelta(hours=3))


@st.cache_data(ttl=25)
def revision():
    try:
        ref = subprocess.check_output(
            ["git","ls-remote","https://github.com/miracgucc/nba2k26-live.git","refs/heads/live-data"],
            timeout=6,stderr=subprocess.DEVNULL,text=True)
        return ref.split()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return "live-data"


@st.cache_data(ttl=40, max_entries=36)
def load_file(name, rev):
    response = requests.get(ROOT + rev + "/" + name, timeout=8)
    response.raise_for_status()
    return response.content


BASE = Path(__file__).parent
names = {"nba":"NBA 2K26","nba2k27":"NBA 2K27","euro":"EuroLeague"}
css = (BASE / "classic.css").read_text(encoding="utf8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
st.markdown("""<div class="mast"><div class="emblem"></div><div><div class="brand">Cyber<span>League</span></div>
<div class="tagline">BASKETBOL &nbsp; / &nbsp; VERİ PANELİ</div></div><div class="court"><i></i></div>
<div class="zone">Türkiye saati<br><strong>UTC +3</strong></div></div>""",unsafe_allow_html=True)
with st.container(key="leagues"):
    league = st.radio("Lig", list(names),format_func=names.get,horizontal=True,label_visibility="collapsed")
cfg = LEAGUE_CONFIGS[league]
with st.container(key="sections"):
    page = st.radio("Bölüm", ["Canlı takip","Maç sonuçları","Geçmiş sonuçlar","Dakika kayıtları","Analizler","Bağımsız test"],horizontal=True,label_visibility="collapsed")
with st.container(key="tools"):
    a,b,c,e = st.columns([4,2,1.8,1.6],vertical_alignment="center")
    search = a.text_input("Takım ara",placeholder="Takım ara",label_visibility="collapsed").strip().casefold() if page!="Bağımsız test" else ""
    only = b.toggle("Açık oranlar") if page=="Canlı takip" else False
    if c.toggle("Koyu tema",key="night"):
        st.markdown('<span id="night-mode"></span>',unsafe_allow_html=True)
    refresh=e.button("Yenile")
if refresh:
    revision.clear()
    load_file.clear()


def eligible(matches, logs):
    odds = logs[list(cfg["barem_odd_cols"].values())].apply(pd.to_numeric,errors="coerce")
    valid = ((odds > 1.001) & (odds < 85)).sum(axis=1) >= 2
    valid &= logs.check_time.eq(f"Q3 - Minute {cfg['decision_min']}")
    valid &= logs.game_id.isin(matches.loc[matches.total_score.notna(),"game_id"])
    return logs.loc[valid,"game_id"].nunique()


def card(g):
    pre=g["status"]=="PRE_GAME"
    secs=g.get("elapsed_sec",0)
    clock=f"{secs//60:02}:{secs%60:02}" + (" • tahmini" if g.get("clock_source")=="estimated" else "")
    periods=[] if pre else list(g["completed_quarters"])+[g["live_q_score"].split("-")]
    width=max(4,len(periods))
    header="".join(f"<span>{'Q'+str(i+1) if i<4 else 'UZ'}</span>" for i in range(width))
    lines=""
    for i,side in enumerate(("home","away")):
        team=g["team_"+side].replace(" (cyber)","")
        initials="".join(word[0] for word in team.split()[:3]).upper()
        scores="".join(f'<span>{escape(str(periods[j][i])) if j<len(periods) else "·"}</span>' for j in range(width))
        total="—" if pre else int(g[side+"_score"])
        lines+=f'<div class="team"><b>{escape(initials)}</b>{escape(team)}</div>{scores}<strong>{total}</strong>'
    boxes=""
    for label in cfg["barem_odd_cols"]:
        value=g["odds"].get(label)
        price=f"{value:.2f}".replace(".",",") if value else "—"
        label=label.replace("160 Or Less","≤ 160").replace("131'den Az","≤ 130").replace("170'den Fazla","171+")
        boxes+=f'<div class="{"priced" if value else "empty"}"><small>{escape(label)}</small><b>{price}</b></div>'
    state="Başlamadı" if pre else f"Q{int(g['quarter'])} &nbsp; / &nbsp; {clock}"
    grid="six" if league=="euro" else "nine"
    market=f'<div class="prices {grid}">{boxes}</div>' if g["odds"] else ""
    st.markdown(f"""<article class="game"><div class="gamehead"><b class="{"waiting" if pre else "playing"}">{state}</b><span>{len(g["odds"])} açık oran &nbsp; · &nbsp; {escape(g["game_id"])}</span></div>
<div class="board" style="--periods:{width}"><div class="teamslabel">TAKIM</div>{header}<span>SKOR</span>{lines}</div>{market}</article>""",unsafe_allow_html=True)


def archive(df,key,limit):
    data=df.copy()
    if key=="matches":
        data=data.sort_values("date",ascending=False)
        for side in ("home","away"):
            data[side+"_team"]=data[side+"_team"].str.replace(" (cyber)","",regex=False)
        result=pd.DataFrame({"Tarih":data.date,"Ev sahibi":data.home_team,"Skor":data.home_total.astype(str)+" – "+data.away_total.astype(str),
                             "Deplasman":data.away_team,"Toplam":data.total_score})
        for i in range(1,5):
            result[f"Q{i}"]=data[f"home_q{i}"].astype(str)+" – "+data[f"away_q{i}"].astype(str)
        result["Uzatma"]=data.is_ot.map({0:"—",1:"Var"})
    else:
        data["minute"]=data.check_time.str.extract(r"Minute (\d+)",expand=False).astype(float)
        data=data.sort_values(["date","game_id","minute"],ascending=False)
        result=pd.DataFrame({"Tarih":data.date,"Maç":data.game_name.str.replace(" (cyber)","",regex=False).str.replace(" vs "," – ",regex=False),
                             "Süre":data.check_time.str.replace(" - Minute "," · ",regex=False),"Skor":data.current_score})
        for label,col in cfg["barem_odd_cols"].items():
            result[label.replace("160 Or Less","≤ 160")]=data[col].replace(99,float("nan"))
        result["Sonuç"]=data.actual_score
    result["Maç kodu"]=data.game_id
    if limit!="Tümü":
        result=result.head(limit)
    st.dataframe(result,hide_index=True,height=min(540,40+36*len(result)))


def health_panel(rev):
    try:
        report = json.loads(load_file("observations/quality.json",rev))
        quality = report["leagues"][league]
    except (requests.RequestException, ValueError, KeyError):
        st.warning("Veri kalitesi raporu alınamadı.")
        return
    now = time.time()
    labels = {"publisher":"GitHub yayını"}
    for lg, title in names.items():
        labels[lg] = title
        labels[lg+"_results"] = title+" sonuçları"
    errors = stale(report, now)
    if errors:
        st.error("Geciken akışlar · "+" · ".join(labels[k] for k in errors))
    workers = report["workers"]
    def age(key):
        item = workers.get(key,{})
        if item.get("error"):
            return "Yeniden deneniyor"
        return f"{max(0,int(now-item['ok']))} sn önce" if item.get("ok") else "Bekleniyor"
    st.caption(f"Son başarılı tarama {age(league)} · Sonuç kontrolü {age(league+'_results')} · "
               f"Sonuç bekleyen {len(quality['awaiting_result'])} maç")
    with st.expander("Günlük veri kalitesi ve eksik kayıtlar"):
        if "tracking" in quality:
            st.markdown("**7 günlük izleme · 1–7 Ocak 2027**")
            if quality["tracking"]:
                st.dataframe(pd.DataFrame(quality["tracking"]).rename(columns={
                    "stationary":"Sabit saat","jump":"Saat atladı","reverse":"Saat geriledi"}),hide_index=True)
            st.caption("Tam, üç kritik dakikada yeterli oran bulunan maç sayısıdır. Kilit ve eksik nedenleri dakika bazındadır. Sabit saat oyun duraklaması da olabilir.")
        daily = []
        st.caption("Aktif maç ve dakika arşivi 21 Aralık 2026’dan itibaren gösterilir.")
        for day,d in sorted(quality["days"].items(),reverse=True):
            if day < START:
                continue
            total = d["total"]
            daily.append({"Tarih":day,"Biten":total,"Kullanılabilir":d["covered"],
                          "Kullanılabilir %":round(100*d["covered"]/total,1),
                          "Kapanış taraması %":round(100*d["scanned"]/total,1) if day>"2026-12-22" and "scanned" in d else None,
                          "Taranmayan kapanış":total-d["scanned"] if day>"2026-12-22" and "scanned" in d else None,
                          "Tarandı, oran yetersiz":d.get("insufficient_close") if day>"2026-12-22" else None,
                          "Onarılan dakika":sum(len(x["fixed"]) for x in d.get("details",[]))})
        st.dataframe(pd.DataFrame(daily),hide_index=True)
        st.caption("Tarama yüzdesi son 34 saniyede saatli gözlem bulunan maçları gösterir. Ham arşiv 22 Aralık içinde başladığından önceki ve kısmi günler için hesaplanmaz. Kullanılabilirlik için en az iki geçerli kapanış oranı gerekir.")
        if daily:
            day = st.selectbox("İncelenecek gün", [d["Tarih"] for d in daily],key=league+"_day")
            d = quality["days"][day]
            def clock(sec):
                return "—" if sec is None else f"{sec//60:02}:{sec%60:02}"
            def mins(items):
                return ", ".join(map(str,items)) or "—"
            if d.get("details"):
                summary = pd.DataFrame([{"Maç":x["id"],"Durum":x["reason"],
                    **{f"{m}. dk":s["status"]+(f" · {s['scans']} tarama" if s["scans"] is not None else "") for m,s in x.get("slots",{}).items()},
                    "Saat kontrolü":", ".join(
                        {"jump":"Sıçrama","stationary":"Sabit","reverse":"Gerileme"}.get(k,k)+" · "+
                        {"agree":"Uyumlu","disagree":"Farklı","unavailable":"İkinci saat yok"}.get(v,v)
                        for k,v in x.get("alerts",{}).items()) or "—",
                    "Skor notu":"Q2 başlangıç tekrarı hariç tutuldu" if x.get("q2_isolated") else "—",
                    "Son geçerli oran saati":clock(x["last"]),"İlk yetersiz gözlem":clock(x["closed"]),
                    "Eksik kritik dakikalar":mins(x["gaps"]),
                    "Onarılan dakikalar":mins(x["fixed"])} for x in d["details"]])
                st.dataframe(summary,hide_index=True)
                st.caption("Saatler maç süresidir. İlk yetersiz gözlem, son geçerli orandan sonraki ilk yetersiz taramadır. Kesin kapanış anı bilinmez. Erken oranlar kapanış yerine kullanılmaz.")
                st.download_button("Günlük raporu indir",summary.to_csv(index=False).encode("utf-8-sig"),
                                   f"{league}-{day}.csv","text/csv",key=league+"_quality")
            else:
                st.caption("Ayrıntılı rapor henüz yayımlanmadı.")
        if quality["awaiting_result"]:
            st.write("Sonuç bekleyenler · "+", ".join(quality["awaiting_result"]))


@st.cache_data
def historical_data(lg):
    return pd.read_csv(BASE/"history_2026"/f"{lg}.csv")


def historical_panel():
    history=historical_data(league)
    st.subheader(f"{names[league]} · Geçmiş sonuçlar")
    cache_key=f"historical_snapshot_{league}"
    try:
        current=pd.read_csv(io.BytesIO(load_file(cfg["files"]["matches_cloud"],revision())))
        data=combined_results(league,history,current)
        checked=datetime.now(TR).strftime("%d.%m.%Y %H:%M:%S")
        st.session_state[cache_key]=(data,checked)
    except (requests.RequestException,ValueError,UnicodeError):
        data,checked=st.session_state.get(cache_key,(history,None))
        st.warning("Güncel sonuçlar alınamadı. "+("Son başarılı görünüm korunuyor." if checked else
                   "Yalnızca 20 Aralık 2026 sonuna kadarki arşiv gösteriliyor."))
    st.caption(f"1 Ocak 2026’dan itibaren · Türkiye saati · Son kontrol {checked or '—'} · "
               "Bu sekme açıkken yeni sonuçlar 30 saniyede bir kontrol edilir.")
    st.caption(f"İlk kayıt {data.date.min()} · Son kayıt {data.date.max()} · "
               f"Kayıt bulunan gün {data.date.str[:10].nunique()}. Kayıtsız günler için maç sayısı bilinmiyor.")
    aliases=pd.read_csv(BASE/"history_2026"/"aliases.csv")
    aliases=aliases[aliases.league==league]
    if not aliases.empty:
        with st.expander(f"Çift sayımı önlemek için ayrılan kayıtlar · {len(aliases)}"):
            st.caption("Aynı gün, aynı takımlar, aynı çeyrek ve maç skorları için en erken saat kullanıldı. "
                       "Farklı kodlu olası tekrarlar aşağıda korunuyor.")
            st.dataframe(aliases[["date","game_id","kept_id"]].rename(columns={
                "date":"Alternatif saat","game_id":"Ayrılan kod","kept_id":"Arşivdeki kod"}),hide_index=True)
    months=["Ocak","Şubat","Mart","Nisan","Mayıs","Haziran","Temmuz","Ağustos","Eylül","Ekim","Kasım","Aralık"]
    a,b=st.columns(2)
    periods=sorted(data.date.str[:7].unique(),reverse=True)
    month=a.selectbox("Ay",["Tümü"]+periods,key=league+"_history_month",
                      format_func=lambda x:x if x=="Tümü" else f"{months[int(x[5:7])-1]} {x[:4]}")
    team=b.selectbox("Takım",["Tümü"]+sorted(set(data.home_team)|set(data.away_team)),
                     format_func=lambda x:x.replace(" (cyber)",""),key=league+"_history_team")
    if month!="Tümü":
        data=data[data.date.str[:7]==month]
    if team!="Tümü":
        data=data[(data.home_team==team)|(data.away_team==team)]
    if search:
        data=data[(data.home_team+" "+data.away_team).str.casefold().str.contains(search,regex=False)]
    if data.empty:
        st.info("Seçilen dönem ve takım için sonuç kaydı yok.")
        return
    stats=[("Maç",f"{len(data):,}".replace(",",".")),("Ortalama toplam",f"{data.total_score.mean():.1f}"),
           ("Ortalama fark",f"{data.margin.abs().mean():.1f}"),("Uzatmalı maç",int(data.is_ot.sum()))]
    tiles="".join(f'<div><small>{label}</small><b>{value}</b></div>' for label,value in stats)
    st.markdown(f'<div class="tiles">{tiles}</div>',unsafe_allow_html=True)
    with st.expander("Aylık dağılım ve çeyrek ortalamaları"):
        summary=data.assign(Ay=data.date.str[:7],**{f"Q{i}":data[f"home_q{i}"]+data[f"away_q{i}"] for i in range(1,5)})
        table=summary.groupby("Ay").agg({"game_id":"size","Q1":"mean","Q2":"mean","Q3":"mean","Q4":"mean",
                                         "total_score":"mean","is_ot":"sum"}).round(1)
        st.dataframe(table.rename(columns={"game_id":"Maç","total_score":"Ort. toplam","is_ot":"Uzatma"}))
        st.caption("Çeyrekler iki takımın sayı toplamıdır. Maç ortalamasına uzatmalar dahildir.")
    limit=st.radio("Son kayıtlar",[25,100,500,"Tümü"],horizontal=True)
    archive(data,"matches",limit)
    st.download_button("Seçili geçmiş sonuçları indir · CSV",data.to_csv(index=False).encode("utf-8-sig"),
                       f"{league}_gecmis.csv","text/csv")


@st.fragment(run_every=30)
def dashboard():
    if page=="Geçmiş sonuçlar":
        historical_panel()
        return
    if page=="Bağımsız test":
        from evaluation_ui import render
        render(league,revision,load_file)
        return
    rev = revision()
    if rev == "live-data":
        st.caption("GitHub önbelleği nedeniyle sayaçlar gecikebilir.")
    if page=="Analizler":
        from analysis_ui import render
        render(league,rev,load_file,search)
        return
    frames = {}
    for key in ["matches","log"]:
        try:
            frame = pd.read_csv(io.BytesIO(load_file(cfg["files"][key+"_cloud"],rev)))
            frames[key] = frame[(frame["date"].astype(str).str[:10]>=START)
                                & ~frame["game_id"].isin(REMOVED[league])].copy()
        except (requests.RequestException,ValueError):
            st.warning("Arşiv dosyası alınamadı.")
    scan = None
    status = "Tarama alınamadı"
    try:
        scan = json.loads(load_file(f"observations/{league}/latest.json",rev))
        stamp = datetime.fromisoformat(scan["observed_utc"])
        status = f"Son tarama {stamp.astimezone(TR):%d.%m %H:%M:%S} TSİ · {scan['scan_ms']} ms"
        if (datetime.now(timezone.utc)-stamp).total_seconds()>120:
            st.warning("Son tarama iki dakikadan eski.")
    except (requests.RequestException, ValueError, KeyError):
        st.warning(status)
        scan = None
    fresh=scan is not None and (datetime.now(timezone.utc)-stamp).total_seconds()<=120
    st.markdown(f'<div class="headline"><div>{names[league]} <span>/ {page}</span></div><small class="{"fresh" if fresh else "late"}">{status}</small></div>',unsafe_allow_html=True)
    games = scan["games"] if scan else []
    count = eligible(frames["matches"],frames["log"]) if len(frames)==2 else None
    stats = [("Canlı maç",sum(g["status"]!="PRE_GAME" for g in games) if scan else "—"),
             ("Arşiv",len(frames["matches"]) if "matches" in frames else "—"),
             ("Dakika kaydı",len(frames["log"]) if "log" in frames else "—"),
             ("Kullanılabilir maç",f"{count} / 1.000" if count is not None else "—")]
    tiles="".join(f'<div><small>{label}</small><b>{value}</b></div>' for label,value in stats)
    st.markdown(f'<div class="tiles">{tiles}</div>',unsafe_allow_html=True)
    st.caption(f"Kullanılabilir maçlar için Q3’te {cfg['decision_min']}. dakika kaydı, en az iki geçerli oran ve kesin sonuç aranır.")
    if page=="Canlı takip":
        visible = [g for g in games if search in (g["team_home"]+" "+g["team_away"]).casefold() and (not only or g["odds"])]
        if not visible and scan:
            st.info("Filtreye uyan maç yok." if games else "Bu taramada aktif maç bulunmadı.")
        for g in sorted(visible,key=lambda item:item["status"]=="PRE_GAME"):
            card(g)
        health_panel(rev)
        return
    key = "matches" if page=="Maç sonuçları" else "log"
    if key in frames:
        df = frames[key]
        df = df[[c for c in df if not c.startswith("model_") and c not in {"highest_prob_range","value_range","best_cluster_name","best_cluster_prob"}]]
        if search:
            teams = df.game_name if key=="log" else df.home_team+" "+df.away_team
            df = df[teams.str.casefold().str.contains(search,regex=False,na=False)]
        limit = st.radio("Son kayıtlar",[10,25,50,"Tümü"],horizontal=True)
        if df.empty:
            st.info("Eşleşen kayıt bulunamadı.")
        else:
            archive(df,key,limit)
        st.download_button("Tüm eşleşmeleri indir · CSV",df.to_csv(index=False).encode("utf-8-sig"),cfg["files"][key+"_cloud"],"text/csv")
    health_panel(rev)

dashboard()
