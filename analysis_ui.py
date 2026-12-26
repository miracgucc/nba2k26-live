"""Streamlit discovery view. Only the selected cohort reaches charts and downloads."""
import io
import json
from datetime import datetime, timezone, timedelta

import pandas as pd
import requests
import streamlit as st
from league_analysis import ROOT, END, NAMES, LEAGUE_CONFIGS, combine, movement_rows, rate, avg, interval

TR = timezone(timedelta(hours=3))


@st.cache_data(ttl=1800)
def historical_minutes(name, _rev, _load):
    return json.loads(_load(name,_rev))["games"]


def movements(lg, games, rev, load):
    x = pd.read_csv(ROOT/"oran_gecisleri.csv")
    x = x[(x.lig==NAMES[lg]) & x.id.isin(games.id)]
    extra = games[games.tarih >= str(END)[:16]]
    if extra.empty:
        return x
    index = {}
    # The daily index is keyed by UTC observation day, match times are in Türkiye.
    starts = pd.to_datetime(extra.tarih)-pd.Timedelta(hours=3)
    days = set(starts.dt.date) | set((starts+pd.Timedelta(hours=2)).dt.date)
    today = datetime.now(timezone.utc).date()
    for day in sorted(days):
        if day>today:
            continue
        name = f"observations/{lg}/{day}.minutes.json"
        try:
            if day == today:
                index.update(json.loads(load(name,rev))["games"])
            else:
                index.update(historical_minutes(name,rev,load))
        except (requests.RequestException,KeyError,ValueError):
            st.warning(f"{day} dakika arşivi alınamadı. Geçiş tablosu kısmi.")
    return pd.concat([x,pd.DataFrame(movement_rows(lg,extra,index))],ignore_index=True)


def table(columns, rows):
    st.dataframe(pd.DataFrame(rows,columns=columns.split("|")),hide_index=True)


def render(lg,rev,load,search):
    def fetch(key):
        files=LEAGUE_CONFIGS[key]["files"]
        def read(kind):
            return pd.read_csv(io.BytesIO(load(files[kind+"_cloud"],rev)))
        return combine(key,read("matches"),read("log"))

    st.subheader(f"{NAMES[lg]} · Analizler")
    st.caption("563 maçlık keşif kümesi sabit. 26 Aralık’ın kalan maçları ve 27 Aralık 2026 – 9 Ocak 2027 bağımsız testi hariç. Yeni maçlar 10 Ocak 2027 00.00 TSİ’den itibaren eklenir.")
    groups={}
    for key in NAMES:
        try:
            groups[key]=fetch(key)
        except (requests.RequestException,ValueError,KeyError):
            st.warning(f"{NAMES[key]} arşivi alınamadı. Bu lig karşılaştırmaya dahil edilmedi.")
    if lg not in groups:
        return
    st.caption(f"Son kontrol {datetime.now(TR):%H:%M:%S} TSİ · 30 saniyede bir yenilenir · Son analiz maçı {groups[lg].tarih.max()}")
    g=groups[lg]
    if search:
        g=g[(g.ev+" "+g.deplasman).str.casefold().str.contains(search,regex=False,na=False)]
        st.caption("Takım araması seçili ligdeki maçlara uygulanır. Lig karşılaştırması tüm takımları kapsar.")
    if g.empty:
        st.info("Aramayla eşleşen maç bulunamadı.")
        return
    cards=st.columns(3)
    cards[0].metric("Analiz maçı",len(g))
    cards[1].metric("10 sayılık 1. favori",rate(g.kapali))
    cards[2].metric("Ortalama toplam",avg(g.toplam))
    st.caption(f"10 sayılık birinci favori için yaklaşık %95 Wilson aralığı {interval(g.kapali)}. Tekrarlayan takımlar belirsizliği artırabilir.")
    st.markdown("#### Favoriler ve dönem karşılaştırması")
    rows=[]
    for label,a in [("Tümü",g),*g.groupby("donem",sort=False)]:
        both=a.dropna(subset=["bir","iki"])
        rows.append([label,len(a),rate(a.bir),rate(a.iki),rate(1-both.bir-both.iki),rate(a.kapali),avg(a.degisim),avg(a.toplam)])
    table("Dönem|Maç|1. favori|2. favori|Diğer|10 sayılık 1. favori|Q4 − Q3|Toplam",rows)
    st.caption("20–23 ve 24–26 Aralık keşif dönemleridir. Favoriler en düşük oran sırasındadır. Eşit fiyatlı sıralar dışarıda kalır. 10 sayılık sütunda açık uçlu aralıklar hariçtir.")
    valid=g.yon.dropna()
    table("1. favorinin altında|Aynı barem|Üstünde",[[rate(valid<0),rate(valid==0),rate(valid>0)]])
    st.markdown("#### Skor farkı ve maç sonucu")
    table("Q3 kapanış farkı|Maç|Lider kazandı|Ort. toplam|1. favori|Uzatma",
          [[k,len(a),rate(a.lider),avg(a.toplam),rate(a.bir),rate(a.uzatma)] for k,a in g.groupby("grup")])
    st.caption("Beraberlikler lider hesabından çıkarılır. Final skorları uzatma dahil.")
    table("Dönem|0–5 fark ort.|16+ fark ort.|Aradaki fark",
          [[k,avg(a[a.fark<=5].toplam),avg(a[a.fark>=16].toplam),
            avg(pd.Series([a[a.fark<=5].toplam.mean()-a[a.fark>=16].toplam.mean()]))] for k,a in g.groupby("donem",sort=False)])
    st.markdown("#### Çeyrekler ve uzatma")
    v=g.degisim.dropna()
    ot=g[g.uzatma==1]
    table("Geçerli maç|Q3 ort.|Q4 ort.|Q4 − Q3|Std. sapma|≥10 artış|≥10 düşüş",
          [[len(v),avg(g.q3),avg(g.q4),avg(v),avg(pd.Series([v.std()])),rate(v>=10),rate(v<=-10)]])
    st.caption(f"Uzatma {rate(g.uzatma)} · Uzatmayla baremi değişen {rate(ot.degisti)} · Çeyrek toplamı tutarsız {len(g)-len(v)} maç çeyrek analizine alınmadı.")
    st.markdown("#### Dakika dakika oran hareketleri")
    x=movements(lg,g,rev,load)
    n=LEAGUE_CONFIGS[lg]["decision_min"]
    if x.empty:
        st.info("Eşleşen dakika kaydı yok.")
    else:
        st.caption(f"{x.id.nunique()} maç · {len(x):,} geçiş. Ardışık dakikaların ilk geçerli fiyatları karşılaştırılır. Fiyat farkı önceki favorinin aynı baremdeki değişimidir.")
        full=st.toggle("Tüm dakikaları göster",key=lg+"_minutes")
        y=x if full else x[x.dakika>=n-2]
        table("Geçiş|Maç|Favori değişti|Oran düştü|Ort. fiyat farkı",
              [[f"{m-1} → {m}",len(a),rate(a.degisti),rate(a.fark.dropna()<0),round(a.fark.mean(),3)] for m,a in y.groupby("dakika")])
        table("Son geçiş|Yeni dakikanın favorisi tuttu",[[label,rate(x[(x.dakika==n)&(x.degisti==k)].isabet)] for k,label in enumerate(["Sabit","Değişti"])])
    st.markdown("#### Takımların sayı üretimi")
    t=pd.concat([g[[team,pts,q,"donem"]].set_axis(["takim","puan","q4","donem"],axis=1)
                 for team,pts,q in [("ev","ev_sayi","ev_q4"),("deplasman","dep_sayi","dep_q4")]])
    stats=t.groupby("takim").agg(Maç=("puan","size"),Ortalama=("puan","mean"),Sapma=("puan","std"),Q4=("q4","mean"))
    stats=stats.join(t.pivot_table(index="takim",columns="donem",values="puan",aggfunc="mean",sort=False))
    st.dataframe(stats.sort_values("Ortalama",ascending=False).round(2).rename_axis("Takım").reset_index(),hide_index=True)
    st.caption("10 maçtan küçük örneklemlerde ortalamalar daha oynaktır.")
    st.markdown("#### Ligler arası karşılaştırma")
    table("Lig|Maç|10 sayılık 1. favori|Ort. toplam|Q4 − Q3|Uzatma|Fark ve toplam korelasyonu",
          [[NAMES[k],len(a),rate(a.kapali),avg(a.toplam),avg(a.degisim),rate(a.uzatma),round(a.fark.corr(a.toplam),3)] for k,a in groups.items()])
    st.download_button("Analiz maçlarını indir",g.to_csv(index=False).encode("utf-8-sig"),lg+"_analiz.csv","text/csv")
