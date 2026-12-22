"""Read-only monitor for the three GitHub collectors."""
from html import escape
import io
import json
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from league_config import LEAGUE_CONFIGS

st.set_page_config(page_title="CyberLeague • Veri merkezi", layout="wide")
ROOT = "https://raw.githubusercontent.com/miracgucc/nba2k26-live/live-data/"
TR = timezone(timedelta(hours=3))


@st.cache_data(ttl=30, max_entries=18)
def load_file(name):
    response = requests.get(ROOT + name, params={"t": int(time.time() // 30)}, timeout=6)
    response.raise_for_status()
    return response.content


BASE = Path(__file__).parent
names = {"nba": "NBA 2K26", "nba2k27": "NBA 2K27", "euro": "Euro Pro"}
classic = st.sidebar.radio("Çalışma alanı", ["Maç merkezi", "Klasik panel"]) == "Klasik panel"
css = (BASE / "classic.css").read_text(encoding="utf8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
if classic:
    if st.sidebar.toggle("Koyu tema"):
        st.markdown('<span class="night"></span>', unsafe_allow_html=True)
    for col, key in zip(st.columns(3), names):
        if col.button(("🇪🇺 " if key == "euro" else "🏀 ") + names[key],
                      type="primary" if st.session_state.get("active","nba")==key else "secondary",
                      use_container_width=True):
            st.session_state.active = key
            st.rerun()
    league = st.session_state.get("active","nba")
else:
    st.markdown((BASE / "court_header.html").read_text(encoding="utf8"), unsafe_allow_html=True)
    league = st.radio("Lig", list(names), format_func=names.get, horizontal=True, label_visibility="collapsed")
cfg = LEAGUE_CONFIGS[league]
page = st.radio("Bölüm", ["Canlı takip","Maç sonuçları","Dakika kayıtları"], horizontal=True, label_visibility="collapsed")
a,b,c = st.columns([2,1,1])
search = a.text_input("Takım ara",placeholder="Takım ara",label_visibility="collapsed").strip().casefold()
only = b.toggle("Açık oranlar", disabled=page!="Canlı takip")
if c.button("🔄 Verileri yenile"):
    load_file.clear()


def eligible(matches, logs):
    odds = logs[list(cfg["barem_odd_cols"].values())].apply(pd.to_numeric,errors="coerce")
    valid = ((odds > 1.001) & (odds < 85)).sum(axis=1) >= 2
    valid &= logs.check_time.eq(f"Q3 - Minute {cfg['decision_min']}")
    valid &= logs.game_id.isin(matches.loc[matches.total_score.notna(),"game_id"])
    return logs.loc[valid,"game_id"].nunique()


def card(g):
    teams = escape(g["team_home"]+" vs "+g["team_away"])
    secs = g.get("elapsed_sec",0)
    clock = f"{secs//60:02}:{secs%60:02}"
    if g.get("clock_source")=="estimated":
        clock += " (tahmini)"
    quarters = [f"{h}-{a}" for h,a in g["completed_quarters"]] + [g["live_q_score"]]
    periods = " · ".join(f"Q{i} {escape(score)}" for i,score in enumerate(quarters,1))
    boxes = ""
    for label in cfg["barem_odd_cols"]:
        value = g["odds"].get(label)
        price = f"{value:.2f}" if value else "—"
        boxes += f'<div class="barem-box"><div class="b-name">{escape(label)}</div><div class="b-odd">{price}</div></div>'
    grid = "barem-grid-6" if league=="euro" else "barem-grid"
    st.markdown(f"""<div class="match-card"><div class="match-top">
<div class="teams-title">{teams}</div><div class="score-badge">{g['home_score']} – {g['away_score']}</div></div>
<div class="info-strip"><span class="info-strip-label">{clock} · {len(g['odds'])} açık oran</span>
<span class="info-strip-val">{periods}</span></div><div class="{grid}">{boxes}</div></div>""",unsafe_allow_html=True)


@st.fragment(run_every=30)
def dashboard():
    frames = {}
    for key in ["matches","log"]:
        try:
            frames[key] = pd.read_csv(io.BytesIO(load_file(cfg["files"][key+"_cloud"])))
        except (requests.RequestException,ValueError):
            st.warning("Arşiv dosyası alınamadı.")
    scan = None
    status = "Tarama alınamadı"
    try:
        scan = json.loads(load_file(f"observations/{league}/latest.json"))
        stamp = datetime.fromisoformat(scan["observed_utc"])
        status = f"Son tarama {stamp.astimezone(TR):%d.%m %H:%M:%S} TSİ · {scan['scan_ms']} ms"
        if (datetime.now(timezone.utc)-stamp).total_seconds()>120:
            st.warning("Son tarama iki dakikadan eski.")
    except (requests.RequestException, ValueError, KeyError):
        st.warning(status)
        scan = None
    if classic:
        st.markdown(f"""<div class="cmd-header"><div><div class="cmd-title">🏀 {cfg['short_name']}</div>
<div class="cmd-sub">Canlı Barem • 4 × {int(cfg['quarter_length'])} Dk • Maç Arşivi</div></div>
<div class="status-pill">{status}</div></div>""",unsafe_allow_html=True)
    else:
        st.caption(status)
    games = scan["games"] if scan else []
    count = eligible(frames["matches"],frames["log"]) if len(frames)==2 else None
    stats = [("Canlı maç",sum(g["status"]!="PRE_GAME" for g in games) if scan else "—"),
             ("Arşiv",len(frames["matches"]) if "matches" in frames else "—"),
             ("Dakika kaydı",len(frames["log"]) if "log" in frames else "—"),
             ("Kullanılabilir maç",f"{count} / 1.000" if count is not None else "—")]
    for col,(label,value) in zip(st.columns(4),stats):
        if classic:
            col.markdown(f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-val">{value}</div></div>',unsafe_allow_html=True)
        else:
            col.metric(label,value)
    st.caption(f"Kullanılabilir maçlar · Q3 {cfg['decision_min']}. dakika kaydı, en az iki geçerli oran ve maç sonucu bulunan tekil maçlar.")
    if page=="Canlı takip":
        visible = [g for g in games if search in (g["team_home"]+" "+g["team_away"]).casefold() and (not only or g["odds"])]
        if not visible and scan:
            st.info("Filtreye uyan maç yok." if games else "Bu taramada aktif maç bulunmadı.")
        for g in visible:
            card(g)
        return
    key = "matches" if page=="Maç sonuçları" else "log"
    if key in frames:
        df = frames[key]
        df = df[[c for c in df if not c.startswith("model_") and c not in {"highest_prob_range","value_range","best_cluster_name","best_cluster_prob"}]]
        if search:
            teams = df.game_name if key=="log" else df.home_team+" "+df.away_team
            df = df[teams.str.casefold().str.contains(search,regex=False,na=False)]
        limit = st.radio("Son kayıtlar",[10,25,50,"Tümü"],horizontal=True)
        st.dataframe(df.iloc[::-1].head(len(df) if limit=="Tümü" else limit),hide_index=True)
        st.download_button("CSV indir",df.to_csv(index=False).encode("utf-8-sig"),cfg["files"][key+"_cloud"],"text/csv")


dashboard()
