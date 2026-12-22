"""Read-only monitor for the three GitHub collectors."""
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
st.title("CyberLeague veri merkezi")
st.caption("GitHub · live-data  /  Saatler Türkiye saatiyle gösterilir.")
ROOT = "https://raw.githubusercontent.com/miracgucc/nba2k26-live/live-data/"
TR = timezone(timedelta(hours=3))


@st.cache_data(ttl=30, max_entries=18)
def load_file(name):
    response = requests.get(ROOT + name, params={"t": int(time.time() // 30)}, timeout=6)
    response.raise_for_status()
    return response.content


@st.fragment(run_every=30)
def dashboard():
    for league, cfg in LEAGUE_CONFIGS.items():
        with st.container(border=True):
            st.subheader(cfg["short_name"])
            try:
                scan = json.loads(load_file(f"observations/{league}/latest.json"))
                stamp = datetime.fromisoformat(scan["observed_utc"])
                age = (datetime.now(timezone.utc) - stamp).total_seconds()
                if age > 120:
                    st.warning("Son tarama iki dakikadan eski.")
                st.caption(f"Son tarama {stamp.astimezone(TR):%d.%m %H:%M:%S} · "
                           f"{scan['source']} · {scan['scan_ms']} ms")
                if not scan["games"]:
                    st.write("Bu taramada aktif maç bulunmadı.")
                for game in scan["games"]:
                    score = f"{game['home_score']} – {game['away_score']}"
                    st.write(f"{game['team_home']}  {score}  {game['team_away']}")
                    seconds = game.get("elapsed_sec", 0)
                    label = "Tahmini süre" if game.get("clock_source") == "estimated" else "Süre"
                    st.caption(f"Q{game['quarter']} · {label} {seconds//60:02}:{seconds%60:02} · "
                               f"{len(game['odds'])} açık oran")
                    if game["odds"]:
                        st.dataframe(pd.DataFrame([game["odds"]]), hide_index=True)
            except (requests.RequestException, ValueError, KeyError):
                st.warning("Son tarama alınamadı. Arşiv ayrıca kontrol ediliyor.")
            with st.expander("Maç sonuçları ve dakika kayıtları"):
                for key, title in [("matches", "Maç sonuçları"), ("log", "Dakika kayıtları")]:
                    name = cfg["files"][key+"_cloud"]
                    try:
                        buf = load_file(name)
                        df = pd.read_csv(io.BytesIO(buf))
                    except (requests.RequestException, ValueError):
                        st.warning(f"{title} alınamadı.")
                        continue
                    st.write(f"{title} · {len(df)} kayıt")
                    cols = [c for c in df if not c.startswith("model_") and
                            c not in {"highest_prob_range","value_range","best_cluster_name","best_cluster_prob"}]
                    st.dataframe(df[cols].tail(10).iloc[::-1], hide_index=True)
                    st.download_button(f"{title} indir", buf, name, "text/csv", key=name)


dashboard()
