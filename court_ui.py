from pathlib import Path
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import streamlit as st

from court import market, snapshot_age, team_form, replay, number
from period_predictor import get_league_config
from pull_today_results import discover_active_domain
from run_live_auto_scraper import _get_scraper_paths, _scrape_single_league

LEAGUES = {"nba": "NBA 2K26", "nba2k27": "NBA 2K27", "euro": "Euro Pro"}


@st.cache_resource
def scheduler():
    return threading.Lock(), ThreadPoolExecutor(max_workers=1), {}


def poll(league, enabled, once):
    lock, pool, jobs = scheduler()
    with lock:
        future, due, error = jobs.get(league, (None, 0, None))
        if future and future.done():
            try:
                due = time.time() + max(8, min(60, int(future.result() or 20)))
                error = None
            except Exception as exc:
                error = f"Tarama başarısız ({type(exc).__name__}). Son kayıt gösteriliyor."
                due = time.time() + 30
            future = None
        if not future and (once or (enabled and time.time() >= due)):
            future = pool.submit(lambda: _scrape_single_league(discover_active_domain(), league))
        jobs[league] = future, due, error
        return bool(future), error


def snapshot(path, cfg):
    candidates = []
    for file in [Path(path), Path(path).with_name(cfg["files"]["state_file"])]:
        try:
            item = json.loads(file.read_text(encoding="utf-8-sig"))
            if (isinstance(item, dict) and item.get("league", cfg["key"]) == cfg["key"]
                    and isinstance(item.get("live_matches"), list)
                    and snapshot_age(item, time.time()) is not None):
                candidates.append(item)
        except (OSError, ValueError):
            continue
    return max(candidates, key=lambda x: number(x.get("timestamp")) or 0, default={})


def archive(paths, log=False):
    keys = ("cloud_csv", "seed_csv", "csv_path") if log else ("cloud_matches", "seed_matches", "matches_path")
    frames = []
    for key in keys:
        try:
            frame = pd.read_csv(paths[key], dtype={"game_id": str})
            if not frame.empty:
                frames.append(frame)
        except (OSError, ValueError):
            st.warning(f"{Path(paths[key]).name} okunamadı.")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).dropna(subset=["game_id"])
    if log:
        return df.sort_values("status", ascending=False, kind="stable").drop_duplicates(
            ["game_id", "check_time"], keep="last")
    for col in ("home_total", "away_total", "total_score"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[(df.home_total + df.away_total == df.total_score) & (df.total_score > 0)]
    return df.drop_duplicates("game_id", keep="last").sort_values("date", kind="stable")


def metrics(values):
    for col, (title, value) in zip(st.columns(len(values)), values):
        col.metric(title, value)


@st.fragment(run_every="5s")
def live(league, automatic, search, only_open):
    cfg = get_league_config(league)
    paths = _get_scraper_paths(league)
    once = st.button("Şimdi tara", icon=":material/refresh:")
    running, error = poll(league, automatic, once)
    if error:
        st.warning(error)
    state = snapshot(paths["state_file"], cfg)
    age = snapshot_age(state, time.time())
    fresh = age is not None and age <= 45 and not error
    cards = state.get("live_matches", [])
    active = [m for m in cards if m.get("status") != "PRE_GAME"]
    metrics([("Devam eden", len(active) if state else "—"),
             ("Maç öncesi", len(cards)-len(active) if state else "—"),
             ("Tarama yaşı", f"{age:.0f} sn" if age is not None else "—")])
    if running:
        st.caption("Kaynak taranıyor…")
    if not state:
        st.info("Henüz zaman damgalı kayıt yok. Şimdi tara ile seçili ligi sorgulayabilir veya otomatik taramayı açabilirsin.")
        return
    if not fresh:
        st.warning("Veri güncel değil. Son skorlar arşiv amaçlı gösteriliyor. Oran analizi duraklatıldı.")
    if not cards:
        st.info("Son taramada maç bulunamadı.")
        return
    history = st.session_state.setdefault("court_history", {})
    pins = st.session_state.setdefault("court_pins", set())
    matches = archive(paths) if active else pd.DataFrame()
    count = 0
    for m in sorted(cards, key=lambda x: ((league,x["game_id"]) not in pins, x.get("status")=="PRE_GAME")):
        key = (league, m["game_id"])
        title = f'{m["team_home"]}  ·  {m["team_away"]}'
        pre = m.get("status") == "PRE_GAME"
        table, margin = market(list(cfg["barem_odd_cols"]), m.get("odds") or {}, m.get("barem_probs") or {})
        opened = fresh and not pre and m.get("is_barem_open") and not table.empty
        if opened:
            points = history.setdefault(key, [])
            if not points or points[-1]["Zaman"] != state["timestamp"]:
                points.append({"Zaman": state["timestamp"], **dict(zip(table.Barem, table.Oran))})
                del points[:-60]
                if len(history) > 100:
                    history.pop(next(iter(history)))
        if search.casefold() not in title.casefold() or (only_open and not opened):
            continue
        count += 1
        with st.container(border=True):
            a,b = st.columns([4,1])
            a.subheader(title)
            if b.button("Çıkar" if key in pins else "Takip", key=f"pin{key}"):
                pins.symmetric_difference_update({key})
                st.rerun()
            if pre:
                st.caption("Maç henüz başlamadı")
                continue
            total = m["home_score"] + m["away_score"]
            mins = m["elapsed_mins"]
            metrics([("Skor", f'{m["home_score"]} – {m["away_score"]}'),
                     ("Toplam", total), ("Sayı / dk", f"{total/mins:.2f}" if mins else "—"),
                     ("Model toplamı", m.get("predicted_total") or "—")])
            st.caption(f'{m["quarter"]}. çeyrek  ·  {mins} dk oynandı  ·  Çeyrek skoru {m.get("live_q_score","—")}  ·  İkili geçmiş {m.get("h2h_sample_size",0)} maç')
            if not matches.empty:
                home, away = m["team_home"], m["team_away"]
                pair = matches[((matches.home_team == home) & (matches.away_team == away)) |
                               ((matches.home_team == away) & (matches.away_team == home))].tail(10)
                with st.expander("Son 10 maç · Form ve ikili eşleşme"):
                    for team in (home, away):
                        recent = matches[(matches.home_team == team) | (matches.away_team == team)].tail(10)
                        if not recent.empty:
                            row = team_form(recent).loc[team]
                            st.write(f"{team} · {len(recent)} maç · Attığı {row['Attığı']:.1f} · Yediği {row['Yediği']:.1f} · Galibiyet %{row['Galibiyet %']:.0f}")
                    if pair.empty:
                        st.caption("İkili karşılaşma yok.")
                    else:
                        st.write(f"İkili maç ortalaması {pair.total_score.mean():.1f}")
                        st.dataframe(pair[["date","home_team","home_total","away_total","away_team","total_score"]].iloc[::-1], hide_index=True)
            if not opened:
                st.caption("Güncel açık oran yok.")
                continue
            st.caption(f"Piyasa marjı %{margin:.2f}" if margin is not None else "Eksik piyasa · Marj hesaplanmadı")
            if len(points) > 1:
                table["Oran farkı"] = table.Oran - table.Barem.map(points[-2])
            st.dataframe(table.round(2), hide_index=True, use_container_width=True)
            if len(points) > 1:
                with st.expander("Oran hareketi"):
                    data = pd.DataFrame(points)
                    data["Zaman"] = pd.to_datetime(data.Zaman, unit="s", utc=True).dt.tz_convert("Europe/Istanbul").dt.strftime("%H:%M:%S")
                    st.line_chart(data.set_index("Zaman"))
            with st.expander("Sanal kupon"):
                option = st.selectbox("Barem", table.Barem, key=f"pick{key}")
                stake = st.number_input("Sanal birim", 1, 10000, 10, key=f"unit{key}")
                price = table.loc[table.Barem == option, "Oran"].iloc[0]
                st.write(f"İsabet halinde net +{stake*(price-1):.2f}  ·  Kayıp halinde −{stake}")
                if st.button("Denemeye kaydet", key=f"save{key}"):
                    latest = snapshot(paths["state_file"], cfg)
                    if latest.get("timestamp") != state.get("timestamp"):
                        st.warning("Veri değişti. Güncel oranı kontrol et.")
                    elif (snapshot_age(state, time.time()) or 0) <= 45:
                        st.session_state.setdefault("tickets", {})[key,option] = dict(
                            Maç=title, Barem=option, Oran=price, Birim=stake, Skor=total, Dakika=mins)
                        st.success("Oturuma kaydedildi.")
    if not count:
        st.info("Filtreye uyan maç yok.")


def statistics(paths):
    df = archive(paths)
    if df.empty:
        st.info("Tamamlanmış maç yok. Sonuçlar toplandığında takım ve çeyrek istatistikleri burada oluşacak.")
        return
    teams = sorted(set(df.home_team) | set(df.away_team))
    selected = st.multiselect("Takım veya ikili eşleşme", teams, max_selections=2)
    for team in selected:
        df = df[(df.home_team == team) | (df.away_team == team)]
    limit = st.radio("Son maçlar", [10, 25, 50, "Tümü"], horizontal=True)
    if limit != "Tümü":
        df = df.tail(limit)
    if df.empty:
        st.info("İkili maç kaydı bulunamadı.")
        return
    metrics([("Maç", len(df)), ("Ortalama", round(df.total_score.mean(),1)),
             ("Medyan", df.total_score.median()), ("Standart sapma", round(df.total_score.std(),1) if len(df)>1 else "—")])
    st.dataframe(team_form(df).round(2), use_container_width=True)
    st.subheader("Çeyrek başına ortalama toplam sayı")
    q = {f"Ç{i}": (pd.to_numeric(df[f"home_q{i}"], errors="coerce") +
         pd.to_numeric(df[f"away_q{i}"], errors="coerce")).mean() for i in range(1,5)}
    st.bar_chart(pd.Series(q, name="Sayı"), color="#0d9488")
    st.dataframe(df.iloc[::-1], hide_index=True)


def lab(paths, cfg):
    st.caption("Seçilen dakikada en yüksek model EV’sine sahip tek açık barem, maç başına 1 sanal birim. Sonucu doğrulanmayan ve olasılıkları eksik maçlar hariç.")
    minute = st.slider("Oyun dakikası", 0, int(cfg["quarter_length"]*4), int(cfg["decision_min"]))
    threshold = st.number_input("En düşük EV (%)", -100, 1000, 0)
    result = replay(archive(paths, True), cfg, minute, threshold)
    if result.empty:
        st.info("Bu koşullarda sonuçlanmış kayıt yok.")
        return
    metrics([("Örneklem", len(result)), ("İsabet", f"%{result.İsabet.mean()*100:.1f}"),
             ("Net birim", round(result.Net.sum(),2)), ("Getiri", f"%{result.Net.mean()*100:.1f}")])
    if len(result)<100:
        st.warning("Örneklem 100 maçın altında. Tekil sonuçlar getiriyi büyük ölçüde değiştirebilir.")
    st.dataframe(result.round(2), hide_index=True)


def journal(paths, league):
    from period_predictor import get_range_from_score
    df = archive(paths)
    scores = {} if df.empty else dict(zip(df.game_id, df.total_score))
    rows = []
    for ((lg, gid), option), ticket in st.session_state.get("tickets", {}).items():
        if lg != league:
            continue
        score = scores.get(str(gid))
        outcome = get_range_from_score(score, league=league) if score is not None else None
        net = None if outcome is None else ticket["Birim"] * (ticket["Oran"]-1 if outcome == option else -1)
        rows.append({**ticket, "Sonuç": outcome or "Bekliyor", "Net": net})
    st.caption("Yalnızca bu oturumda saklanır. Aynı maç ve baremi tekrar kaydetmek önceki denemeyi günceller.")
    if not rows:
        st.info("Canlı maçtaki Sanal kupon bölümünden deneme ekleyebilirsin.")
        return
    data = pd.DataFrame(rows)
    metrics([("Seçim", len(data)), ("Bekliyor", data.Net.isna().sum()), ("Net birim", round(data.Net.sum(),2))])
    st.dataframe(data, hide_index=True)
    st.download_button("CSV indir", data.to_csv(index=False).encode("utf-8-sig"), "denemeler.csv")


def render_court():
    st.markdown("""<style>
    .block-container{max-width:1200px;padding-top:3.5rem}
    [data-testid="stMetric"]{background:white;border-radius:12px;padding:12px;border:1px solid #dde5ec}
    [data-testid="stMetricValue"]{font-size:clamp(1.15rem,2.2vw,1.8rem)}
    </style><div style="background:linear-gradient(115deg,#0c1932,#104855);color:white;padding:22px 28px;border-radius:18px;margin-bottom:18px">
    <div style="letter-spacing:4px;color:#74e5ce;font-size:12px;font-weight:700">CYBERLEAGUE / COURT</div>
    <div style="font-size:30px;font-weight:750">Maç merkezi</div></div>""",unsafe_allow_html=True)
    league = st.radio("Lig", list(LEAGUES), format_func=LEAGUES.get, horizontal=True, label_visibility="collapsed")
    page = st.radio("Bölüm", ["Canlı takip","İstatistik","Oran hesabı","Geçmiş test","Denemeler"], horizontal=True, label_visibility="collapsed")
    cfg = get_league_config(league)
    paths = _get_scraper_paths(league)
    if page == "Canlı takip":
        a,b,c = st.columns([2,1,1])
        search = a.text_input("Takım ara", placeholder="Takım ara", label_visibility="collapsed")
        only = b.toggle("Açık oranlar")
        auto = c.toggle("Oto tarama", help="Bu ekran açıkken seçili ligi tarar. Ayrı bir tarayıcı çalışıyorsa kapalı bırak.")
        live(league, auto, search.strip(), only)
    elif page == "İstatistik":
        statistics(paths)
    elif page == "Oran hesabı":
        calculator()
    elif page == "Geçmiş test":
        lab(paths, cfg)
    else:
        journal(paths, league)
    st.caption("EV = (model olasılığı × oran − 1) × 100. Model kalibrasyonu doğrulanmadı. Geçmiş sonuçlar kazanç garantisi vermez. Sanal denemeler gerçek bahis göndermez.")

def calculator():
    st.subheader("İki yönlü piyasa")
    st.caption("Birbirini dışlayan ve tüm sonuçları kapsayan iki seçenek için. İade ihtimali olan çizgileri kullanma.")
    a,b = st.columns(2)
    first = a.number_input("Üst / 1 oranı",1.01,89.99,1.90,0.01)
    second = b.number_input("Alt / 2 oranı",1.01,89.99,1.90,0.01)
    estimate = st.slider("Üst / 1 için kendi olasılık tahminin (%)",0,100,50)
    table, margin = market(["Üst / 1","Alt / 2"], {"Üst / 1":first,"Alt / 2":second},
                           {"Üst / 1":estimate,"Alt / 2":100-estimate})
    st.metric("Piyasa marjı",f"%{margin:.2f}")
    st.dataframe(table.rename(columns={"Barem":"Seçenek","Model %":"Tahminin %"}).round(2),hide_index=True)
    st.caption("Başabaş yüzdesi, verilen oranda uzun vadede kayıp yaşamamak için gereken isabet oranıdır. Marjsız yüzde, ters oranların toplamı 100 olacak şekilde ölçeklenir.")
