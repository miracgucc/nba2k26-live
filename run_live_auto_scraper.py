import csv
import json
import os
import re
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.request
import threading
from concurrent.futures import ThreadPoolExecutor
from update_all_checkpoints import league_lock
from datetime import datetime, timedelta, timezone

_FILE_LOCK = threading.RLock()
if "_LAST_SETTLE_TS" not in globals():
    _LAST_SETTLE_TS = {}

TR_TZ = timezone(timedelta(hours=3))

from observations_store import record_scan
from quality_watch import clock_check
from active_period import START,prune_csv,REMOVED,keep_prematch
from league_config import get_csv_headers, get_league_config
import pandas as pd

from pull_today_results import (
    _open_keepalive_results_conn,
    discover_active_domain,
    pull_today_results,
)
from update_all_checkpoints import auto_settle_checkpoints

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_IS_GH_ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"


def _get_scraper_paths(league: str = "nba") -> dict:
    """Resolve runtime/GH Actions paths for a given league without cross-contamination."""
    cfg = get_league_config(league)
    files = cfg["files"]
    key = cfg["key"]
    csv_path = os.path.join(BASE_DIR, files["log_seed"] if _IS_GH_ACTIONS else files["log_runtime"])
    matches_path = os.path.join(BASE_DIR, files["matches_seed"] if _IS_GH_ACTIONS else files["matches_runtime"])
    if _IS_GH_ACTIONS:
        state_name = files["state_file"]
    elif key == "nba":
        state_name = "runtime_live_state.json"
    elif key == "nba2k27":
        state_name = "runtime_nba2k27_live_state.json"
    else:
        state_name = "runtime_euro_live_state.json"
    if key == "nba":
        ts_name = "match_log_timestamps.json"
    elif key == "nba2k27":
        ts_name = "nba2k27_match_log_timestamps.json"
    else:
        ts_name = "euro_match_log_timestamps.json"
    return {
        "csv_path": csv_path,
        "seed_csv": os.path.join(BASE_DIR, files["log_seed"]),
        "cloud_csv": os.path.join(BASE_DIR, files["log_cloud"]),
        "matches_path": matches_path,
        "seed_matches": os.path.join(BASE_DIR, files["matches_seed"]),
        "cloud_matches": os.path.join(BASE_DIR, files["matches_cloud"]),
        "state_file": os.path.join(BASE_DIR, state_name),
        "ts_file": os.path.join(BASE_DIR, ts_name),
    }


_NBA_PATHS = _get_scraper_paths("nba")
CSV_PATH = _NBA_PATHS["csv_path"]
MATCHES_CSV_PATH = _NBA_PATHS["matches_path"]
CACHE_FILE = os.path.join(BASE_DIR, "match_detail_cache.json")
TS_FILE = _NBA_PATHS["ts_file"]
LIVE_STATE_FILE = _NBA_PATHS["state_file"]
CSV_HEADERS = get_csv_headers("nba")


MATCHES_CSV_HEADER_LINE = (
    "game_id,date,home_team,away_team,home_q1,away_q1,home_q2,away_q2,"
    "home_q3,away_q3,home_q4,away_q4,ot_home,ot_away,home_total,away_total,"
    "winner,total_score,margin,is_ot,top_scorer,top_scorer_points\n"
)


def init_csv(league: str = "nba"):
    paths = _get_scraper_paths(league)
    csv_path = paths["csv_path"]
    if (not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0) and not _IS_GH_ACTIONS:
        if os.path.exists(paths["seed_csv"]) and os.path.getsize(paths["seed_csv"]) > 0:
            try:
                import shutil
                shutil.copyfile(paths["seed_csv"], csv_path)
            except Exception:
                pass
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        headers = get_csv_headers(league)
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    matches_path = paths["matches_path"]
    if (not os.path.exists(matches_path) or os.path.getsize(matches_path) == 0) and not _IS_GH_ACTIONS:
        if os.path.exists(paths["seed_matches"]) and os.path.getsize(paths["seed_matches"]) > 0:
            try:
                import shutil
                shutil.copyfile(paths["seed_matches"], matches_path)
            except Exception:
                pass
    if not os.path.exists(matches_path) or os.path.getsize(matches_path) == 0:
        with open(matches_path, mode="w", encoding="utf-8") as f:
            f.write(MATCHES_CSV_HEADER_LINE)


def _extract_minute_num(check_time_str: str) -> int:
    m = re.search(r"Minute\s+(\d+)", str(check_time_str or ""))
    return int(m.group(1)) if m else 0


def upsert_symmetry_log_row(new_row: dict, league: str = "nba"):
    """Thread-safe wrapper: serialises all read-modify-write cycles on a league's symmetry log CSV."""
    with league_lock(league):
        _upsert_symmetry_log_rows_unlocked([new_row], league=league)


def _upsert_symmetry_log_row_unlocked(new_row: dict, league: str = "nba"):
    _upsert_symmetry_log_rows_unlocked([new_row], league=league)


def _is_valid_cyber_match(game_name: str) -> bool:
    """Reject non-cyber leagues (e.g. IPBL, TBL, Chinese Women) leaked by mirror fallbacks."""
    gn = str(game_name or "").lower()
    return "(cyber)" in gn


def _score_sum(sc_str: str) -> int:
    try:
        a, b = str(sc_str or "").split("-")
        return int(a.strip()) + int(b.strip())
    except Exception:
        return -1


def _upsert_symmetry_log_rows_unlocked(new_rows: list, league: str = "nba", from_cloud_merge: bool = False):
    """
    Batch upsert checkpoint rows by (game_id, check_time) so simultaneous games never create
    duplicate minute rows, foreign non-cyber matches are blocked, and halftime score rollbacks
    are rejected automatically.
    """
    if not new_rows:
        return
    init_csv(league)
    cfg = get_league_config(league)
    csv_path = _get_scraper_paths(league)["csv_path"]
    headers = get_csv_headers(league)
    min_clean_gid = int(cfg.get("min_clean_gid", 0)) if cfg["key"] == "nba" else 770000000

    existing_rows = []
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        try:
            with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
                existing_rows = list(csv.DictReader(f))
        except Exception:
            existing_rows = []

    def _gid_int(g_str: str) -> int:
        m = re.search(r"(\d+)", str(g_str or ""))
        return int(m.group(1)) if m else 0

    dedup_map = {}
    game_order = []
    changed = False
    for r in existing_rows:
        gid = str(r.get("game_id", "")).strip()
        ctime = str(r.get("check_time", "")).strip()
        if not gid or _gid_int(gid) < min_clean_gid or not _is_valid_cyber_match(r.get("game_name", "")):
            changed = True
            continue
        if gid not in game_order:
            game_order.append(gid)
        dedup_map[(gid, ctime)] = {h: r.get(h, "") for h in headers}

    for new_row in new_rows:
        new_gid = str(new_row.get("game_id", "")).strip()
        if _gid_int(new_gid) < min_clean_gid or not _is_valid_cyber_match(new_row.get("game_name", "")):
            continue
        new_ctime = str(new_row.get("check_time", "")).strip()
        new_m = _extract_minute_num(new_ctime)
        new_tot = _score_sum(new_row.get("current_score", ""))

        # Reject transient halftime / quarter-transition score reset glitches (cur_tot < prev_tot)
        if new_tot >= 0:
            max_prior_tot = max(
                (
                    _score_sum(er.get("current_score", ""))
                    for (eg, ec), er in dedup_map.items()
                    if eg == new_gid and _extract_minute_num(ec) <= new_m
                ),
                default=-1,
            )
            if max_prior_tot > 0 and new_tot < max_prior_tot:
                continue

        if new_gid not in game_order:
            game_order.append(new_gid)

        clean_new = {h: new_row.get(h, "") for h in headers}
        if (new_gid, new_ctime) in dedup_map:
            prev = dedup_map[(new_gid, new_ctime)]
            # Once the closing decision minute (35m NBA / 29m Euro) is logged with valid open odds,
            # or when merging delayed cloud backups, NEVER overwrite any existing valid minute's score or odds!
            if (new_m == int(cfg["decision_min"])) or from_cloud_merge:
                def _has_valid_open_odd(r_dict):
                    for oc in cfg["barem_odd_cols"].values():
                        try:
                            if 1.001 < float(r_dict.get(oc, 99.0) or 99.0) < 85.0:
                                return True
                        except Exception:
                            pass
                    return False

                if _has_valid_open_odd(prev):
                    if str(new_row.get("status", "")) == "COMPLETED" and str(new_row.get("actual_range", "")).strip():
                        prev_locked = dict(prev)
                        prev_locked["actual_score"] = new_row.get("actual_score", "")
                        prev_locked["actual_range"] = new_row.get("actual_range", "")
                        prev_locked["status"] = "COMPLETED"
                        dedup_map[(new_gid, new_ctime)] = prev_locked
                        changed = True
                    continue
            if prev.get("status") == "COMPLETED":
                clean_new["actual_score"] = prev.get("actual_score", "")
                clean_new["actual_range"] = prev.get("actual_range", "")
                clean_new["status"] = "COMPLETED"
        dedup_map[(new_gid, new_ctime)] = clean_new
        changed = True

    final_rows = []
    for gid in game_order:
        g_rows = [r for (g, _), r in dedup_map.items() if g == gid]
        g_rows.sort(key=lambda x: _extract_minute_num(x.get("check_time", "")))
        # Self-heal transient halftime score resets (e.g. Q2 - Minute 24 dropping 103 -> 55)
        max_sc_seen = -1
        for gr in g_rows:
            cur_sc_sum = _score_sum(gr.get("current_score", ""))
            if cur_sc_sum >= 0 and max_sc_seen > 0 and cur_sc_sum < max_sc_seen - 2:
                changed = True
                continue
            if cur_sc_sum > max_sc_seen:
                max_sc_seen = cur_sc_sum
            final_rows.append(gr)

    if not changed:
        return

    tmp_main = csv_path + ".tmp"
    with open(tmp_main, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(final_rows)
    os.replace(tmp_main, csv_path)


def _map_barem_name(raw_name: str, params_list: list, parameter_val, league: str = "nba") -> str:
    """Map 1xBet / Fansport event parameters or market name to a league's Barem brackets."""
    joined_params = "-".join(str(x).strip() for x in (params_list or []) if str(x).strip())
    rn = str(raw_name or "").strip().lower()

    if str(league or "nba").lower() == "euro":
        if joined_params in {"131-140", "141-150", "151-160", "161-170"}:
            return joined_params
        if "130" in joined_params or ("131" in joined_params and "140" not in joined_params):
            return "131'den Az"
        if "171" in joined_params or ("170" in joined_params and "161" not in joined_params):
            return "170'den Fazla"

        if parameter_val is not None:
            try:
                p_float = float(parameter_val)
                if p_float <= 130.5:
                    return "131'den Az"
                elif 130.9 <= p_float <= 132.5:
                    return "131-140"
                elif 140.9 <= p_float <= 142.5:
                    return "141-150"
                elif 150.9 <= p_float <= 152.5:
                    return "151-160"
                elif 160.9 <= p_float <= 162.5:
                    return "161-170"
                elif p_float >= 170.5:
                    return "170'den Fazla"
            except Exception:
                pass

        for bracket in ("131-140", "141-150", "151-160", "161-170"):
            if bracket in rn:
                return bracket
        if "130" in rn or "az" in rn or "or less" in rn:
            return "131'den Az"
        if "171" in rn or "170" in rn or "fazla" in rn or "more" in rn:
            return "170'den Fazla"
        if "131" in rn:
            return "131-140"
        if "141" in rn:
            return "141-150"
        if "151" in rn:
            return "151-160"
        if "161" in rn:
            return "161-170"
        return ""

    if joined_params in {
        "161-170",
        "171-180",
        "181-190",
        "191-200",
        "201-210",
        "211-220",
        "221-230",
    }:
        return joined_params
    if "160" in joined_params:
        return "160 Or Less"
    if "231" in joined_params:
        return "231+"

    if parameter_val is not None:
        try:
            p_float = float(parameter_val)
            if p_float <= 160.5:
                return "160 Or Less"
            elif 160.9 <= p_float <= 162.0:
                return "161-170"
            elif 170.9 <= p_float <= 172.0:
                return "171-180"
            elif 180.9 <= p_float <= 182.0:
                return "181-190"
            elif 190.9 <= p_float <= 192.0:
                return "191-200"
            elif 200.9 <= p_float <= 202.0:
                return "201-210"
            elif 210.9 <= p_float <= 212.0:
                return "211-220"
            elif 220.9 <= p_float <= 222.0:
                return "221-230"
            elif p_float >= 230.9:
                return "231+"
        except Exception:
            pass

    if "160" in rn:
        return "160 Or Less"
    elif "161" in rn:
        return "161-170"
    elif "171" in rn:
        return "171-180"
    elif "181" in rn:
        return "181-190"
    elif "191" in rn:
        return "191-200"
    elif "201" in rn:
        return "201-210"
    elif "211" in rn:
        return "211-220"
    elif "221" in rn:
        return "221-230"
    elif "231" in rn:
        return "231+"
    return ""


def extract_ssr_match_data(match_url: str) -> dict:
    """
    Fetch match detail page over HTTP in ~0.15s and evaluate SSR Pinia store (`window.__V3_HOST_APP__`)
    using Node.js in ~0.03s. Zero browser overhead, zero memory leaks, 100% exact Pinia data.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    }
    ctx = ssl._create_unverified_context()
    req = urllib.request.Request(match_url, headers=headers)
    html = urllib.request.urlopen(req, context=ctx, timeout=8).read().decode("utf-8", errors="ignore")

    scripts = [
        s for s in re.findall(r"<script[^>]*>(.*?)</script>", html, re.DOTALL) if "window.__V3_HOST_APP__=" in s
    ]
    if not scripts:
        return {"error": "no __V3_HOST_APP__ script in HTML"}

    js_payload = scripts[0]
    node_code = (
        """
const window = {};
"""
        + js_payload
        + """
try {
    const smf = window.__V3_HOST_APP__.state["$smf-/sys-betting-app-front"];
    if (!smf || !smf.codeToEval) {
        console.log(JSON.stringify({error: "no codeToEval"}));
        process.exit(0);
    }
    eval(smf.codeToEval);
    const bApp = window.__BETTING_APP__;
    const game = (bApp && bApp.pinia && bApp.pinia.game) ? bApp.pinia.game : {};
    const gamesById = game.gamesById || {};
    let g = gamesById[game.currentGameId];
    if (!g) {
        const keys = Object.keys(gamesById);
        if (keys.length > 0) g = gamesById[keys[0]];
    }
    if (!g) {
        console.log(JSON.stringify({error: "no game in store"}));
        process.exit(0);
    }

    let outcomes = [];
    // 1. Check parsed marketGroups if available
    let exactGroup = (game.marketGroups || []).find(grp => grp && grp.name === 'Exact Number Of Points');
    if (exactGroup && Array.isArray(exactGroup.marketColumns)) {
        for (let col of exactGroup.marketColumns) {
            if (Array.isArray(col)) {
                for (let m of col) {
                    outcomes.push({
                        name: m.name || "",
                        coefView: m.coefByView || m.cfView || m.cf || "",
                        isLocked: !!m.isLocked,
                        params: [],
                        parameter: m.parameter || null
                    });
                }
            }
        }
    }

    // 2. Check SSR unparsedEventGroups (groupId 3319 / shortGroupId 1322 = Exact Number Of Points)
    if (outcomes.length === 0 && Array.isArray(g.unparsedEventGroups)) {
        let rawExact = g.unparsedEventGroups.find(grp => grp && (grp.groupId === 3319 || grp.shortGroupId === 1322));
        if (rawExact && Array.isArray(rawExact.events)) {
            for (let col of rawExact.events) {
                if (Array.isArray(col)) {
                    for (let ev of col) {
                        outcomes.push({
                            name: ev.name || "",
                            coefView: ev.cfView || ev.cf || "",
                            isLocked: !!(ev.isLocked || ev.locked),
                            params: (ev.eventParams && Array.isArray(ev.eventParams.params)) ? ev.eventParams.params : [],
                            parameter: ev.parameter !== undefined ? ev.parameter : null
                        });
                    }
                }
            }
        }
    }

    console.log(JSON.stringify({
        id: g.id,
        team1: g.firstOpponentName,
        team2: g.secondOpponentName,
        score1: g.firstOpponentFullScore,
        score2: g.secondOpponentFullScore,
        period: g.currentPeriodLabel,
        quarter: g.currentPeriod,
        periodScores: g.periodScores || [],
        timeInSeconds: g.timeInSeconds,
        isNotStarted: !!g.isNotStarted,
        isGameOver: !!(g.isGameOver || g.isFinal),
        outcomes: outcomes
    }));
} catch (err) {
    console.log(JSON.stringify({error: err.toString()}));
}
"""
    )

    tmp_js = os.path.join(tempfile.gettempdir(), f"nba2k_ssr_{os.getpid()}.js")
    try:
        with open(tmp_js, "w", encoding="utf-8") as f:
            f.write(node_code)
        res = subprocess.run(["node", tmp_js], capture_output=True, text=True, encoding="utf-8", timeout=5)
        out = (res.stdout or "").strip()
        if out:
            return json.loads(out.splitlines()[-1])
        return {"error": f"empty node output ({res.stderr})"}
    except Exception as e:
        return {"error": str(e)}
    finally:
        try:
            if os.path.exists(tmp_js):
                os.remove(tmp_js)
        except Exception:
            pass


_recent_ids = {}


def fetch_all_live_games_via_api(domain: str = "", league: str = "nba", *, health=None) -> list:
    """
    Fetch ALL simultaneous live CyberLeague / Cyber Euro League games and their exact Barem (G=3319 / GS=1322)
    odds directly via 1xBet's LiveFeed JSON API (`Get1x2_VZip` + `GetGameZip`) in ~0.3s.
    """
    cfg = get_league_config(league)
    champ_id = cfg["champ_id"]
    ctx = ssl._create_unverified_context()
    conn, host_hdr = _open_keepalive_results_conn(ctx)
    req_headers = {
        "Host": host_hdr,
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Connection": "keep-alive",
    }

    list_path = f"/service-api/LiveFeed/Get1x2_VZip?sports=3&champs={champ_id}&count=50&lng=en&mode=4"
    raw_list = []
    try:
        conn.request("GET", list_path, headers=req_headers)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="ignore")
        if resp.status == 200 and body:
            payload = json.loads(body)
            if isinstance(payload.get("Value"), list) and payload.get("Success") is not False:
                raw_list = payload["Value"]
                if health is not None:
                    health["ok"] = True
    except Exception:
        try:
            conn.close()
        except Exception:
            pass
        conn, host_hdr = _open_keepalive_results_conn(ctx)
        req_headers["Host"] = host_hdr
        try:
            conn.request("GET", list_path, headers=req_headers)
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="ignore")
            if resp.status == 200 and body:
                payload = json.loads(body)
                if isinstance(payload.get("Value"), list) and payload.get("Success") is not False:
                    raw_list = payload["Value"]
                    if health is not None:
                        health["ok"] = True
        except Exception:
            pass

    parsed_games = []
    target_champ = str(champ_id).strip()
    # A short list outage must not prevent a direct detail lookup. Cache IDs only.
    now = time.monotonic()
    recent = _recent_ids.setdefault(league,{})
    listed = {str(x["I"]) for x in raw_list if str(x.get("I","")).isdigit()
              and str(x.get("LI") or target_champ)==target_champ}
    for key in list(recent):
        if now-recent[key]>150:
            del recent[key]
        elif key not in listed:
            raw_list.append({"I":key,"LI":target_champ})
    recent.update({k:now for k in listed})
    for item in raw_list:
        gid = item.get("I")
        if not gid:
            continue
        item_li = str(item.get("LI") or "").strip()
        if item_li and item_li != target_champ:
            continue
        if health is not None and str(gid) in listed:
            health["targets"] = True
        detail_path = (
            f"/service-api/LiveFeed/GetGameZip?id={gid}&lng=en&isSubGames=true"
            f"&GroupEvents=true&allEventsGroupSubGames=true&countevents=500&grMode=4&marketType=1"
        )
        g_val = None
        try:
            conn.request("GET", detail_path, headers=req_headers)
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="ignore")
            if resp.status == 200 and body:
                g_val = json.loads(body).get("Value")
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            conn, host_hdr = _open_keepalive_results_conn(ctx)
            req_headers["Host"] = host_hdr
            try:
                conn.request("GET", detail_path, headers=req_headers)
                resp = conn.getresponse()
                body = resp.read().decode("utf-8", errors="ignore")
                if resp.status == 200 and body:
                    g_val = json.loads(body).get("Value")
            except Exception:
                pass

        if not isinstance(g_val,dict) or str(g_val.get("I",gid))!=str(gid) or not g_val.get("SC"):
            g_val = None
        if str(gid) not in listed and (not g_val or str(g_val.get("I"))!=str(gid)):
            continue
        src = g_val or item
        src_li = str(src.get("LI") or item_li or "").strip()
        if src_li and src_li != target_champ:
            continue
        t1_name = str(src.get("O1", "")).strip()
        t2_name = str(src.get("O2", "")).strip()
        if not (_is_valid_cyber_match(t1_name) and _is_valid_cyber_match(t2_name)):
            continue
        sc = src.get("SC") or {}
        fs = sc.get("FS") or {}
        ps_raw = sc.get("PS") or []
        ps_sorted = sorted(ps_raw, key=lambda x: int(x.get("Key", 0) or 0))
        period_scores = []
        for p_entry in ps_sorted:
            val_d = p_entry.get("Value") or {}
            period_scores.append(
                {
                    "periodTitle": val_d.get("NF", ""),
                    "firstTeamScoreLabel": str(val_d.get("S1", 0) or 0),
                    "secondTeamScoreLabel": str(val_d.get("S2", 0) or 0),
                }
            )

        outcomes = []
        result_total_odds = {}
        ms_odds = {"1": 0.0, "2": 0.0}
        _t_to_code = {
            (2663, 197): "1_over_yes",
            (2663, 196): "1_under_yes",
            (2663, 207): "1_over_no",
            (2663, 206): "1_under_no",
            (2665, 192): "2_over_yes",
            (2665, 191): "2_under_yes",
            (2665, 212): "2_over_no",
            (2665, 211): "2_under_no",
        }
        for ge_grp in src.get("GE") or []:
            g_id = ge_grp.get("G")
            if g_id == 3319 or ge_grp.get("GS") == 1322:
                for col in ge_grp.get("E") or []:
                    for ev in col if isinstance(col, list) else [col]:
                        if isinstance(ev, dict):
                            outcomes.append(
                                {
                                    "name": "",
                                    "coefView": str(ev.get("CV") or ev.get("C") or ""),
                                    "isLocked": bool(ev.get("B") or ev.get("L")),
                                    "params": [],
                                    "parameter": ev.get("P"),
                                }
                            )
            elif g_id in (2663, 2665):
                for col in ge_grp.get("E") or []:
                    ev_list = col if isinstance(col, list) else [col]
                    for ev in ev_list:
                        if not isinstance(ev, dict) or ev.get("B") or ev.get("L"):
                            continue
                        t_id = int(ev.get("T", 0) or 0)
                        p_val = ev.get("P")
                        c_val = ev.get("C")
                        code_k = _t_to_code.get((g_id, t_id))
                        if code_k and p_val is not None and c_val is not None:
                            try:
                                pf = round(float(p_val), 1)
                                cf = round(float(c_val), 3)
                                if cf > 1.001:
                                    result_total_odds[f"{code_k}@{pf:.1f}"] = cf
                            except Exception:
                                pass
            elif g_id == 101:
                for col in ge_grp.get("E") or []:
                    ev_list = col if isinstance(col, list) else [col]
                    for ev in ev_list:
                        if not isinstance(ev, dict):
                            continue
                        t_id = int(ev.get("T", 0) or 0)
                        c_val = ev.get("C")
                        if t_id == 401 and c_val:
                            ms_odds["1"] = float(c_val)
                        elif t_id == 402 and c_val:
                            ms_odds["2"] = float(c_val)

        cp = sc.get("CP")
        cps = str(sc.get("CPS", "") or "")
        info_i = str(sc.get("I", "") or "").lower()
        sls_str = str(sc.get("SLS", "") or "").lower()
        s1_val = int(fs.get("S1", 0) or 0)
        s2_val = int(fs.get("S2", 0) or 0)
        is_not_started = (
            (cp is None or int(cp or 0) == 0)
            or (s1_val == 0 and s2_val == 0)
            or "pre-match" in info_i
            or "starting" in sls_str
        )
        is_game_over = "final" in cps.lower() or "ended" in cps.lower() or bool(src.get("F"))
        if is_game_over or int(cp or 0)>3:
            recent.pop(str(gid),None)
        start_ts = int(src.get("S", 0) or item.get("S", 0) or 0)

        g_obj = {
            "id": gid,
            "league": cfg["key"],
            "team1": str(src.get("O1", "")).strip(),
            "team2": str(src.get("O2", "")).strip(),
            "score1": int(fs.get("S1", 0) or 0),
            "score2": int(fs.get("S2", 0) or 0),
            "period": cps,
            "quarter": int(cp) if cp is not None else 1,
            "periodScores": period_scores,
            "timeInSeconds": int(sc.get("TS", 0) or 0),
            "list_clock": (item.get("SC") or {}).get("TS") if isinstance(g_val,dict) and str(g_val.get("I",gid))==str(gid) else None,
            "startTs": start_ts,
            "isNotStarted": is_not_started,
            "isGameOver": is_game_over,
            "outcomes": outcomes,
            "resultTotalOdds": result_total_odds,
            "msOdds": ms_odds,
        }
        parsed_games.append(g_obj)

        if result_total_odds:
            try:
                _save_prematch_result_total_snapshot(g_obj)
            except Exception:
                pass

    try:
        conn.close()
    except Exception:
        pass

    return parsed_games


def _get_prematch_rt_cache_paths() -> list[str]:
    p1 = os.path.join(BASE_DIR, "prematch_result_total_history.json")
    t_dir = os.path.join(tempfile.gettempdir(), "nba2k26_locks")
    os.makedirs(t_dir, exist_ok=True)
    p2 = os.path.join(t_dir, "prematch_result_total_history.json")
    return [p1, p2]


def load_prematch_result_total_history() -> dict:
    """Load persisted pre-match (-10 min) 1./2. Sonuç + Toplam odds snapshots across all matches."""
    merged = {}
    for p in _get_prematch_rt_cache_paths():
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                    if isinstance(d, dict):
                        for k, v in d.items():
                            if not keep_prematch(k,v) or v.get("capturedAt",START)[:10] < START:
                                continue
                            if k not in merged or len(v.get("resultTotalOdds", {})) >= len(merged[k].get("resultTotalOdds", {})):
                                merged[k] = v
            except Exception:
                pass
    return merged


def _save_prematch_result_total_snapshot(g_obj: dict):
    """Persist pre-match (-10 min) 1./2. Sonuç + Toplam odds the moment a match opens on the site."""
    gid = str(g_obj.get("id", "")).strip()
    rt_odds = g_obj.get("resultTotalOdds") or {}
    if not gid or not rt_odds or not keep_prematch(gid,g_obj):
        return
    with _FILE_LOCK:
        hist = load_prematch_result_total_history()
        prev = hist.get(gid, {})
        # Once locked before tip-off, preserve the pre-match odds
        prev_odds = prev.get("resultTotalOdds") or {}
        merged_odds = dict(prev_odds)
        if not merged_odds:
            merged_odds.update(rt_odds)
        now_tr = datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M:%S")
        hist[gid] = {
            "id": gid,
            "league": g_obj.get("league", prev.get("league", "nba")),
            "team1": g_obj.get("team1", prev.get("team1", "")),
            "team2": g_obj.get("team2", prev.get("team2", "")),
            "startTs": int(g_obj.get("startTs", 0) or prev.get("startTs", 0) or 0),
            "capturedAt": prev.get("capturedAt", now_tr),
            "msOdds": g_obj.get("msOdds") if (g_obj.get("msOdds") or {}).get("1") else prev.get("msOdds", {"1": 0.0, "2": 0.0}),
            "resultTotalOdds": merged_odds,
        }
        # Keep most recent 400 games so file stays tiny and fast
        if len(hist) > 400:
            sorted_keys = sorted(hist.keys(), key=lambda k: int(re.sub(r"\D", "", str(k)) or 0))
            for old_k in sorted_keys[:-400]:
                hist.pop(old_k, None)
        for p in _get_prematch_rt_cache_paths():
            try:
                tmp_p = p + ".tmp"
                with open(tmp_p, "w", encoding="utf-8") as f:
                    json.dump(hist, f, ensure_ascii=False, indent=2)
                os.replace(tmp_p, p)
            except Exception:
                pass



def fetch_active_match_urls(domain: str, league: str = "nba") -> list:
    """Fetch active league match URLs from the league page in ~0.15s."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    }
    ctx = ssl._create_unverified_context()
    _lk = str(league or "nba").lower()
    if _lk == "euro":
        slug = "2983166-nba-2k26-cyber-euro-league"
    elif _lk == "nba2k27":
        slug = "3125701-nba-2k27-cyber-league"
    else:
        slug = "2935701-nba-2k26-cyber-league"
    league_url = f"{domain}/en/live/basketball/{slug}"
    req = urllib.request.Request(league_url, headers=headers)
    html = urllib.request.urlopen(req, context=ctx, timeout=8).read().decode("utf-8", errors="ignore")

    paths = re.findall(
        rf"(/en/live/basketball/{re.escape(slug)}/\d+-[0-9a-z-]+)", html
    )
    unique_urls = []
    seen_ids = set()
    for p in paths:
        m = re.search(r"/(\d{6,})-", p)
        if m:
            gid = m.group(1)
            if gid not in seen_ids:
                seen_ids.add(gid)
                unique_urls.append(f"{domain}{p}")
    return unique_urls


def get_required_interval(elapsed_mins: float, close_min: float = 36.0) -> int:
    """Seconds between checkpoints, accelerated in the last 90 seconds of Q3."""
    if elapsed_mins >= close_min:
        return 60
    elif elapsed_mins >= close_min - 1.5:
        return 3
    elif elapsed_mins >= close_min - 2.2:
        return 10
    elif elapsed_mins >= close_min - 4.0:
        return 60
    elif elapsed_mins >= close_min - 6.0:
        return 120
    elif elapsed_mins >= close_min - 12.0:
        return 180
    else:
        return 300


_LAST_MERGE_SIG = {}


_LAST_REMOTE_CLOUD_PULL = {}


def merge_cloud_backups(league: str = "nba"):
    """
    Merge the 24/7 GitHub Actions cloud backup CSVs into the local league CSVs.
    Runs only when a backup file actually changed (size/mtime signature), under a global lock,
    with atomic writes so concurrent UI/engine threads can never truncate or corrupt the log.
    """
    paths = _get_scraper_paths(league)
    cloud_sym = paths["cloud_csv"]
    cloud_m = paths["cloud_matches"]
    matches_path = paths["matches_path"]
    remote_sym = os.path.join(BASE_DIR, "runtime_remote_" + os.path.basename(cloud_sym))
    remote_m = os.path.join(BASE_DIR, "runtime_remote_" + os.path.basename(cloud_m))

    if not _IS_GH_ACTIONS and (time.time() - _LAST_REMOTE_CLOUD_PULL.get(league, 0.0) >= 45.0):
        _LAST_REMOTE_CLOUD_PULL[league] = time.time()
        bucket = int(time.time() // 30)
        for tracked_src, remote_dst in ((cloud_sym, remote_sym), (cloud_m, remote_m)):
            fname = os.path.basename(tracked_src)
            try:
                url = f"https://raw.githubusercontent.com/miracgucc/nba2k26-live/live-data/{fname}?cb={bucket}"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Cache-Control": "no-cache"})
                with urllib.request.urlopen(req, timeout=3) as resp:
                    raw_bytes = resp.read()
                if raw_bytes and raw_bytes.count(b"\n") >= 1:
                    with _FILE_LOCK:
                        tmp_dl = f"{remote_dst}.{threading.get_ident()}.tmp"
                        with open(tmp_dl, "wb") as wf:
                            wf.write(raw_bytes)
                        prune_csv(tmp_dl,league)
                        os.replace(tmp_dl, remote_dst)
            except Exception:
                pass

    def _sig(p):
        try:
            st_ = os.stat(p)
            return (st_.st_size, int(st_.st_mtime))
        except Exception:
            return None

    cur_sig = (_sig(cloud_sym), _sig(cloud_m), _sig(remote_sym), _sig(remote_m))
    with _FILE_LOCK:
        if _LAST_MERGE_SIG.get(league) == cur_sig:
            return
        for sym_src in (cloud_sym, remote_sym):
            if os.path.exists(sym_src) and os.path.getsize(sym_src) > 0:
                try:
                    with open(sym_src, "r", encoding="utf-8") as f:
                        c_rows = [r for r in csv.DictReader(f) if r["date"][:10]>=START
                                  and r["game_id"] not in REMOVED[league]]
                    if c_rows:
                        _upsert_symmetry_log_rows_unlocked(c_rows, league=league, from_cloud_merge=True)
                except Exception:
                    pass
        m_frames = []
        for m_src in (cloud_m, remote_m, matches_path):
            if os.path.exists(m_src) and os.path.getsize(m_src) > 0:
                try:
                    df_part = pd.read_csv(m_src)
                    if not df_part.empty:
                        m_frames.append(df_part)
                except Exception:
                    pass
        if m_frames:
            try:
                df_merged = pd.concat(m_frames, ignore_index=True)
                df_merged = df_merged[(df_merged["date"].astype(str).str[:10]>=START)
                                      & ~df_merged["game_id"].isin(REMOVED[league])].copy()
                if "game_id" in df_merged.columns and "total_score" in df_merged.columns:
                    df_merged["game_id"] = df_merged["game_id"].astype(str).str.strip()
                    df_merged = df_merged[df_merged["game_id"].str.startswith("CB-")].copy()
                    for _mc in ("home_q1", "away_q1", "home_q2", "away_q2", "home_q3", "away_q3", "home_q4", "away_q4", "total_score"):
                        if _mc in df_merged.columns:
                            df_merged[_mc] = pd.to_numeric(df_merged[_mc], errors="coerce")
                    df_merged = df_merged.dropna(subset=["home_q1", "away_q1", "home_q2", "away_q2", "home_q3", "away_q3", "home_q4", "away_q4", "total_score"]).copy()
                    df_merged = df_merged[df_merged["total_score"] > 0].copy()
                    df_merged = (
                        df_merged.sort_values("date")
                        .drop_duplicates(subset=["game_id"], keep="last")
                    )
                tmp_m = f"{matches_path}.{threading.get_ident()}.tmp"
                df_merged.to_csv(tmp_m, index=False, encoding="utf-8")
                os.replace(tmp_m, matches_path)
            except Exception:
                pass
        _LAST_MERGE_SIG[league] = cur_sig


def _scrape_single_league(domain: str, league: str = "nba", force_manual: bool = False, *, background=False) -> int:
    cfg = get_league_config(league)
    paths = _get_scraper_paths(league)
    tag = cfg["key"].upper()
    q_len = float(cfg["quarter_length"])
    q_secs = q_len * 60.0
    close_min = float(cfg["close_min"])
    pace_ppm = float(cfg.get("pace_pts_per_min", 4.4))
    barem_ranges = cfg["barem_ranges"]
    init_csv(league)
    if not background:
        merge_cloud_backups(league)
    start_ts = time.time()

    health = {}
    api_games = fetch_all_live_games_via_api(domain, league=league, health=health)
    source = "api" if api_games else "ssr" if not health.get("ok") else "api_empty"
    if api_games or (health.get("ok") and not health.get("targets")):
        print(f"[{tag}] Found {len(api_games)} active {cfg['short_name']} matches via LiveFeed API.")
    elif background:
        # Never execute page scripts on a publishing runner.
        raise ConnectionError("Live API unavailable")
    else:
        try:
            match_urls = fetch_active_match_urls(domain, league=league)
        except Exception as e:
            print(f"[{tag}] Primary domain fetch failed ({e}), refreshing mirror...")
            domain = discover_active_domain(force_refresh=True)
            try:
                match_urls = fetch_active_match_urls(domain, league=league)
            except Exception as e2:
                print(f"[{tag}] Mirror fetch failed ({e2})")
                match_urls = []
        print(f"[{tag}] Found {len(match_urls)} active {cfg['short_name']} matches via SSR fallback.")
        for match_url in match_urls:
            d = extract_ssr_match_data(match_url)
            if "error" not in d:
                source = "ssr"
                api_games.append(d)

    if not api_games and (not health.get("ok") or health.get("targets")):
        raise ConnectionError("Canlı liste doğrulanamadı. Son kayıt korundu.")

    matches_path = paths["matches_path"]
    if not os.path.exists(matches_path) and os.path.exists(paths["seed_matches"]) and not _IS_GH_ACTIONS:
        try:
            import shutil
            shutil.copyfile(paths["seed_matches"], matches_path)
        except Exception:
            pass
    ts_file = paths["ts_file"]
    log_timestamps = {}
    if os.path.exists(ts_file):
        try:
            with open(ts_file, "r", encoding="utf-8") as f:
                log_timestamps = json.load(f)
        except Exception:
            log_timestamps = {}

    recommended_poll_speed = 180
    live_cards = []

    for data in api_games:
        game_id_str = f"CB-{data.get('id')}"
        if game_id_str in REMOVED[league]:
            continue
        team1 = str(data.get("team1", "")).strip()
        team2 = str(data.get("team2", "")).strip()
        if not (_is_valid_cyber_match(team1) and _is_valid_cyber_match(team2)):
            continue
        total_home = int(data.get("score1") or 0)
        total_away = int(data.get("score2") or 0)

        if data.get("isNotStarted") or (total_home == 0 and total_away == 0 and not data.get("periodScores")):
            print(f"  [{tag}] PRE-GAME: {team1} vs {team2} has not started yet.")
            live_cards.append(
                {
                    "game_id": game_id_str,
                    "league": cfg["key"],
                    "team_home": team1,
                    "team_away": team2,
                    "home_score": 0,
                    "away_score": 0,
                    "quarter": 1,
                    "elapsed_mins": 0.0,
                    "remaining_mins": q_len,
                    "status": "PRE_GAME",
                    "completed_quarters": [],
                    "live_q_score": "0-0",
                    "odds": {},
                    "is_barem_open": False,
                    "updated_at": datetime.now(TR_TZ).strftime("%H:%M:%S"),
                }
            )
            continue

        raw_q = data.get("quarter")
        try:
            current_quarter = int(raw_q) if raw_q is not None else 1
        except Exception:
            current_quarter = 1

        period_scores = data.get("periodScores") or []
        if len(period_scores) > current_quarter:
            current_quarter = len(period_scores)
        current_quarter = max(1, min(5, current_quarter))

        completed_quarters = []
        home_live_score = 0
        away_live_score = 0
        for q_idx, ps in enumerate(period_scores):
            q_num = q_idx + 1
            h_s = int(ps.get("firstTeamScoreLabel", 0) or 0)
            a_s = int(ps.get("secondTeamScoreLabel", 0) or 0)
            if q_num < current_quarter:
                completed_quarters.append((h_s, a_s))
            elif q_num == current_quarter:
                home_live_score = h_s
                away_live_score = a_s

        # Recover true cumulative score if BetB2B briefly emits a quarter-only total at halftime
        ps_cum_h = sum(q[0] for q in completed_quarters) + home_live_score
        ps_cum_a = sum(q[1] for q in completed_quarters) + away_live_score
        if (ps_cum_h + ps_cum_a) > (total_home + total_away) and ps_cum_h >= total_home and ps_cum_a >= total_away:
            total_home = ps_cum_h
            total_away = ps_cum_a

        time_in_seconds = float(data.get("timeInSeconds") or 0.0)
        # At Q2 tip-off the continuous game clock is exactly one period.
        q2_start = (current_quarter == 2 and time_in_seconds == q_secs
                    and len(period_scores) >= 2 and home_live_score == away_live_score == 0
                    and completed_quarters == [(total_home, total_away)])
        if time_in_seconds > q_secs or q2_start:
            total_match_elapsed = time_in_seconds / 60.0
            quarter_elapsed = max(0.0, total_match_elapsed - (current_quarter - 1) * q_len)
        elif time_in_seconds > 0:
            quarter_elapsed = time_in_seconds / 60.0
            total_match_elapsed = (current_quarter - 1) * q_len + quarter_elapsed
        else:
            est_q_mins = min(q_len, (home_live_score + away_live_score) / pace_ppm)
            quarter_elapsed = est_q_mins
            total_match_elapsed = (current_quarter - 1) * q_len + quarter_elapsed

        remaining_mins = max(0.0, min(q_len, q_len - quarter_elapsed))
        dec_min_int = int(cfg["decision_min"])
        eff_min_int = int(total_match_elapsed)
        check_time = f"Q{current_quarter} - Minute {eff_min_int}"

        odds_dict = {}
        for o in data.get("outcomes", []):
            if o.get("isLocked"):
                continue
            b_name = _map_barem_name(o.get("name", ""), o.get("params", []), o.get("parameter"), league=league)
            if not b_name:
                continue
            coef_str = str(o.get("coefView", "")).strip()
            if coef_str and coef_str != "-":
                try:
                    val = float(coef_str.replace(",", "."))
                    if val > 1.0:
                        odds_dict[b_name] = val
                except Exception:
                    pass

        full_odds = {b[0]: odds_dict.get(b[0], 99.0) for b in barem_ranges}

        is_barem_open = bool(odds_dict) and total_match_elapsed < close_min

        req_interval = get_required_interval(total_match_elapsed, close_min=close_min)
        recommended_poll_speed = min(recommended_poll_speed, req_interval)
        if background and current_quarter == 3 and close_min-3 <= total_match_elapsed < close_min:
            # Keep scanning through temporary market locks, even with no odds.
            cap = 2 if total_match_elapsed >= close_min-1 else 3
            recommended_poll_speed = min(recommended_poll_speed, cap)

        live_cards.append(
            {
                "game_id": game_id_str,
                "league": cfg["key"],
                "team_home": team1,
                "team_away": team2,
                "home_score": total_home,
                "away_score": total_away,
                "quarter": current_quarter,
                "elapsed_mins": round(total_match_elapsed, 1),
                "remaining_mins": round(remaining_mins, 1),
                "check_time": check_time,
                "status": "BAREM_OPEN" if is_barem_open else "WAITING_FINAL",
                "completed_quarters": completed_quarters,
                "live_q_score": f"{home_live_score}-{away_live_score}",
                "odds": odds_dict,
                "clock_raw_sec": data.get("timeInSeconds"),
                "elapsed_sec": round(total_match_elapsed * 60),
                "clock_source": "estimated" if time_in_seconds <= 0 else (
                    "game" if time_in_seconds > q_secs or q2_start else "quarter"),
                "locked_count": sum(bool(o.get("isLocked")) for o in data.get("outcomes", [])),
                "score_raw": [data.get("score1"), data.get("score2")],
                "score_matches_periods": (ps_cum_h, ps_cum_a) == (total_home, total_away),
                "is_barem_open": is_barem_open,
                "updated_at": datetime.now(TR_TZ).strftime("%H:%M:%S"),
            }
        )

        if background and time_in_seconds > 0:
            alt = data.get("list_clock")
            if str(alt).isdigit():
                alt = int(alt)
            live_cards[-1].update(clock_check(league,game_id_str,round(total_match_elapsed*60),
                                              time.monotonic(),alt))
            if live_cards[-1].get("clock_alert") and current_quarter == 3:
                recommended_poll_speed = min(recommended_poll_speed,2)
        if os.environ.get("STANDBY_ONLY") == "1":
            continue
        # STRICT RULE: Never log snapshots to symmetry log after close_min or when barem is closed!
        if total_match_elapsed >= close_min or not is_barem_open:
            print(
                f"  [{tag} SKIP CSV] {team1} vs {team2} ({check_time}, Score {total_home}-{total_away}): "
                f"Minute >= {int(close_min)} or Barem closed. Waiting for final result only."
            )
            continue

        # Keep the real minute. Early last-minute prices remain in the raw index only.
        if not (current_quarter-1)*q_len <= total_match_elapsed < current_quarter*q_len:
            continue
        if background:
            if time_in_seconds <= 0 or not live_cards[-1]["score_matches_periods"]:
                continue
            if sum(1.001 < v < 85 for v in full_odds.values()) < 2:
                continue
        if eff_min_int == dec_min_int and total_match_elapsed < close_min-0.58:
            continue
        now_ts = time.time()
        if background and log_timestamps.get(game_id_str) == check_time:
            continue
        last_game_ts = log_timestamps.get(game_id_str, 0)
        elapsed_since_last = 0 if background else now_ts - last_game_ts
        is_closing_lock_moment = (eff_min_int == dec_min_int)

        if background or force_manual or is_closing_lock_moment or (elapsed_since_last >= req_interval - 2):
            row = {
                "game_id": game_id_str,
                "game_name": f"{team1} vs {team2}",
                "date": datetime.now(TR_TZ).strftime("%Y-%m-%d"),
                "check_time": check_time,
                "current_score": f"{total_home}-{total_away}",
            }
            for b_name, col_name in cfg["barem_odd_cols"].items():
                row[col_name] = full_odds[b_name]
            row["status"] = "PENDING"
            if background:
                from archive_repair import add_live
                add_live(paths["csv_path"],cfg,row)
            else:
                upsert_symmetry_log_row(row, league=league)
            log_timestamps[game_id_str] = check_time if background else now_ts
            with open(ts_file, "w", encoding="utf-8") as f:
                json.dump(log_timestamps, f)

            print(
                f"  [{tag} LOGGED] {team1} vs {team2} | {check_time} | Score: {total_home}-{total_away} | "
            )
        else:
            rem_wait = int(req_interval - elapsed_since_last)
            print(f"  [{tag} THROTTLED] {team1} vs {team2} ({check_time}): next log in {rem_wait}s.")

    record_scan(BASE_DIR, league, source, start_ts, live_cards)
    live_poll_speed = min(12, recommended_poll_speed)

    state_payload = {
        "scan_started": start_ts,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "timestamp": time.time(),
        "league": cfg["key"],
        "domain": domain,
        "recommended_poll_speed": live_poll_speed,
        "duration_sec": round(time.time() - start_ts, 2),
        "live_matches": live_cards,
    }
    tmp_state = f"{paths['state_file']}.{threading.get_ident()}.tmp"
    with open(tmp_state, "w", encoding="utf-8") as f:
        json.dump(state_payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_state, paths["state_file"])

    if background:
        return live_poll_speed
    try:
        now_settle = time.time()
        last_settle = _LAST_SETTLE_TS.get(league, 0.0)
        if force_manual or (now_settle - last_settle >= 90.0):
            _LAST_SETTLE_TS[league] = now_settle
            pull_today_results(only_tracked=False, days_back=1, league=league)
            auto_settle_checkpoints(league=league)
    except Exception as e:
        print(f"[{tag}] Auto-settle warning: {e}")

    print(f"[{tag} POLL_SPEED] {live_poll_speed} (Completed in {round(time.time() - start_ts, 2)}s)")
    return live_poll_speed


def run_auto_scraper(force_manual=False, league: str = "all"):
    domain = discover_active_domain()
    print(f"[v2.1 Multi-League Engine] Active 1xBet/Mirror domain: {domain}")
    leagues = ("nba", "nba2k27", "euro") if str(league or "all").lower() == "all" else (str(league).lower(),)
    def scan(lg):
        try:
            return _scrape_single_league(domain, league=lg, force_manual=force_manual)
        except Exception as e:
            print(f"[{lg.upper()}] Scrape cycle error: {e}")
            return 5
    with ThreadPoolExecutor(max_workers=len(leagues)) as pool:
        poll_speeds = list(pool.map(scan, leagues))
    return min(poll_speeds) if poll_speeds else 20


run_single_cycle = run_auto_scraper


if __name__ == "__main__":
    force_flag = "--manual" in sys.argv
    arg_league = "all"
    for arg in sys.argv[1:]:
        if arg.startswith("--league="):
            arg_league = arg.split("=", 1)[1].strip().lower()
    run_auto_scraper(force_manual=force_flag, league=arg_league)
