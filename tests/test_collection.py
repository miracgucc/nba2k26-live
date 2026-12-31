import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_live_auto_scraper as scraper
from league_config import LEAGUE_CONFIGS, get_csv_headers


class CollectionTests(unittest.TestCase):
    def test_only_audited_games_removed(self):
        from active_period import REMOVED,prune_csv,keep_prematch
        self.assertEqual({k:len(v) for k,v in REMOVED.items()},{"nba":7,"nba2k27":7,"euro":12})
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"active.csv"
            for league,removed in REMOVED.items():
                for gid in removed:
                    self.assertFalse(keep_prematch(gid[3:],dict(league=league)))
                for repeat in (1,3):
                    header=b"game_id,date,notes\r\n"
                    kept=b"CB-555,2026-12-27,locked\r\nCB-556,2026-12-27,missing\r\n"
                    rows=b"".join(f"{gid},2026-12-27,gap\r\n".encode() for gid in removed)
                    path.write_bytes(header+rows*repeat+kept)
                    self.assertEqual(prune_csv(path,league),repeat*len(removed))
                    self.assertEqual(path.read_bytes(),header+kept)
                    self.assertEqual(prune_csv(path,league),0)

    def test_active_period(self):
        from active_period import prune_csv
        from cloud_collector import coverage
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"live.csv"
            header=b"\xef\xbb\xbfgame_id,date,name\r\n"
            old=b"x,2026-12-20 23:59,X\r\n"
            keep=b'y,2026-12-21 00:00,"A,\r\nB"\r\nz,2027-01-01,C\n'
            file.write_bytes(header+old+keep)
            self.assertEqual(prune_csv(file),1)
            self.assertEqual(prune_csv(file),0)
            self.assertEqual(file.read_bytes(),header+keep)
            file.write_bytes(header+old+b"x,invalid,X")
            with self.assertRaises(ValueError):
                prune_csv(file)
            self.assertEqual(file.read_bytes(),header+old+b"x,invalid,X")
        for cfg in LEAGUE_CONFIGS.values():
            matches=[dict(game_id=str(i),date=f"2026-12-{i}") for i in (20,21)]
            rows=[dict(game_id="20",date="2026-12-20",check_time="Q1 - Minute 1")]
            result=coverage(cfg,matches,rows)
            self.assertEqual(list(result["days"]),["2026-12-21"])
            self.assertFalse(result["awaiting_result"])

    def test_rotation_needs_fresh_quiet_leagues(self):
        import cloud_collector as cloud
        import time
        from observations_store import record_scan
        with tempfile.TemporaryDirectory() as root, patch.object(cloud,"ROOT",Path(root)/"observations"):
            self.assertFalse(cloud.rotation_safe(time.time()))
            for lg in LEAGUE_CONFIGS:
                record_scan(root,lg,"api",time.time(),[])
            self.assertTrue(cloud.rotation_safe(time.time()))
            self.assertFalse(cloud.rotation_safe(time.time()+30))
            for lg,cfg in LEAGUE_CONFIGS.items():
                for q,sec in [(3,cfg["decision_min"]*60),(2,cfg["quarter_length"]*120-60)]:
                    record_scan(root,lg,"api",time.time(),[dict(quarter=q,elapsed_sec=sec)])
                    self.assertFalse(cloud.rotation_safe(time.time()))
                record_scan(root,lg,"api",time.time(),[])

    def test_missing_and_insufficient_are_distinct(self):
        from cloud_collector import coverage
        from archive_repair import observe
        for lg,cfg in LEAGUE_CONFIGS.items():
            games = {}
            g = dict(league=lg,game_id="a",quarter=3,clock_source="game",
                     elapsed_sec=cfg["decision_min"]*60+26,
                     odds={next(iter(cfg["barem_odd_cols"])):2})
            observe(games,cfg,g,"utc")
            matches = [dict(game_id=k,date="2026-12-28") for k in "ab"]
            day = coverage(cfg,matches,[],games)["days"]["2026-12-28"]
            self.assertEqual((day["scanned"],day["insufficient_close"],day["covered"]),(1,1,0))
            self.assertEqual([x["scanned"] for x in day["details"]],[True,False])
            self.assertNotIn("close",games["a"])

    def test_mixed_market_arrays(self):
        from unittest.mock import MagicMock
        conn = MagicMock()
        response = conn.getresponse.return_value
        response.status = 200
        detail = dict(O1="A (cyber)",O2="B (cyber)",SC={"CP":3},GE=[dict(G=3319,E=[
            dict(C=2,P=165),[dict(C=3,P=175,B=True)],None])])
        response.read.side_effect = [json.dumps(dict(Value=v)).encode() for v in ([dict(I=42)],detail)]
        with patch.object(scraper,"_open_keepalive_results_conn",return_value=(conn,"offline")):
            games = scraper.fetch_all_live_games_via_api()
        self.assertEqual([x["isLocked"] for x in games[0]["outcomes"]],[False,True])

    def test_boundary_quality(self):
        from cloud_collector import coverage
        for cfg in LEAGUE_CONFIGS.values():
            m, n = int(2*cfg["quarter_length"]), cfg["decision_min"]
            match = dict(game_id="x",date="2026-12-28",home_q1=20,away_q1=22,
                         home_q2=21,away_q2=20,home_total=80,away_total=82)
            rows = [dict(game_id="x",check_time=f"Q{q} - Minute {t}",current_score=s,
                         **{c:2 for c in cfg["barem_odd_cols"].values()})
                    for q,t,s in [(2,m-1,"39-41"),(2,m,"20-22"),(3,n,"60-61")]]
            def day():
                return coverage(cfg,[match],rows)["days"][match["date"]]
            self.assertTrue(day()["details"][0]["q2_isolated"])
            self.assertEqual(day()["covered"],1)
            rows[1]["current_score"]="19-22"
            self.assertEqual(day()["covered"],0)
            rows[1]["current_score"]="20-22"
            rows[2]["current_score"]="38-60"
            self.assertEqual(day()["covered"],0)
            rows.pop()
            self.assertEqual(day()["missing_close"],["x"])
            # Text sorting puts "10" before "9" at a shared quarter boundary.
            rows[0].update(check_time=f"Q2 - Minute {m//2}",current_score="10-11")
            rows[1].update(check_time=f"Q1 - Minute {m//2}",current_score="9-11")
            self.assertNotEqual(day()["details"][0]["reason"],"Skor kontrolü gerekli")
            rows[0]["current_score"]="8-11"
            self.assertEqual(day()["details"][0]["reason"],"Skor kontrolü gerekli")

    def test_q2_clock(self):
        for league,cfg in LEAGUE_CONFIGS.items():
            with tempfile.TemporaryDirectory() as root, patch.multiple(
                scraper, BASE_DIR=root, _IS_GH_ACTIONS=True, _LAST_SETTLE_TS={}
            ), patch.object(scraper,"pull_today_results"), patch.object(
                scraper,"auto_settle_checkpoints"), patch.object(
                scraper,"fetch_all_live_games_via_api") as fetch, patch("archive_repair.add_live") as add:
                length = int(cfg["quarter_length"])
                game = dict(id=999999998,team1="A (cyber)",team2="B (cyber)",score1=20,score2=22,
                            quarter=2,timeInSeconds=length*60,
                            periodScores=[dict(firstTeamScoreLabel=20,secondTeamScoreLabel=22),
                                          dict(firstTeamScoreLabel=0,secondTeamScoreLabel=0)],
                            outcomes=[dict(name=k,coefView="2.1") for k in ("161-170","171-180")])
                fetch.return_value=[game]
                scraper._scrape_single_league("offline",league,background=True)
                self.assertEqual(add.call_args.args[2]["check_time"],f"Q2 - Minute {length}")
                game["periodScores"][1]["firstTeamScoreLabel"]=18
                game["score1"]=38
                scraper._scrape_single_league("offline",league,background=True)
                self.assertEqual(add.call_count,1)
                game.update(quarter=3,outcomes=[dict(name="161-170",coefView="2.1",isLocked=True)])
                game["id"]=999999997
                for remaining,delay in [(170,3),(30,2)]:
                    game["timeInSeconds"]=cfg["close_min"]*60-remaining
                    with patch("quality_watch._clocks",{}):
                        self.assertEqual(scraper._scrape_single_league("offline",league,background=True),delay)
                self.assertEqual(add.call_count,1)

    def test_scans_and_legacy_rows(self):
        for league, cfg in LEAGUE_CONFIGS.items():
            with self.subTest(league=league), tempfile.TemporaryDirectory() as root, patch.multiple(
                scraper, BASE_DIR=root, _IS_GH_ACTIONS=True, _LAST_SETTLE_TS={}
            ), patch.object(scraper, "pull_today_results"), patch.object(
                scraper, "auto_settle_checkpoints"
            ), patch.object(scraper, "fetch_all_live_games_via_api") as fetch:
                game = dict(id=999999999, team1="A (cyber)", team2="B (cyber)",
                            score1=55, score2=60, quarter=3,
                            timeInSeconds=cfg["close_min"]*60-20,
                            outcomes=[dict(name="161-170",coefView="2.1")])
                fetch.return_value = [game]
                scraper._scrape_single_league("offline", league, True)
                game.update(timeInSeconds=0, outcomes=[])
                scraper._scrape_single_league("offline", league, True)
                folder = Path(root)/"observations"/league
                with gzip.open(next(folder.glob("*.gz")), "rt", encoding="utf8") as f:
                    first, last = map(json.loads, f)
                self.assertEqual(first["games"][0]["odds"], {"161-170":2.1})
                self.assertEqual(last["games"][0]["clock_source"], "estimated")
                self.assertEqual(last, json.loads((folder/"latest.json").read_bytes()))
                self.assertNotIn("predicted_total", first["games"][0])
                with open(scraper._get_scraper_paths(league)["csv_path"], encoding="utf-8-sig") as f:
                    rows = csv.DictReader(f)
                    self.assertEqual(rows.fieldnames,get_csv_headers(league))
                    self.assertEqual(len(list(rows)),1)

    def test_slow_league_does_not_block_others(self):
        import cloud_collector as cloud
        import threading
        blocked, release = threading.Event(), threading.Event()
        seen = {k:threading.Event() for k in ("nba","nba2k27")}
        def scan(domain, league, background):
            if league == "euro":
                blocked.set()
                release.wait(5)
            elif blocked.wait(2):
                seen[league].set()
            return 3
        with patch.object(cloud,"stop",threading.Event()), patch.object(
            cloud,"pull_today_results"), patch.object(scraper,"_scrape_single_league",scan):
            workers = cloud.start_workers("offline")
            try:
                self.assertTrue(all(event.wait(3) for event in seen.values()))
            finally:
                cloud.stop.set()
                release.set()
                for w in workers:
                    w.join(2)

    def test_coverage(self):
        from cloud_collector import coverage
        for cfg in LEAGUE_CONFIGS.values():
            minute = cfg["decision_min"]
            self.assertEqual(scraper.get_required_interval(minute+0.5,cfg["close_min"]),3)
            games = [dict(game_id=g,date="2026-12-22") for g in "abc"]
            rows = [dict(game_id=g,check_time=f"Q3 - Minute {minute}",
                         **{c:2 for c in cfg["barem_odd_cols"].values()}) for g in "abd"]
            rows[1]["check_time"] = f"Q3 - Minute {minute-1}"
            report = coverage(cfg,games,rows)
            day = report["days"]["2026-12-22"]
            self.assertEqual(day["covered"],1)
            self.assertEqual(day["missed_games"],["c"])
            self.assertEqual(day["missing_close"],["b"])
            self.assertEqual(report["awaiting_result"],["d"])

    def test_monitor(self):
        from check_health import stale
        report = {"generated":1000,"started":950,"workers":{}}
        self.assertFalse(stale(report,1001))
        self.assertIn("publisher",stale(report,1200))
        report["generated"] = 1200
        self.assertEqual(set(stale(report,1200)),set(LEAGUE_CONFIGS))
        self.assertIn("euro_results",stale(report,1700))

    def test_backfill_schedule(self):
        import cloud_collector as cloud
        with patch.object(cloud,"pull_today_results") as pull:
            refresh = cloud.results("euro")
            refresh()
            refresh()
            self.assertEqual([call.kwargs["days_back"] for call in pull.call_args_list],[7,1])

    def test_repair_replay(self):
        from archive_repair import repair
        from observations_store import record_scan
        import time
        for league,cfg in LEAGUE_CONFIGS.items():
            with tempfile.TemporaryDirectory() as root:
                folder = Path(root)/"observations"/league
                path = Path(root)/"minutes.csv"
                with path.open("w",newline="") as f:
                    csv.writer(f).writerow(get_csv_headers(league))
                n = cfg["decision_min"]
                match = dict(game_id="a",home_team="A",away_team="B",date="2026-12-24",
                             home_total="90",away_total="99",total_score="189")
                game = dict(league=league,game_id="a",quarter=3,clock_source="game",
                            elapsed_sec=n*60+20,home_score=62,away_score=63,score_matches_periods=True,
                            odds={b:2 for b in list(cfg["barem_odd_cols"])[:2]})
                def scan():
                    record_scan(root,league,"api",time.time(),[game])
                    return repair(folder,cfg,[match],path)
                games, fixes = scan()
                self.assertFalse(fixes)
                game["elapsed_sec"] += 10
                game["clock_source"] = "estimated"
                self.assertFalse(scan()[1])
                game["clock_source"] = "game"
                game["score_matches_periods"] = False
                self.assertFalse(scan()[1])
                game["score_matches_periods"] = True
                games, fixes = scan()
                self.assertEqual(fixes["a"][str(n)]["sec"],n*60+30)
                data = path.read_bytes()
                game["elapsed_sec"] += 5
                games,_ = scan()
                self.assertEqual(path.read_bytes(),data)
                points = games["a"]["minutes"][str(n)]
                self.assertEqual(points["first"]["sec"],n*60+20)
                self.assertEqual(points["last"]["sec"],n*60+35)
                with path.open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows),1)
                self.assertEqual(rows[0]["actual_score"],"90-99")
