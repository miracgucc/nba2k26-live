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
