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
