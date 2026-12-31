import json
import os
import tempfile
import time
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
import standby
import cloud_collector as cloud
import run_live_auto_scraper as scraper
from archive_repair import observe
from quality_watch import clock_check
from observations_store import record_scan
from league_config import LEAGUE_CONFIGS


def sample(lg,sec):
    cfg = LEAGUE_CONFIGS[lg]
    return dict(league=lg,game_id="x",quarter=3,clock_source="game",elapsed_sec=sec,
                home_score=30,away_score=34,score_matches_periods=True,
                odds={name:2 for name in list(cfg["barem_odd_cols"])[:2]})


class QualityTests(unittest.TestCase):
    def test_stationary_jump_reverse(self):
        for lg in LEAGUE_CONFIGS:
            self.assertFalse(clock_check(lg,"test",1500,0))
            self.assertFalse(clock_check(lg,"test",1500,34))
            self.assertEqual(clock_check(lg,"test",1500,35,1550)["clock_check"],"disagree")
            self.assertEqual(clock_check(lg,"test",1700,55,1700)["clock_alert"],"jump")
            self.assertEqual(clock_check(lg,"test",1600,56)["clock_alert"],"reverse")

    def test_direct_lookup_during_list_gap(self):
        for lg in LEAGUE_CONFIGS:
            conn = MagicMock()
            r = conn.getresponse.return_value
            r.status=200
            item = dict(I=123,O1="A (cyber)",O2="B (cyber)",SC=dict(CP=3,TS=1450))
            detail = dict(item,SC=dict(CP=3,TS=1470))
            r.read.side_effect = [json.dumps(dict(Value=v)).encode() for v in ([item],detail,[],detail,[],dict(detail,I=999))]
            with patch.object(scraper,"_recent_ids",{}), patch.object(scraper,"_open_keepalive_results_conn",return_value=(conn,"offline")):
                self.assertEqual(scraper.fetch_all_live_games_via_api(league=lg)[0]["list_clock"],1450)
                self.assertEqual(scraper.fetch_all_live_games_via_api(league=lg)[0]["timeInSeconds"],1470)
                self.assertFalse(scraper.fetch_all_live_games_via_api(league=lg))

    def test_daily_separation(self):
        for lg,cfg in LEAGUE_CONFIGS.items():
            games={}
            n=cfg["decision_min"]
            g=sample(lg,n*60+25)
            observe(games,cfg,g,"utc")
            g.update(odds={},locked_count=1,elapsed_sec=n*60+26,clock_alert="jump",clock_check="disagree")
            observe(games,cfg,g,"utc")
            g.update(locked_count=0,elapsed_sec=(n-1)*60)
            observe(games,cfg,g,"utc")
            day=cloud.coverage(cfg,[dict(game_id="x",date="2027-01-01")],[],games)["tracking"][0]
            for key in ("Tarama yok","Kilit gözlendi","Oran yetersiz","Akış farkı","jump"):
                self.assertEqual(day[key],1)
            self.assertEqual(day["Tam"],0)
            self.assertEqual(day["Kapanış"],0)

    def test_git_relay(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,STANDBY_ONLY="1",GITHUB_RUN_ID="123"),patch.object(standby,"_buffer",{}):
            old=os.getcwd()
            try:
                os.chdir(tmp)
                def git(*args):
                    subprocess.check_call(["git",*args],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                git("init","--bare","remote")
                git("init")
                git("config","user.name","tests")
                git("config","user.email","test@example.org")
                git("remote","add","origin",Path("remote").resolve().as_uri())
                for lg,cfg in LEAGUE_CONFIGS.items():
                    n=cfg["decision_min"]
                    record_scan(tmp,lg,"api",time.time(),[sample(lg,n*60+25),sample(lg,1)])
                standby.send(Path("relay/123"))
                for lg,cfg in LEAGUE_CONFIGS.items():
                    record_scan(tmp,lg,"api",time.time(),[sample(lg,cfg["decision_min"]*60+26)])
                standby.send(Path("relay/123"))
                event=MagicMock()
                event.is_set.side_effect=[False,False,True]
                standby.receive(event)
                for lg,cfg in LEAGUE_CONFIGS.items():
                    merged=standby.supplement({},cfg)["x"]
                    self.assertTrue(merged["close"]["backup"])
                    self.assertEqual(merged["slots"][str(cfg["decision_min"])]["scans"],1)
                    primary={"x":{"minutes":{},"close":{"utc":"existing"}}}
                    self.assertEqual(standby.supplement(primary,cfg)["x"]["close"],{"utc":"existing"})
                    self.assertNotIn("slots",primary["x"])
                    import csv
                    from league_config import get_csv_headers
                    from archive_repair import repair
                    path=Path(lg+".csv")
                    with path.open("w",newline="") as f:
                        csv.writer(f).writerow(get_csv_headers(lg))
                    match=dict(game_id="x",date="2027-01-02",home_team="A",away_team="B",
                               home_total="80",away_total="83",total_score="163")
                    folder=Path(lg)
                    folder.mkdir()
                    _,fixes=repair(folder,cfg,[match],path)
                    self.assertTrue(fixes["x"][str(cfg["decision_min"])]["backup"])
                    before=path.read_bytes()
                    repair(folder,cfg,[match],path)
                    self.assertEqual(path.read_bytes(),before)
            finally:
                os.chdir(old)
