import unittest
from unittest.mock import patch
import time

import pandas as pd
from streamlit.testing.v1 import AppTest
from court import market, replay, snapshot_age, team_form
from period_predictor import get_league_config


class CourtTests(unittest.TestCase):
    def test_market(self):
        table, margin = market(["A","B"], {"A":2,"B":1.8}, {"A":55,"B":45})
        self.assertAlmostEqual(table["Marjsız %"].sum(), 100)
        self.assertAlmostEqual(margin, 100/18)
        self.assertAlmostEqual(table.iloc[0]["EV %"], 10)

    def test_partial(self):
        table, margin = market(["A","B"], {"A":2,"B":99}, {"A":55})
        self.assertIsNone(margin)
        self.assertEqual(len(table), 1)
        self.assertTrue(table["EV %"].isna().all())

    def test_age(self):
        self.assertIsNone(snapshot_age({"timestamp":11},10))
        self.assertEqual(snapshot_age({"scan_started":1,"timestamp":9},50),49)

    def test_backtest(self):
        cfg = {"barem_odd_cols":{"A":"x","B":"y"}, "barem_prob_cols":{"A":"p","B":"q"}}
        row = dict(game_id="1",game_name="X", date="2026",check_time="Q3 - Minute 25",
                   status="COMPLETED",actual_range="A",x=2,y=2,p=60,q=40)
        log = pd.DataFrame([row,row,dict(row,game_id="2",actual_range="B"),
                            dict(row,game_id="3",status="PENDING")])
        self.assertEqual(replay(log,cfg,25,0).Net.tolist(),[1,-1])
        self.assertTrue(replay(log,cfg,26,0).empty)

    def test_form(self):
        df = pd.DataFrame([dict(home_team="A",away_team="B",home_total=80,away_total=92,total_score=172)])
        self.assertEqual(team_form(df).loc["B","Galibiyet %"],100)

    def test_live(self):
        names = list(get_league_config("nba")["barem_odd_cols"])
        game = dict(game_id="test", team_home="A",team_away="B",home_score=30,away_score=25,
                    quarter=2,elapsed_mins=14,is_barem_open=True,odds={names[0]:2},
                    barem_probs={k:100 if i==0 else 0 for i,k in enumerate(names)})
        state = dict(timestamp=time.time(),live_matches=[game])
        with patch("court_ui.snapshot",return_value=state), patch("court_ui.archive",return_value=pd.DataFrame()):
            app = AppTest.from_file("app.py",default_timeout=15).run()
            self.assertFalse(app.exception)
            app.button[2].click().run()
            self.assertTrue(app.session_state["tickets"])
            state["timestamp"] += 0.001
            game["odds"][names[0]]=2.25
            app.run()
            self.assertEqual(app.dataframe[0].value["Oran farkı"].iloc[0],0.25)
            state["timestamp"] -= 100
            app.run()
            self.assertFalse(app.dataframe)
            for page in app.radio[1].options[1:]:
                app.radio[1].set_value(page).run()
                self.assertFalse(app.exception)
