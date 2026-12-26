import unittest
import pandas as pd
from league_analysis import LEAGUE_CONFIGS, combine, movement_rows, rank, ROOT


class AnalysisTests(unittest.TestCase):
    def test_embargo_and_increment(self):
        dates = ["2026-12-26 23:59","2026-12-27 00:00","2027-01-09 23:59","2027-01-10 00:00","invalid"]
        for lg,c in LEAGUE_CONFIGS.items():
            with self.subTest(league=lg):
                n=c["decision_min"]
                matches,logs=[],[]
                for i,date in enumerate(dates):
                    matches.append(dict(game_id=str(i),date=date,home_team="A",away_team="B",
                                        home_total=80,away_total=80, total_score=160,is_ot=0,ot_home=0,ot_away=0,
                                        **{f"{side}_q{q}":20 for q in range(1,5) for side in ("home","away")}))
                    logs.append(dict(game_id=str(i),check_time=f"Q3 - Minute {n}",current_score="57-56",
                                     actual_range=None,**{col:2+j for j,col in enumerate(c["barem_odd_cols"].values())}))
                m,l=pd.DataFrame(matches),pd.DataFrame(logs)
                base=combine(lg,m.iloc[:3],l)
                self.assertEqual(len(base),159 if lg=="euro" else 202)
                self.assertEqual(base.kapali.sum(),dict(nba=72,nba2k27=61,euro=62)[lg])
                combined=combine(lg,m,l)
                self.assertEqual(set(combined.id)-set(base.id),{"3"})
                self.assertTrue(combined.id.is_unique)
                self.assertEqual(len(combine(lg,m,pd.concat([l,l]))),len(base))
                self.assertEqual(len(combine(lg,m,l.iloc[:3])),len(base))
                point={"first":{"odds":{"A":2,"B":3}}}
                minute={str(n):point,str(n-1):point}
                index={str(i):{"minutes":minute} for i in range(5)}
                self.assertEqual([r["id"] for r in movement_rows(lg,combined,index)],["3"])

    def test_equal_prices(self):
        self.assertEqual(rank({"A":2,"B":2}),(None,None))
        self.assertEqual(rank({"A":2,"B":3,"C":3}),("A",None))

    def test_frozen_inputs(self):
        g=pd.read_csv(ROOT/"kesif.csv")
        x=pd.read_csv(ROOT/"oran_gecisleri.csv")
        self.assertEqual(g.id.nunique(),563)
        self.assertEqual(len(g),563)
        self.assertTrue((g.tarih<"2026-12-27").all())
        self.assertEqual(len(x),13230)
        self.assertTrue(set(x.id)<=set(g.id))
        self.assertFalse(x.duplicated(["id","dakika"]).any())
