import json
import unittest
from unittest.mock import patch
import pandas as pd
import evaluation as ev
import publish_evaluation as job


def synthetic(lg):
    cfg=ev.LEAGUE_CONFIGS[lg]
    logs=[]
    matches=[]
    labels=list(cfg["barem_odd_cols"])
    dates=["2026-12-26 23:59","2026-12-27 00:00","2027-01-09 23:59","2027-01-10 00:00"]
    for i,date in enumerate(dates):
        gid=f"demo{i}"
        total=145 if lg=="euro" else 175
        matches.append(dict(date=date,game_id=gid,home_total=80,away_total=total-80,total_score=total))
        prices={k:99 for k in labels}
        prices.update({labels[2]:2.0,labels[1]:2.2})
        logs.append(dict(game_id=gid,check_time=f"Q3 - Minute {cfg['decision_min']}",
                         current_score="60-52",actual_range=labels[2],
                         **{col:prices[b] for b,col in cfg["barem_odd_cols"].items()}))
    def load(path):
        for key,records in [("log",logs),("matches",matches)]:
            if path==cfg["files"][key+"_cloud"]:
                return pd.DataFrame(records).to_csv(index=False).encode()
        assert path.startswith("observations/"+lg+"/")
        n=cfg["decision_min"]
        point={"first":{"odds":prices}}
        return json.dumps({"games":{"demo1":{"minutes":{str(n):point,str(n-1):point}}}}).encode()
    return load


class FrozenTest(unittest.TestCase):
    def test_discovery_all_periods(self):
        d=pd.read_csv(ev.ROOT/"kesif.csv")
        x=pd.read_csv(ev.ROOT/"oran_gecisleri.csv")
        r=ev.registry()
        for lg,title in ev.NAMES.items():
            z=x[(x.lig==title)&(x.dakika==ev.LEAGUE_CONFIGS[lg]["decision_min"])].set_index("id")
            g=d[d.lig==title].set_index("id").join(z[["degisti","fark","yeni"]].rename(columns={"degisti":"switch","fark":"delta"}))
            for prefix,part in [("",g),("ilk_",g[g.donem=="20–23"]),("son_",g[g.donem=="24–26"])]:
                result=ev.score(lg,part)
                for row in r[r.lig==title].to_dict("records"):
                    self.assertEqual(result[row["key"]],[row[prefix+"n"],row[prefix+"isabet"]])

    def test_lock(self):
        for instant,expected in [(ev.END-ev.timedelta(seconds=1),False),(ev.END,True)]:
            with patch.object(ev,"datetime") as clock:
                clock.now.return_value=instant
                self.assertEqual(ev.unlocked(),expected)
        with patch.object(ev,"unlocked",return_value=False),patch.object(job,"unlocked",return_value=False),patch.object(job,"git") as git:
            job.main()
            git.assert_not_called()
            with self.assertRaises(PermissionError):
                ev.evaluate("nba",self.fail)

    def test_synthetic_boundaries(self):
        with patch.object(ev,"unlocked",return_value=True):
            for lg in ev.NAMES:
                result=ev.evaluate(lg,synthetic(lg))
                self.assertEqual((result["eligible"],result["movement"],result["total"]),(2,1,2))
                rows=ev.comparison(lg,result)
                self.assertEqual(len(rows),ev.EXPECTED[ev.NAMES[lg]])
                self.assertEqual(rows.iloc[0].test,100)
                self.assertTrue(rows[rows.test_n==0].test.isna().all())
                self.assertEqual(rows[(rows.hedef=="F1")&(rows.kosul=="Favori sabit")].test_n.iloc[0],1)
