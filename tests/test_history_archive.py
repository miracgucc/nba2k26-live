import unittest
from datetime import datetime
from history_archive import normalize, separate_repeats, TR, windows


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.g=dict(champId=2935701,id=123,opp1="A",opp2="B",
                    dateStart=datetime(2026,1,1,tzinfo=TR).timestamp(),
                    score="99:96 (20:25,25:20,20:20,20:20,5:5,9:6)")

    def test_multiple_overtime(self):
        r=normalize("nba",self.g)
        self.assertEqual((r["ot_home"],r["ot_away"],r["ot_periods"]),(14,11,2))
        self.assertEqual(r["total_score"],195)
        self.assertFalse({"actual_range","odds","top_scorer"} & set(r))

    def test_calendar(self):
        self.assertEqual(len(list(windows())),177)
        for day,keep in [("2025-12-31 23:59",False),("2026-01-01 00:00",True),
                         ("2026-12-20 23:59",True),("2026-12-21 00:00",False)]:
            self.g["dateStart"]=datetime.fromisoformat(day).replace(tzinfo=TR).timestamp()
            self.assertEqual(bool(normalize("nba",self.g)),keep)

    def test_repeat_keeps_identity(self):
        row=normalize("nba",self.g)
        duplicate=dict(row,game_id="other",date="2026-01-01 00:30")
        tomorrow=dict(row,game_id="next",date="2026-01-02 00:00")
        kept,aliases=separate_repeats([row,duplicate,tomorrow])
        self.assertEqual(kept,[row,tomorrow])
        self.assertEqual(aliases,[dict(game_id="other",date=duplicate["date"],kept_id=row["game_id"])])

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            normalize("euro",self.g)
        for bad in ("","90:80 (90:80)","88:90 (20:20,20:20,20:20,20:20)",
                    "81:79 (20:20,20:20,20:20,20:19,1:0)"):
            with self.assertRaises(ValueError):
                normalize("nba",dict(self.g,score=bad))
