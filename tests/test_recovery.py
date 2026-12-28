import json
import subprocess
import unittest
from unittest.mock import patch
import cloud_collector as cloud
import collector_watch as watch


class RecoveryTests(unittest.TestCase):
    def test_double_timeout_keeps_same_lease(self):
        timeout = subprocess.TimeoutExpired("git", 1)
        with patch.object(cloud,"git",side_effect=[timeout,timeout,""]) as git, patch.object(cloud.time,"sleep"):
            self.assertEqual(cloud.deliver("old","ours",float("inf")),"ours")
            self.assertEqual(git.call_args_list[0],git.call_args_list[2])
            self.assertIn("--force-with-lease=refs/heads/live-data:old",git.call_args.args)

    def test_accepted_but_lost_reply(self):
        with patch.object(cloud,"git",side_effect=[subprocess.TimeoutExpired("git",1),"ours refs/heads/live-data"]):
            self.assertEqual(cloud.deliver("old","ours",0),"ours")

    def test_competing_writer(self):
        with patch.object(cloud,"git",side_effect=[subprocess.CalledProcessError(1,"git"),"other refs/heads/live-data"]):
            with self.assertRaises(RuntimeError):
                cloud.deliver("old","ours",float("inf"))

    def test_monitor(self):
        def report(t):
            return dict(generated=t,started=t,workers={k:{"ok":t} for k in watch.KEYS})
        with patch.object(watch.time,"sleep"),patch.object(watch.time,"time",return_value=1000):
            with patch.object(watch,"read_status",side_effect=[report(1),report(1),report(1001)]),patch.object(watch,"gh",side_effect=["[]",""]) as gh:
                self.assertTrue(watch.check())
                self.assertEqual(gh.call_count,2)
            with patch.object(watch,"read_status",return_value=report(1)),patch.object(watch,"gh",return_value=json.dumps([{"status":"in_progress"}])) as gh:
                self.assertFalse(watch.check())
                self.assertTrue(all(c.args[0]=="run" for c in gh.call_args_list))
            with patch.object(watch,"read_status",side_effect=[report(999),report(1001)]) as read:
                self.assertTrue(watch.check(True))
                self.assertEqual(read.call_count,2)

    def test_monitor_requires_all_workers(self):
        data=dict(generated=1010,started=1010,workers={})
        with patch.object(watch.time,"sleep"),patch.object(watch.time,"time",return_value=1000),patch.object(watch,"read_status",return_value=data),patch.object(watch,"gh",return_value="[]"):
            self.assertFalse(watch.check(True))

    def test_pending_members_only(self):
        import gzip
        import tempfile
        import os
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp, patch.object(cloud,"ROOT",Path(tmp)/"observations"):
            path=cloud.ROOT/"nba"/"demo.jsonl.gz"
            path.parent.mkdir(parents=True)
            path.write_bytes(gzip.compress(b"published"))
            confirmed=cloud.offsets()
            with path.open("ab") as f:
                f.write(gzip.compress(b"pending"))
            cwd=os.getcwd()
            try:
                os.chdir(tmp)
                cloud.preserve_pending(confirmed)
                self.assertEqual(gzip.decompress(Path("pending-scans/nba/demo.jsonl.gz").read_bytes()),b"pending")
            finally:
                os.chdir(cwd)
