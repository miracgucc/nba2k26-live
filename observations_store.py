"""Append-only observations, separate from the legacy minute summaries."""
import gzip
import os
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

_lock = threading.Lock()


def record_scan(root, league, source, started, cards):
    now = datetime.now(timezone.utc)
    standby = os.environ.get("STANDBY_ONLY") == "1"
    if standby:
        from league_config import LEAGUE_CONFIGS
        n = LEAGUE_CONFIGS[league]["decision_min"]
        cards = [g for g in cards if g.get("quarter")==3 and g.get("clock_source") in ("game","quarter")
                 and (n-2)*60 <= g.get("elapsed_sec",0) < (n+1)*60]
        if not cards:
            return
    scan = dict(schema=1, league=league, observed_utc=now.isoformat(),
                scan_ms=round((now.timestamp()-started)*1000), source=source,
                games=cards)
    buf = (json.dumps(scan, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")) + "\n").encode()
    folder = Path(root) / "observations" / league
    if standby:
        folder = Path(root)/"relay"/os.environ["GITHUB_RUN_ID"]/league
    folder.mkdir(parents=True, exist_ok=True)
    daily = folder / (now.date().isoformat() + ".jsonl.gz")
    with _lock:
        with daily.open("ab") as stream:
            stream.write(gzip.compress(buf, compresslevel=3))
        latest = folder / "latest.json"
        tmp = latest.with_suffix(".tmp")
        tmp.write_bytes(buf)
        tmp.replace(latest)
