"""Append-only observations, separate from the legacy minute summaries."""
import gzip
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

_lock = threading.Lock()


def record_scan(root, league, source, started, cards):
    now = datetime.now(timezone.utc)
    scan = dict(schema=1, league=league, observed_utc=now.isoformat(),
                scan_ms=round((now.timestamp()-started)*1000), source=source,
                games=cards)
    buf = (json.dumps(scan, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")) + "\n").encode()
    folder = Path(root) / "observations" / league
    folder.mkdir(parents=True, exist_ok=True)
    daily = folder / (now.date().isoformat() + ".jsonl.gz")
    with _lock:
        with daily.open("ab") as stream:
            stream.write(gzip.compress(buf, compresslevel=3))
        latest = folder / "latest.json"
        tmp = latest.with_suffix(".tmp")
        tmp.write_bytes(buf)
        tmp.replace(latest)
