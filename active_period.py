"""Retention for active feeds only. Never applied to frozen research files."""
import csv
from datetime import date
from pathlib import Path

START = "2026-12-21"


def active(value):
    return date.fromisoformat(value[:10]).isoformat() >= START


def prune_csv(path):
    """Validate all dates before replacing. Retain the exact original CSV bytes."""
    path = Path(path)
    lines = path.read_bytes().splitlines(keepends=True)
    reader = csv.reader((line.decode("utf-8-sig") for line in lines), strict=True)
    column = next(reader).index("date")
    offset = reader.line_num
    keep = lines[:offset]
    removed = 0
    for row in reader:
        if not row or active(row[column]):
            keep.extend(lines[offset:reader.line_num])
        else:
            removed += 1
        offset = reader.line_num
    if removed:
        tmp = path.with_suffix(path.suffix+".period.tmp")
        tmp.write_bytes(b"".join(keep))
        tmp.replace(path)
    return removed
