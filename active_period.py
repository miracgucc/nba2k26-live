"""Retention for active feeds only. Never applied to frozen research files."""
import csv
from datetime import date
from pathlib import Path

START = "2026-12-21"

# Explicitly removed after the 31 Dec coverage audit. Do not generalize this
# to other missing minutes or temporarily unavailable closing markets.
SCAN_GAPS = {
    "nba": frozenset(("CB-782826050","CB-782832486","CB-782839371","CB-783282258")),
    "nba2k27": frozenset(("CB-782109548","CB-782826058","CB-782832493","CB-782839378","CB-783282265")),
    "euro": frozenset(("CB-782020740","CB-782826848","CB-782831693","CB-782836476",
                       "CB-782841947","CB-783146604","CB-783280334","CB-783283996")),
}
BEFORE_RAW_ARCHIVE = {
    "nba": frozenset(("CB-781348301","CB-781365035","CB-781415695")),
    "nba2k27": frozenset(("CB-781348308","CB-781365042")),
    "euro": frozenset(("CB-781350468","CB-781362519","CB-781367208","CB-781393211")),
}
REMOVED = {lg:gaps | BEFORE_RAW_ARCHIVE[lg] for lg,gaps in SCAN_GAPS.items()}
ALL_REMOVED = frozenset().union(*REMOVED.values())


def keep_prematch(key, record):
    gid = "CB-"+str(key).removeprefix("CB-")
    return gid not in REMOVED.get(record.get("league"),ALL_REMOVED)


def active(value):
    return date.fromisoformat(value[:10]).isoformat() >= START


def prune_csv(path,league=None):
    """Validate all dates before replacing. Retain the exact original CSV bytes."""
    path = Path(path)
    lines = path.read_bytes().splitlines(keepends=True)
    reader = csv.reader((line.decode("utf-8-sig") for line in lines), strict=True)
    header = next(reader)
    column = header.index("date")
    game = header.index("game_id")
    removed_ids = REMOVED.get(league,())
    offset = reader.line_num
    keep = lines[:offset]
    removed = 0
    for row in reader:
        if not row or (active(row[column]) and row[game] not in removed_ids):
            keep.extend(lines[offset:reader.line_num])
        else:
            removed += 1
        offset = reader.line_num
    if removed:
        tmp = path.with_suffix(path.suffix+".period.tmp")
        tmp.write_bytes(b"".join(keep))
        tmp.replace(path)
    return removed
