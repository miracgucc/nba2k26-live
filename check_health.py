import json
import sys
import time


def stale(report, now):
    problems = []
    if now - report.get("generated",0) > 180:
        problems.append("publisher")
    for lg in ("nba","nba2k27","euro"):
        for key, limit in [(lg,180),(lg+"_results",600)]:
            last = report.get("workers",{}).get(key,{}).get("ok")
            if now - (last or report.get("started",0)) > limit:
                problems.append(key)
    return problems


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        errors = stale(json.load(f),time.time())
    if errors:
        sys.exit("Stale: "+", ".join(errors))
