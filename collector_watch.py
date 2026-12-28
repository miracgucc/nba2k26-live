"""Verify only worker timestamps. No match records are used for health decisions."""
import json
import os
import subprocess
import time
from check_health import stale

WORKFLOW = "keep_alive_scraper.yml"
KEYS = ("nba","nba2k27","euro","nba_results","nba2k27_results","euro_results")


def gh(*args):
    return subprocess.check_output(["gh",*args],timeout=15,text=True,stderr=subprocess.PIPE).strip()


def read_status():
    path = "repos/{owner}/{repo}/contents/observations/"
    for name in ("heartbeat.json","quality.json"):
        try:
            # Legacy collectors expose only quality.json. Select timestamps in gh.
            text = gh("api",path+name+"?ref=live-data","-H","Accept: application/vnd.github.raw+json",
                      "--jq","{started,generated,workers}")
            report = json.loads(text)
            if not isinstance(report.get("generated"),(int,float)):
                raise ValueError("Missing timestamp")
            return report
        except (subprocess.SubprocessError,ValueError):
            if name == "quality.json":
                raise


def check(recover=False):
    requested = False
    before = time.time() if recover else 0
    last = ["unavailable"]
    for attempt in range(15):
        try:
            report = read_status()
            now = time.time()
            last = stale(report,now)
            if requested or recover:
                last += [k for k in KEYS if (report["workers"].get(k,{}).get("ok") or 0)<=before]
            if not last and report["generated"]>before:
                print("Recovery verified." if requested or recover else "Collector healthy.")
                return True
            if attempt>=1 and not requested:
                active = json.loads(gh("run","list","--workflow",WORKFLOW,"--limit","6",
                                       "--json","status,createdAt"))
                running = any(r["status"]!="completed" for r in active)
                # Never interrupt a publisher that may have unpushed observations.
                if not running:
                    before = now
                    gh("workflow","run",WORKFLOW,"--ref","main")
                    requested = True
                    print("::warning::Collector stopped. Verifying restart.")
        except (subprocess.SubprocessError,ValueError,KeyError):
            print("Health endpoint unavailable. Retrying without cancelling any collector.")
        if attempt<14:
            time.sleep(15)
    print("::error::Recovery not confirmed: "+", ".join(last))
    return False


if __name__=="__main__":
    raise SystemExit(0 if check(os.getenv("GITHUB_EVENT_NAME")=="workflow_run") else 1)
