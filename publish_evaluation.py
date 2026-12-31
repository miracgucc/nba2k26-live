"""Scheduled aggregate report. Production entry point cannot read the archive early."""
import json
import os
import subprocess
from datetime import datetime
from evaluation import NAMES,TR,FINGERPRINT,evaluate,unlocked,comparison


def git(*args, data=None):
    return subprocess.check_output(["git",*args],input=data,timeout=300).strip()


def main():
    if not unlocked():
        print("Embargo active. No archive access.")
        return
    if os.getenv("GITHUB_EVENT_NAME")=="schedule" and datetime.now(TR).year!=2027:
        return
    git("fetch","--depth=1","origin","live-data")
    rev=git("rev-parse","FETCH_HEAD").decode()
    def load(name):
        return git("show",rev+":"+name)
    reports={lg:evaluate(lg,load) for lg in NAMES}
    for lg,result in reports.items():
        comparison(lg,result)
        if not result["eligible"]:
            raise ValueError("No eligible matches: "+lg)
    output=json.dumps(dict(version=FINGERPRINT,revision=rev,generated=datetime.now(TR).isoformat(),
                           leagues=reports),separators=(",",":")).encode()
    blob=git("hash-object","-w","--stdin",data=output)
    tree=git("mktree",data=b"100644 blob "+blob+b"\treport.json\n").decode()
    branch="refs/heads/evaluation-20270110"
    parent=[]
    if git("ls-remote","origin",branch):
        git("fetch","--depth=1","origin",branch)
        parent=["-p",git("rev-parse","FETCH_HEAD").decode()]
    commit=git("commit-tree",tree,*parent,"-m","Frozen rule evaluation").decode()
    git("push","origin",commit+":"+branch)


if __name__=="__main__":
    main()
