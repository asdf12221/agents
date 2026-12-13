"""Sanity checks for completed, officially scored local BFCL generations."""
from pathlib import Path
import json
import sys

def read_rows(folder, name):
    files=list(folder.rglob(name))
    if len(files)!=1:
        raise ValueError(f"Expected one {name}, got {len(files)}")
    return [json.loads(line) for line in files[0].read_text().splitlines() if line.strip()]

def check(arm, pilot):
    summary={}
    for category in (["multi_turn_base"] if pilot else ["multi_turn_base","multi_turn_long_context"]):
        records=read_rows(arm/"result",f"BFCL_v4_{category}_result.json")
        scores=read_rows(arm/"score",f"BFCL_v4_{category}_score.json")
        n=1 if pilot else 200
        ids={r["id"] for r in records}
        if ids!={f"{category}_{i}" for i in range(n)} or len(records)!=n:
            raise ValueError("Incomplete or duplicate BFCL outputs")
        if any(str(r["result"]).startswith("Error during inference:") for r in records):
            raise ValueError("Infrastructure errors in BFCL outputs")
        head=scores[0]
        if head["total_count"]!=n or head["correct_count"]+len(scores)-1!=n:
            raise ValueError("Incomplete score header or error list")
        errors=[r["id"] for r in scores[1:]]
        if not set(errors)<=ids or len(set(errors))!=len(errors):
            raise ValueError("Invalid official failure IDs")
        summary[category]=head
    (arm/"verified.json").write_text(json.dumps(summary,indent=2))

if __name__=="__main__":
    check(Path(sys.argv[1]),sys.argv[2]=="1")
