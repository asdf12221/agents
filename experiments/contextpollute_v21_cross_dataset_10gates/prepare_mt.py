"""Validate the two official tasks per scenario. Never load possible_answer or replay a trajectory."""
import sys,json,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"contextpollute_v19_wed_locator_plus_d5"))
from mt_inputs import official
from mt_protocol import CATS,rows
def paired_cases():
    meta=official()
    data=Path(importlib.util.find_spec("bfcl_eval").origin).parent/"data"
    cats=CATS[:2]
    meta["data"]={c:meta["data"][c] for c in cats}
    a,b=[{int(r["id"].split("_")[-1]):r for r in rows(data/f"BFCL_v4_{c}.json")} for c in cats]
    if set(a)!=set(b) or any(a[i]["path"]!=b[i]["path"] or a[i]["involved_classes"]!=b[i]["involved_classes"] for i in a):
        raise ValueError("Scenario mismatch")
    for key,fields in (("equal_question",["question"]),("equal_question_state",["question","initial_config"])):
        meta[key]=sorted(i for i in a if all(a[i][f]==b[i][f] for f in fields))
    return meta
if __name__=="__main__":
    print(json.dumps(paired_cases()))
