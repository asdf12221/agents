"""Find BFCL evidence where the right value is one of several same-key records."""
import ast
from collections import Counter
import json
from pathlib import Path


def candidate_arrays(obj):
    if isinstance(obj,str) and len(obj) < 1_000_000 and obj.lstrip().startswith(("[","{")):
        try:
            decoded = json.loads(obj)
        except ValueError:
            try:
                decoded = ast.literal_eval(obj)
            except (ValueError, SyntaxError):
                return
        if isinstance(decoded,(list,dict)):
            yield from candidate_arrays(decoded)
    elif isinstance(obj,list):
        if len(obj)>1 and all(isinstance(x,dict) for x in obj):
            yield obj
        for item in obj:
            yield from candidate_arrays(item)
    elif isinstance(obj,dict):
        for item in obj.values():
            yield from candidate_arrays(item)


def canonical(v):
    return str(v).strip().casefold() if type(v) in (str,int) else None


def candidate_sets(row):
    truth=canonical(row["truth"])
    alternatives=[]
    for idx in row["support"]:
        event=row["history"][idx]
        result=json.loads(event["content"])
        for records in candidate_arrays(result):
            for key in set().union(*(record.keys() for record in records)):
                values=[canonical(r.get(key)) for r in records]
                if sum(x==truth for x in values)!=1 or len({x for x in values if x and x!=truth})==0:
                    continue
                alternatives.append({"event":idx,"key":key,"records":records,"values":values})
    return alternatives


def main():
    root=Path(__file__).parent
    evidence=[json.loads(l) for l in (root/"evidence_cases.jsonl").open()]
    diagnostic={}
    cases=[]
    for row in evidence:
        options=candidate_sets(row)
        if options:
            best=min(options,key=lambda x:(len(x["records"]),len(x["key"])))
            cases.append({**row,"siblings":best})
    for split in ("base","long_context"):
        all_cases=[r for r in evidence if r["split"]==split]
        selected=[r for r in cases if r["split"]==split]
        diagnostic[split]={"cases_total":len(all_cases),"sibling_cases":len(selected),
                           "unique_tasks":len({r["id"] for r in selected}),
                           "answer_slot_categories":[(list(k), n) for k,n in Counter((r["tool"],r["field"]) for r in selected).most_common()]}
    (root/"sibling_cases.jsonl").write_text("".join(json.dumps(r)+"\n" for r in cases))
    (root/"siblings_audit.json").write_text(json.dumps(diagnostic,indent=2)+"\n")
    print(json.dumps(diagnostic))


if __name__=="__main__":
    main()
