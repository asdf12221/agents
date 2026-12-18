"""Export generated actions for a benchmark-specific snapshot runner."""
import argparse,json
from pathlib import Path
from datasets_h123 import load


def records(root):
    manifest=load(root/"manifest.json")
    if not manifest["args"]["decode"]: raise ValueError("requires free decoding")
    for i in range(manifest["count"]):
        row=load(root/f"{i:06d}.json")
        for name,result in row["arms"].items():
            if name=="removed": continue
            info={k:v for k,v in row.items() if k!="arms"}
            yield dict(**info,arm=name,action_text=result["text"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path); p.add_argument("output")
    args=p.parse_args()
    with open(args.output,"x",encoding="utf8") as f:
        for item in records(args.root): f.write(json.dumps(item,ensure_ascii=False)+"\n")
