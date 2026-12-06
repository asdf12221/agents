"""Cross position with an explicitly supplied target location."""
import argparse
import json
from pathlib import Path
from PIL import ImageOps
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from topology_visual import answer, make_scene


def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(
        args.model,dtype=torch.bfloat16,device_map={"":"cuda:0"},local_files_only=True,
    ).eval()
    letter_ids=[processor.tokenizer.encode(x,add_special_tokens=False)[0] for x in "AB"]
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"predictions.jsonl").open("x") as f:
        for seed in range(651,675):
            variants,design=make_scene(seed)
            swap=(seed//6)%2
            order="A = no, B = yes." if swap else "A = yes, B = no."
            prompt=("Are the red and green dots connected by one continuous dark line "
                    "with no interruption? Ignore the orange and gray dots. ")
            rows=[]
            for flip in (False,True):
                top=design["target_top"]!=flip
                half="upper" if top else "lower"
                for cue in ("neutral", "valid"):
                    wording=prompt+(f"Inspect the {half} half carefully. " if cue=="valid" else
                                     "Inspect the diagram carefully. ")+order+" Reply with one letter."
                    for arm in ("target_cut","irrelevant_cut"):
                        image=ImageOps.flip(variants[arm]) if flip else variants[arm]
                        result=answer(model,processor,image,wording,
                                      letter_ids[::-1] if swap else letter_ids)
                        rows.append({"target_top":top,"cue":cue,"answer":arm=="irrelevant_cut",**result})
            f.write(json.dumps({"seed":seed,"gap":design["gap"],"results":rows})+"\n")
            f.flush()
            print(seed,flush=True)


if __name__=="__main__":
    main()
