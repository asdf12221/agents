"""Paired 3DSRBench test of per-query perspective contrast in Qwen3-VL."""
import argparse
import base64
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

CATEGORIES = ("orientation_in_front_of", "orientation_on_the_left")
ALPHAS = (0.25, 0.5, 1.0, 2.0)
SUBJECTS = re.compile(
    r"stand at the (.+?)(?:'s|’s) position facing where .+? facing, is (.+?) "
    r"(?:in front of me|on the left or right of me)", re.I
)


def dataset(path):
    csv.field_size_limit(32_000_000)
    with path.open() as stream:
        rows = {
            row["index"]:row for row in csv.DictReader(stream, delimiter="\t")
            if row["category"] in CATEGORIES
        }
    by_group = defaultdict(list)
    for key,row in rows.items():
        mirror = rows.get(key+"-flip")
        if not mirror or not SUBJECTS.search(row["question"]) or not SUBJECTS.search(mirror["question"]):
            continue
        if {row["A"],row["B"]} != {mirror["A"],mirror["B"]}:
            continue
        by_group[(row["category"],row["answer"])].append((row,mirror))
    used = set()
    groups = []
    for cell,pairs in sorted(by_group.items()):
        pairs.sort(key=lambda pair:hashlib.sha256(("steering-Dec06-"+pair[0]["index"]).encode()).digest())
        count = 0
        for original,mirror in pairs:
            image_key = original["image_url"]
            if image_key in used or image_key != mirror["image_url"]:
                continue
            used.add(image_key)
            groups.append(("dev" if count<6 else "test", original, mirror))
            count += 1
            if count == 30:
                break
        assert count == 30, (cell,count)
    assert len(groups) == 120
    return groups


def prompts(row, reverse):
    anchor, target = SUBJECTS.search(row["question"]).groups()
    is_left = row["category"]=="orientation_on_the_left"
    camera_relation = "on the left or right of" if is_left else "in front of or behind"
    camera_hint = "Judge horizontal image position." if is_left else "Interpret front as closer to the camera."
    para = (f"Adopt the perspective of the {anchor}, standing at its location and facing in its direction. "
            f"Where is {target} relative to you?")
    camera = f"From the camera's viewpoint, is {target} {camera_relation} the {anchor}? {camera_hint}"
    choices = ("B","A") if reverse else ("A","B")
    template = f"\nA. {row[choices[0]]}\nB. {row[choices[1]]}\nAnswer with the letter A or B only."
    return [p+template for p in (row["question"],camera,para)], choices.index(row["answer"])


def prepare(processor, model, text, image):
    return processor.apply_chat_template(
        [{"role":"user","content":[{"type":"image","image":image},{"type":"text","text":text}]}],
        tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt"
    ).to(model.device)


def pack(base, batch, features):
    positions = base.compute_3d_position_ids(
        input_ids=batch.input_ids,inputs_embeds=None,image_grid_thw=batch.image_grid_thw,
        attention_mask=batch.attention_mask,mm_token_type_ids=batch.mm_token_type_ids,
    )
    pooled, = features.pooler_output
    deep = [u[0] for u in features.deepstack_features]
    visual = batch.mm_token_type_ids == 1
    embeddings = base.get_input_embeddings()(batch.input_ids)
    embeddings[visual] = pooled.to(embeddings.dtype)
    return dict(inputs_embeds=embeddings,position_ids=positions,attention_mask=batch.attention_mask,
                visual_pos_masks=visual,deepstack_visual_embeds=deep,use_cache=False)


@torch.inference_mode()
def measure(model, processor, row, image, reverse, checked):
    inputs,target = prompts(row, reverse)
    batches = [prepare(processor,model,p,image) for p in inputs]
    assert all(torch.equal(batch.image_grid_thw,batches[0].image_grid_thw) for batch in batches)
    base = model.model
    features = base.get_image_features(batches[0].pixel_values,batches[0].image_grid_thw,return_dict=True)
    packed = [pack(base,b,features) for b in batches]
    layers = base.language_model.layers
    sites = (len(layers)//2, (3*len(layers))//4)
    letters = [processor.tokenizer.encode(v,add_special_tokens=False) for v in ("A","B")]
    assert all(len(x)==1 for x in letters)
    tokens = [x[0] for x in letters]

    def run(which, intervention=None):
        states = {}
        hooks = []
        for i in sites:
            def capture(_module,_inputs,out,index=i):
                states[index] = out[:, -1, :].float().clone()
                if intervention is not None and index==intervention[0]:
                    changed = out.clone()
                    changed[:,-1,:] = (states[index] + intervention[1]).to(out.dtype)
                    return changed
            hooks.append(layers[i].register_forward_hook(capture))
        try:
            hidden = base.language_model(**packed[which]).last_hidden_state[0,-1]
            logits = model.lm_head(hidden).float()
        finally:
            for hook in hooks:
                hook.remove()
        return logits, states

    obj,obj_state = run(0)
    cam,cam_state = run(1)
    para,para_state = run(2)
    if not checked:
        native = model(**batches[0],logits_to_keep=1,use_cache=False).logits[0,-1].float()
        torch.testing.assert_close(native, obj, atol=0.10, rtol=0.015)
        for site in sites:
            patched,_ = run(0,(site,torch.zeros_like(obj_state[site])))
            torch.testing.assert_close(patched,obj,atol=0,rtol=0)
    values = {"vanilla":obj[tokens],"camera_only":cam[tokens],
              "paraphrase":para[tokens],"paraphrase_mean":(obj+para)[tokens]/2}
    for alpha in ALPHAS:
        beta = alpha/(1+alpha)
        values[f"pcd_{alpha}"] = (obj-beta*cam)[tokens]
    values["pcd_beta1"] = (obj-cam)[tokens]
    for site in sites:
        contrast = obj_state[site]-cam_state[site]
        lexical = obj_state[site]-para_state[site]
        for alpha in ALPHAS:
            pred,_ = run(0,(site,alpha*contrast))
            values[f"steer_l{site}_{alpha}"] = pred[tokens]
        pred,_ = run(0,(site,1.0*lexical))
        values[f"paraphrase_steer_l{site}"] = pred[tokens]
    return target,{name:value.tolist() for name,value in values.items()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--shard",type=int,required=True)
    p.add_argument("--num-shards",type=int,default=2)
    p.add_argument("--limit",type=int)
    args=p.parse_args()
    groups=dataset(args.dataset)[args.shard::args.num_shards]
    if args.limit:
        groups=groups[:args.limit]
    model=AutoModelForImageTextToText.from_pretrained(
        args.model,local_files_only=True,device_map={"":"cuda:0"},dtype=torch.bfloat16
    ).eval()
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True)
    checked=False
    with args.output.open("x") as out:
        for partition, original, mirror in groups:
            reverse=bool(hashlib.sha256(original["index"].encode()).digest()[0]%2)
            views=[]
            for variant,row in (("base",original),("flip",mirror)):
                raw=base64.b64decode(row["image"])
                with Image.open(io.BytesIO(raw)) as f:
                    image=f.convert("RGB")
                image.thumbnail((448,448),Image.Resampling.LANCZOS)
                answer,score=measure(model,processor,row,image,reverse,checked)
                checked=True
                views.append({"variant":variant,"answer":answer,"logits":score,
                              "image_sha256":hashlib.sha256(raw).hexdigest()})
            assert views[0]["image_sha256"]!=views[1]["image_sha256"]
            out.write(json.dumps({"id":original["index"],"partition":partition,
                                  "category":original["category"],"views":views})+"\n")
            out.flush()


if __name__=="__main__":
    main()

