"""Matched-budget decoder token selection on synthetic path diagrams."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from topology_visual import make_scene


def token_plans(image, rows, cols, seed):
    pixels = np.asarray(image)
    shape = (rows, image.height // rows, cols, image.width // cols)
    rgb = ((pixels[:, :, 0].astype("int32") << 16)
           | (pixels[:, :, 1].astype("int32") << 8) | pixels[:, :, 2])
    target_colors = (0xCE1D28, 0x147D33)
    endpoint_colors = (*target_colors, 0xED8614, 0x8B8B8B)
    target = np.isin(rgb, target_colors)
    endpoint_patches = np.isin(rgb, endpoint_colors).reshape(shape).any(axis=(1, 3)).ravel()
    darkness = (rgb == 0x383838).reshape(shape).sum(axis=(1, 3)).ravel()
    assert target.any()
    target_y = np.where(target)[0].mean()
    y_distance = abs((np.arange(rows) + .5)* image.height / rows - target_y)
    proximity = np.repeat(y_distance, cols)
    budget = round(rows*cols*0.25)
    assert endpoint_patches.sum() < budget
    draws = random.Random(seed).sample(range(rows*cols), rows*cols)
    tilt = np.repeat(np.arange(rows), cols)%2 + (np.tile(np.arange(cols), rows)%2)*2
    plans = {}
    for name, priority in {
        "uniform_grid": -tilt + np.asarray(draws)*0.00001,
        "edge_density": darkness,
        "target_strip": (proximity < 48) * (darkness + 1) + (proximity < 34)*250,
    }.items():
        order = np.lexsort((np.asarray(draws), -priority, ~endpoint_patches))
        plans[name] = np.sort(order[:budget])
    return plans


@torch.inference_mode()
def evaluate(model, processor, image, question, code, seed, check_full):
    msg = [{"role":"user","content":[{"type":"image","image":image},{"type":"text","text":question}]}]
    batch = processor.apply_chat_template(
        msg, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
    ).to(model.device)
    base = model.model
    ids = batch.input_ids
    positions = base.compute_3d_position_ids(
        input_ids=ids, inputs_embeds=None, image_grid_thw=batch.image_grid_thw,
        attention_mask=batch.attention_mask, mm_token_type_ids=batch.mm_token_type_ids,
    )
    images = base.get_image_features(batch.pixel_values, batch.image_grid_thw, return_dict=True)
    merged, = images.pooler_output
    deep = [layers[0] for layers in images.deepstack_features]
    mask = (batch.mm_token_type_ids == 1)
    assert mask.sum().item() == len(merged)
    embeddings = base.get_input_embeddings()(ids).clone()
    embeddings[mask] = merged.to(embeddings.dtype)
    _, height, width = batch.image_grid_thw[0].tolist()
    factor = base.visual.spatial_merge_size
    rows, cols = height//factor, width//factor
    assert rows*cols == len(merged)
    plans = {"full": np.arange(len(merged)), **token_plans(image, rows, cols, seed)}
    result = {}
    for method, indices in plans.items():
        chosen = torch.tensor(indices, device=ids.device)
        keep = ~mask[0].clone()
        keep[mask[0].nonzero().flatten()[chosen]] = True
        rep = base.language_model(
            inputs_embeds=embeddings[:,keep], position_ids=positions[...,keep],
            attention_mask=batch.attention_mask[:,keep], visual_pos_masks=mask[:,keep],
            deepstack_visual_embeds=[layer[chosen] for layer in deep], use_cache=False,
        ).last_hidden_state[:, -1]
        logits = model.lm_head(rep)[0].float()
        if check_full and method == "full":
            native = model(**batch, logits_to_keep=1, use_cache=False).logits[0,-1].float()
            torch.testing.assert_close(logits, native, rtol=0.01, atol=0.06)
        margin = float(logits[code[0]] - logits[code[1]])
        result[method] = {"said_connected":margin > 0, "margin":margin, "visual_tokens":len(indices)}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"":"cuda:0"}, local_files_only=True,
    ).eval()
    letters = [processor.tokenizer.encode(letter, add_special_tokens=False)[0] for letter in "AB"]
    with (args.out/"predictions.jsonl").open("x", encoding="utf-8") as f:
        for seed in range(430, 454):
            scenes, design = make_scene(seed)
            swap = (seed//6) % 2
            order = "A = no, B = yes." if swap else "A = yes, B = no."
            prompt = ("Are the red and green dots connected by one continuous dark line "
                      "with no interruption? Ignore the orange and gray dots. "
                      + order + " Reply with one letter.")
            row = {name: evaluate(model, processor, image, prompt,
                                  letters[::-1] if swap else letters, seed,
                                  check_full=seed==430 and name=="intact")
                   for name,image in scenes.items()}
            f.write(json.dumps({"seed":seed, **design, "scores":row})+"\n")
            f.flush()
            print(seed, flush=True)


if __name__ == "__main__":
    main()
