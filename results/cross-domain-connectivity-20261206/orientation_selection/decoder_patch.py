"""Move Qwen visual features across orientations and test a text-to-image bias correction."""
import argparse
import json
from pathlib import Path
import torch
from PIL import ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor
from run import make_scene


def batch_for(processor, model, image, prompt):
    messages = [{"role": "user", "content":[{"type":"image","image":image},
                                            {"type":"text","text":prompt}]}]
    return processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)


def inputs_for(base, batch):
    positions = base.compute_3d_position_ids(
        input_ids=batch.input_ids, inputs_embeds=None, image_grid_thw=batch.image_grid_thw,
        attention_mask=batch.attention_mask, mm_token_type_ids=batch.mm_token_type_ids,
    )
    image = base.get_image_features(batch.pixel_values, batch.image_grid_thw, return_dict=True)
    features, = image.pooler_output
    stack = [layer[0] for layer in image.deepstack_features]
    return positions, features, stack


def bias_mask(mask, strength, dtype):
    length = mask.shape[1]
    visual = mask[0].nonzero().flatten()
    reading = torch.arange(length, device=mask.device)[visual[-1]+1:]
    causal = torch.full((length, length), torch.finfo(dtype).min, dtype=dtype, device=mask.device)
    causal.triu_(diagonal=1)
    # Subtract the log of an exponential prior favoring later visual tokens.
    # Center the correction to keep the total visual attention mass approximately stable.
    correction = torch.linspace(strength / 2, -strength / 2, visual.numel(),
                                 dtype=dtype, device=mask.device)
    causal[reading[:, None], visual[None, :]] += correction
    return causal[None, None, :, :]


@torch.inference_mode()
def score(model, processor, img, prompt, code, check, position):
    base = model.model
    batches = [batch_for(processor, model, view, prompt) for view in (img, ImageOps.flip(img))]
    packs = [inputs_for(base, batch) for batch in batches]
    _, height, width = batches[0].image_grid_thw[0].tolist()
    factor = base.visual.spatial_merge_size
    permute = torch.arange(height*width//(factor*factor), device=model.device)
    permute = permute.reshape(height//factor, width//factor).flip(0).flatten()
    scores = []
    for dst, batch in enumerate(batches):
        coords = packs[dst][0]
        mask = batch.mm_token_type_ids == 1
        original = base.get_input_embeddings()(batch.input_ids)
        for src, (_, features, stack) in enumerate(packs):
            for strength in ((0, 1, 2) if src == dst else (0,)):
                selected = features if src == dst else features[permute]
                deep = stack if src == dst else [layer[permute] for layer in stack]
                emb = original.clone()
                emb[mask] = selected.to(emb.dtype)
                attention = batch.attention_mask if strength == 0 else bias_mask(mask, strength, emb.dtype)
                hidden = base.language_model(
                    inputs_embeds=emb, position_ids=coords, attention_mask=attention,
                    visual_pos_masks=mask, deepstack_visual_embeds=deep, use_cache=False,
                ).last_hidden_state[:, -1]
                logits = model.lm_head(hidden)[0].float()
                if check and src == dst and strength == 0:
                    native = model(**batch, logits_to_keep=1, use_cache=False).logits[0, -1].float()
                    torch.testing.assert_close(logits, native, rtol=0.01, atol=0.09)
                scores.append({
                    "encoder_target_top": position != bool(src),
                    "decoder_target_top": position != bool(dst),
                    "strength": strength,
                    "margin": float(logits[code[0]] - logits[code[1]]),
                })
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    choices = [processor.tokenizer.encode(letter, add_special_tokens=False)[0] for letter in "AB"]
    with args.out.open("x", encoding="utf-8") as output:
        for seed in range(981, 1017):
            views, gap = make_scene(seed)
            swap = (seed // 3) % 2
            order = "A = no, B = yes." if swap else "A = yes, B = no."
            prompt = (
                "Are the red and green dots connected by one continuous dark line with no "
                "interruption? Ignore the orange and gray dots. " + order + " Reply with one letter."
            )
            results = {}
            for cut, image in views.items():
                top = next(y for y in range(image.height) if image.getpixel((31, y)) == (206, 29, 40)) < image.height/2
                results[cut] = score(model, processor, image, prompt, choices[::-1] if swap else choices,
                                     seed == 981, top)
            output.write(json.dumps({"seed": seed, "gap": gap, "scores": results}) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
