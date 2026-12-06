"""Public VLM Tunnel Vision single-color evaluation, with identical zero-shot prompts."""
import argparse
import json
from pathlib import Path
import random
import tarfile

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from decoder_patch import batch_for, bias_mask, inputs_for


@torch.inference_mode()
def results(model, processor, image, prompt, tokens):
    decoder = model.model
    batch = batch_for(processor, model, image, prompt)
    positions, features, deep = inputs_for(decoder, batch)
    visual_mask = batch.mm_token_type_ids == 1
    embeddings = decoder.get_input_embeddings()(batch.input_ids)
    embeddings[visual_mask] = features.to(embeddings.dtype)
    out = {}
    for strength in (0, 1, 2, -1):
        mask = batch.attention_mask if strength == 0 else bias_mask(visual_mask, strength, embeddings.dtype)
        hidden = decoder.language_model(
            inputs_embeds=embeddings, position_ids=positions, attention_mask=mask,
            visual_pos_masks=visual_mask, deepstack_visual_embeds=deep, use_cache=False,
        ).last_hidden_state[0, -1]
        logits = model.lm_head(hidden).float()[tokens]
        out[str(strength)] = logits.cpu().tolist()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    letters = "ABCDEFGHIJ"
    choices = [processor.tokenizer.encode(letter, add_special_tokens=False) for letter in letters]
    assert all(len(x) == 1 for x in choices)
    tokens = [x[0] for x in choices]
    with tarfile.open(args.archive) as tar, args.out.open("x", encoding="utf-8") as output:
        by_name = {member.name: member for member in tar.getmembers() if member.isfile()}
        path = "vlmtunnel-main/datasets/circuits-singlecolor/with_fs/"
        ids = sorted(int(name[len(path)+5:-5]) for name in by_name
                     if name.startswith(path+"meta_") and name.endswith(".json"))
        samples = sorted(random.Random(17).sample(ids, 48))
        for index in samples:
            meta = json.load(tar.extractfile(by_name[f"{path}meta_{index}.json"]))
            with Image.open(tar.extractfile(by_name[f"{path}img_{index}.png"])) as original:
                image = original.convert("RGB")
            labels = [f"C{i}" for i in range(1, 11)]
            random.Random(1300+index).shuffle(labels)
            truth = meta["correct_comp"]
            assert truth in labels
            prompt = meta["prompt"].split("Answer with the component label")[0]
            prompt += " Choose the letter corresponding to the component. "
            prompt += ", ".join(f"{a} = {b}" for a, b in zip(letters, labels))
            prompt += ". Respond with a single letter."
            arms = results(model, processor, image, prompt, tokens)
            output.write(json.dumps({"id": index, "truth": truth, "labels": labels, "logits": arms})+"\n")
            output.flush()


if __name__ == "__main__":
    main()
