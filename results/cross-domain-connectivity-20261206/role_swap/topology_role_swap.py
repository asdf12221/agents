import argparse
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


BACKGROUND = "#fafafa"


def make_scene(seed):
    rng = random.Random(626100 + seed)
    canvas = Image.new("RGB", (448, 288), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    positions = [76, 209]
    target = seed % 2
    gap = (5, 13, 29)[(seed // 2) % 3]
    cut = rng.randrange(177, 264)
    line_width = rng.choice([3, 5, 7])
    for index, y in enumerate(positions):
        left_offset = rng.randint(-21, 21)
        right_offset = rng.randint(-21, 21)
        points = [(35, y+left_offset), (99, y+left_offset), (125, y),
                  (310, y), (342, y+right_offset), (413, y+right_offset)]
        draw.line(points, fill="#383838", width=line_width, joint="curve")
        endpoints = ("#ce1d28", "#147d33") if index == target else ("#ed8614", "#8b8b8b")
        for (x, hy), color in zip((points[0], points[-1]), endpoints):
            draw.ellipse((x-9, hy-9, x+9, hy+9), fill=color)
    result = {"intact": canvas}
    for name, index in (("irrelevant_cut", 1-target), ("target_cut", target)):
        changed = canvas.copy()
        pos = positions[index]
        mask = (cut, pos-8, cut+gap-1, pos+8)
        ImageDraw.Draw(changed).rectangle(mask, fill=BACKGROUND)
        difference = sum(a != b for a,b in zip(canvas.getdata(), changed.getdata()))
        assert difference == gap*line_width
        result[name] = changed
    return result, {"target_top": target == 0, "gap": gap, "line_width": line_width}


@torch.inference_mode()
def answer(model, processor, image, wording, choices):
    messages = [{"role": "user", "content": [
        {"type":"image", "image":image}, {"type":"text", "text":wording},
    ]}]
    encoded = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    logits = model(**encoded, use_cache=False, logits_to_keep=1).logits[0,-1].float()
    yes, no = logits[choices].tolist()
    return {"said_connected": yes > no, "margin_yes_minus_no": yes-no,
            "unconstrained": processor.tokenizer.decode([int(logits.argmax())])}


def swap_roles(image):
    remap = {
        (206,29,40): (237,134,20), (237,134,20): (206,29,40),
        (20,125,51): (139,139,139), (139,139,139): (20,125,51),
    }
    result = image.copy()
    result.putdata([remap.get(pixel, pixel) for pixel in image.getdata()])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scenes", type=int, default=36)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    letters = [processor.tokenizer.encode(text, add_special_tokens=False) for text in ("A", "B")]
    assert all(len(x) == 1 for x in letters)
    code = [idx for (idx,) in letters]
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"":"cuda:0"}, local_files_only=True,
    ).eval()
    with (args.output/"predictions.jsonl").open("x", encoding="utf-8") as output:
        for seed in range(301, 301+args.scenes):
            variants, design = make_scene(seed)
            variants.update({name+"_swap":swap_roles(image) for name,image in variants.items()})
            swap = (seed // 6) % 2
            code_order = code[::-1] if swap else code
            order = "A = no, B = yes." if swap else "A = yes, B = no."
            prompt = ("Are the red and green dots connected by one continuous dark line "
                      "with no interruption? Ignore the orange and gray dots. "
                      + order + " Reply with one letter.")
            results = {}
            for name, image in variants.items():
                if seed < 303:
                    image.save(args.output/f"scene_{seed:03d}_{name}.png")
                results[name] = answer(model, processor, image, prompt, code_order)
            row = {"scene":seed, "swap":swap, **design, "predictions":results}
            output.write(json.dumps(row)+"\n")
            output.flush()
            print(seed, design, {k:v["said_connected"] for k,v in results.items()}, flush=True)


if __name__ == "__main__":
    main()
