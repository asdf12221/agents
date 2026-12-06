import argparse
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MASKS = ((1, "A"), (2, "B"), (4, "C"), (3, "AB"),
         (5, "AC"), (6, "BC"), (7, "ABC"), (0, "union"))
PALETTE = ("#ba2626", "#095ac0", "#1a8b40", "#b17b00", "#7731a1",
           "#038e91", "#e45398", "#ed602b", "#714b37")


def make_scene(index):
    rng = random.Random(26012 + index)
    if index < 16:
        world = [3, 5, 6] if index % 2 == 0 else [7, 1, 2, 4]
    else:
        world = [rng.randint(1, 7) for _ in range(rng.randint(4, 8))]
    rng.shuffle(world)
    colors = rng.sample(PALETTE, len(world))
    image = Image.new("RGB", (648, 192), "#edeff3")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    for panel, label in enumerate("ABC"):
        start = panel * 216
        draw.rounded_rectangle((start + 5, 5, start + 211, 187), radius=10,
                               fill="#ffffff", outline="#7e8896", width=2)
        draw.text((start + 18, 12), f"View {label}", font=font, fill="#122238")
        visible = [i for i, mask in enumerate(world) if mask & (1 << panel)]
        slots = rng.sample(range(9), len(visible))
        for obj, slot in zip(visible, slots):
            x = start + 39 + 65*(slot % 3) + rng.randrange(-4, 5)
            y = 63 + 49*(slot // 3) + rng.randrange(-3, 4)
            box = (x-14, y-14, x+14, y+14)
            if obj % 3 == 0:
                draw.ellipse(box, fill=colors[obj], outline="#12202e", width=2)
            elif obj % 3 == 1:
                draw.rectangle(box, fill=colors[obj], outline="#12202e", width=2)
            else:
                draw.polygon([(x, y-15), (x-15, y+13), (x+15, y+13)],
                             fill=colors[obj], outline="#12202e", width=2)
    truth = {name: sum((m & mask) == mask for m in world) for mask, name in MASKS}
    return image, world, truth


def question(name):
    if name == "union":
        query = "How many distinct objects are shown in at least one of the three views?"
    elif len(name) == 1:
        query = f"How many objects are visible in view {name}?"
    else:
        query = f"How many distinct objects appear in every one of views {' and '.join(name)}?"
    return ("These are three views of the same collection. An object keeps the same "
            "color and shape when it appears in another view. Every physical object "
            "has a unique color. " + query + " Answer with just one digit, 0 to 9.")


@torch.inference_mode()
def evaluate(model, processor, image, query, digit_ids):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": query},
    ]}]
    encoded = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    logits = model(**encoded, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    values = logits[digit_ids].tolist()
    best = max(range(10), key=values.__getitem__)
    return {"digit": best, "logits": values,
            "unconstrained": processor.tokenizer.decode([int(logits.argmax())])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scenes", type=int, default=36)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    digit_ids = []
    for digit in range(10):
        digit_id, = processor.tokenizer.encode(str(digit), add_special_tokens=False)
        digit_ids.append(digit_id)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True,
    ).eval()
    with (args.output/"predictions.jsonl").open("x", encoding="utf-8") as output:
        for index in range(args.scenes):
            image, membership, truth = make_scene(index)
            image.save(args.output/f"scene_{index:03d}.png")
            result = {name: evaluate(model, processor, image, question(name), digit_ids)
                      for _, name in MASKS}
            output.write(json.dumps({"scene": index, "membership": membership,
                                     "truth": truth, "predictions": result}) + "\n")
            output.flush()
            print(index, truth, {name: val["digit"] for name, val in result.items()}, flush=True)


if __name__ == "__main__":
    main()
