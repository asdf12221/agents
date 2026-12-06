"""Test task-preserving orientation selection on new diagram geometries."""
import argparse
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageOps
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from topology_visual import BACKGROUND, answer


def make_scene(seed):
    rng = random.Random(239176 + seed)
    top = rng.randrange(49, 100)
    bottom = rng.randrange(188, 239)
    target = rng.randrange(2)
    gap = (5, 13, 29)[seed % 3]
    cut = rng.randrange(184, 235)
    line_width = rng.choice([3, 5, 7])
    scene = Image.new("RGB", (448, 288), BACKGROUND)
    draw = ImageDraw.Draw(scene)
    rows = (top, bottom)
    for index, y in enumerate(rows):
        vertices = (
            (31, y + rng.randrange(-19, 20)),
            (95, y + rng.randrange(-25, 26)),
            (159, y),
            (cut + 38, y),
            (330, y + rng.randrange(-30, 31)),
            (414, y + rng.randrange(-20, 21)),
        )
        draw.line(vertices, fill="#383838", width=line_width, joint="curve")
        colors = ("#ce1d28", "#147d33") if index == target else ("#ed8614", "#8b8b8b")
        for (x, y0), color in zip((vertices[0], vertices[-1]), colors):
            draw.ellipse((x - 9, y0 - 9, x + 9, y0 + 9), fill=color)
    variants = {}
    for label, index in (("target_cut", target), ("irrelevant_cut", 1 - target)):
        image = scene.copy()
        pos = rows[index]
        ImageDraw.Draw(image).rectangle((cut, pos-8, cut+gap-1, pos+8), fill=BACKGROUND)
        variants[label] = image
    return variants, gap


def flip_if_upper(image, color):
    pixels = image.load()
    row = next(y for y in range(image.height) if pixels[31, y] == color)
    return row < image.height / 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True
    ).eval()
    choices = [processor.tokenizer.encode(letter, add_special_tokens=False)[0] for letter in "AB"]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "predictions.jsonl").open("x", encoding="utf-8") as output:
        for seed in range(900, 972):
            variants, gap = make_scene(seed)
            swap = (seed // 3) % 2
            order = "A = no, B = yes." if swap else "A = yes, B = no."
            prompt = (
                "Are the red and green dots connected by one continuous dark line with no "
                "interruption? Ignore the orange and gray dots. " + order + " Reply with one letter."
            )
            rows = {}
            for variant, image in variants.items():
                margins = [
                    answer(model, processor, view, prompt, choices[::-1] if swap else choices)[
                        "margin_yes_minus_no"
                    ]
                    for view in (image, ImageOps.flip(image))
                ]
                target_flip = flip_if_upper(image, (206, 29, 40))
                decoy_flip = flip_if_upper(image, (237, 134, 20))
                assert target_flip != decoy_flip
                rows[variant] = {
                    "native": margins[0],
                    "flip": margins[1],
                    "mean": sum(margins) / 2,
                    "max_confidence": max(margins, key=abs),
                    "target_bottom": margins[target_flip],
                    "decoy_bottom": margins[decoy_flip],
                }
            output.write(json.dumps({"seed": seed, "gap": gap, "scores": rows}) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
