"""Copy an archived JSON split and relocate its ALFWorld game paths."""

import argparse
import json
from pathlib import Path


def rebase(value, dataset):
    if isinstance(value, str) and "/json_2.1.1/" in value:
        _, _, suffix = value.partition("/json_2.1.1/")
        game = (dataset / suffix).resolve()
        if not game.is_relative_to(dataset) or not game.is_file():
            raise ValueError(f"Missing ALFWorld game in the selected dataset: {suffix}")
        return str(game)
    if isinstance(value, dict):
        return {key: rebase(item, dataset) for key, item in value.items()}
    if isinstance(value, list):
        return [rebase(item, dataset) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dataset", type=Path, help="Local json_2.1.1 directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.source.read_text(encoding="utf-8"))
    relocated = rebase(data, args.dataset.resolve(strict=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(relocated, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
