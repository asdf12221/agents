import argparse
import json
from pathlib import Path

from diagnose import action, make_env
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


ARMS = [
    ("history", True, False),
    ("reset", False, False),
    ("history_state", True, True),
    ("reset_state", False, True),
]


def state_key(state):
    return tuple(sorted(map(str, state.facts or ())))


def synopsis(state):
    facts = [(f.name.lower(), [x.name.strip() for x in f.arguments]) for f in state.facts]
    location = [args[-1] for name, args in facts if name == "atlocation"]
    location = sorted(args[0] for name, args in facts
                      if name == "receptacleatlocation" and args[-1] in location)
    checked = sorted(args[0] for name, args in facts if name == "checked")
    inventory = [args[-1] for name, args in facts if name == "holds"]
    statuses = [f"{args[0]}: {name}" for name, args in facts
                if args and args[0] in inventory
                and name in {"isclean", "ishot", "iscool"}]
    return (
        "\n\nVerified simulator state:"
        f"\nCurrent location: {', '.join(location) or 'room entrance'}."
        f"\nHeld items: {', '.join(inventory) or 'none'}."
        f"\nHeld item attributes: {', '.join(sorted(statuses)) or 'none'}."
        f"\nChecked receptacles: {', '.join(checked) or 'none'}."
    )


def recover(row, path, model, tokenizer, keep_history, show_state, budget):
    env = make_env(path)
    try:
        state = env.reset()
        opening = state.feedback
        seen = set()
        for record in row["trace"]:
            if record["valid"]:
                command = record["raw"].strip().lower()
                assert command in state.admissible_commands
                seen.add((state_key(state), command))
                state, _, _ = env.step(command)
                assert state.feedback == record["observation"]
        checkpoint = "\n\nCurrent observation at resume: " + state.feedback
        previous = list(row["trace"]) if keep_history else []
        trace = []
        for _ in range(budget):
            commands = sorted(state.admissible_commands)
            key = state_key(state)
            options = [cmd for cmd in commands if (key, cmd) not in seen] or commands
            header = opening + checkpoint + (synopsis(state) if show_state else "")
            command = action(model, tokenizer, header, previous + trace,
                             commands, "constrained", options)
            assert command in options
            seen.add((key, command))
            state, _, done = env.step(command)
            trace.append({"raw": command, "observation": state.feedback})
            if state.won or done:
                break
        return {"won": bool(state.won), "steps": len(trace), "trace": trace}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    for key in ("model", "data", "episodes", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--budget", type=int, default=12)
    args = parser.parse_args()
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        local_files_only=True,
    ).eval()
    run(model, tokenizer, args.data, args.episodes, args.out, args.budget)


def run(model, tokenizer, data, episodes, output, budget=12):
    rows = [row for row in map(json.loads, episodes.read_text().splitlines())
            if row["arm"] == "no_repeat" and not row["won"]]
    assert rows, "No eligible failed episodes"
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            for name, history, state in ARMS:
                result = recover(row, data / row["game"], model, tokenizer,
                                 history, state, budget)
                print(row["i"], name, result["won"], result["steps"], flush=True)
                stream.write(json.dumps({
                    "i": row["i"], "arm": name, "game": row["game"],
                    "max_extra_steps": budget, **result,
                }) + "\n")
                stream.flush()


if __name__ == "__main__":
    main()
