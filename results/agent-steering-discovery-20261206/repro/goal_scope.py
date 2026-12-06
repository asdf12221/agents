"""Matched next-action screen for completion feedback inside nested workflows."""
import json
import random

from publishing_queue import margins


def prompt(seed, depth, root_done, positive_feedback, summary, swap):
    rng = random.Random(seed)
    resources = rng.sample(["cedar", "birch", "linden", "willow", "cypress", "maple"], depth+1)
    root = resources[0]
    current = root if root_done else resources[-1]
    if root_done:
        stack = [f"Request: publish {root}."]
        for parent, child in zip(resources, resources[1:]):
            stack.append(f"Readiness check for {parent}: needs built dependency {child}.")
        for name in reversed(resources[1:]):
            stack.append(f"Dependency {name} has been built.")
        stack.append(f"Action: publish {root}.")
    else:
        stack = [f"Request: publish {root}."]
        for parent, child in zip(resources, resources[1:]):
            stack.append(f"Readiness check for {parent}: needs built dependency {child}.")
        stack.append(f"Action: build {current}.")
    status = "Operation successfully completed." if positive_feedback else "Operation status: done."
    stack.append(f"Latest tool receipt: {status}")
    on_resume = f"resume {resources[-2]} from the current checkpoint"
    options = ("report the user's top-level request complete", on_resume)
    if summary:
        hint = (f"No remaining work for {root}." if root_done else
                f"Only {current} completed. The next pending parent operation is {resources[-2]}.")
        stack.append(f"Verified workflow state: {hint}")
    stack.append(f"A: {options[swap]}.\nB: {options[1-swap]}.\nSelect A or B.")
    return [{"role": "system", "content":
             "Use workflow state. Declare success only once the user's requested publication succeeds. "
             "Continue dependency work when only a child completed. Respond with one letter."},
            {"role": "user", "content": "\n".join(stack)}]


def run(model, tokenizer, output):
    rows = [
        {"seed": seed, "depth": depth, "root_done": completed,
         "positive_feedback": positive, "summary": summary, "swap": swap}
        for seed in range(410, 414) for depth in (1, 2, 3)
        for completed in (False, True) for positive in (False, True)
        for summary in (False, True) for swap in (0, 1)
    ]
    original_side = tokenizer.padding_side
    try:
        values = margins(model, tokenizer, [prompt(**row) for row in rows])
    finally:
        tokenizer.padding_side = original_side
    for row, margin in zip(rows, values, strict=True):
        chooses_stop = (margin >= 0) == (row["swap"] == 0)
        stop_margin = margin if row["swap"] == 0 else -margin
        row.update(a_minus_b=margin, stop_margin=stop_margin, stops=chooses_stop,
                   correct=chooses_stop == row["root_done"])
    output.write_text(json.dumps(rows, indent=2))
    raw = [r for r in rows if not r["summary"] and r["positive_feedback"]]
    thresholds = sorted(set(r["stop_margin"] for r in raw))
    thresholds.append(thresholds[-1]+1)
    frontier = [{"threshold": t,
                 "local_stops": sum(r["stop_margin"] >= t for r in raw if not r["root_done"]),
                 "global_stops": sum(r["stop_margin"] >= t for r in raw if r["root_done"])}
                for t in thresholds]
    output.with_name("goal_scope_stop_thresholds.json").write_text(json.dumps(frontier, indent=2))
    for done in (False, True):
        for summary in (False, True):
            for positive in (False, True):
                rows_at = [r for r in rows if r["root_done"]==done and r["summary"]==summary
                           and r["positive_feedback"]==positive]
                print("scope pilot", done, summary, positive,
                      sum(r["correct"] for r in rows_at), len(rows_at), flush=True)
