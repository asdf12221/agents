"""Execute pinned BFCL gold calls on in-memory simulator objects and audit argument evidence."""
import argparse
import ast
from collections import Counter
from copy import deepcopy
import importlib
import inspect
import json
from pathlib import Path
import random
import re
import sys

MODULES = {
    "GorillaFileSystem": "gorilla_file_system",
    "MathAPI": "math_api",
    "MessageAPI": "message_api",
    "TicketAPI": "ticket_api",
    "TradingBot": "trading_bot",
    "TravelAPI": "travel_booking",
    "TwitterAPI": "posting_api",
    "VehicleControlAPI": "vehicle_control",
}
ROOT_MODULE = "bfcl_eval.eval_checker.multi_turn_eval.func_source_code"


def dataset(path):
    return {r["id"]: r for r in map(json.loads, path.open())}


def contains(text, needle):
    return bool(re.search(r"(?<!\w)"+re.escape(str(needle))+r"(?!\w)", text, flags=re.I))


def initialize(case, source, long):
    methods, docs = {}, {}
    for class_name in case["involved_classes"]:
        module = MODULES[class_name]
        cls = getattr(importlib.import_module(f"{ROOT_MODULE}.{module}"), class_name)
        simulator = cls()
        if hasattr(simulator, "_load_scenario"):
            simulator._load_scenario(deepcopy(case["initial_config"].get(class_name, {})), long_context=long)
        doc_path = source / "bfcl_eval/data/multi_turn_func_doc" / f"{module}.json"
        for doc in map(json.loads, doc_path.open()):
            name = doc["name"]
            method = getattr(simulator, name, None)
            if method is not None and not name.startswith("_"):
                methods[name] = method
                docs[name] = doc
    return methods, docs


def invoke(call, methods):
    assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    method = methods[call.func.id]
    def arg(node):
        return invoke(node, methods)[1] if isinstance(node, ast.Call) else ast.literal_eval(node)
    args = [arg(node) for node in call.args]
    kwargs = {slot.arg: arg(slot.value) for slot in call.keywords}
    bound = inspect.signature(method).bind(*args, **kwargs)
    return dict(bound.arguments), method(*args, **kwargs)


def serialize(obj):
    return json.dumps(obj, ensure_ascii=False, default=str, sort_keys=True)


def replay(case, gold, source, split, counts, outcomes, call_outcomes):
    random.seed(417193 + int(case["id"].rsplit("_", 1)[-1]))
    methods, docs = initialize(case, source, split=="long_context")
    history = []
    for turn, (messages, tools) in enumerate(zip(case["question"], gold["ground_truth"], strict=True)):
        for msg in messages:
            if msg["role"] == "user":
                history.append({"role": "user", "content": msg["content"], "turn": turn})
        for step, action in enumerate(tools):
            call = ast.parse(action, mode="eval").body
            tool = call.func.id
            args, response = invoke(call, methods)
            counts["calls_replayed"] += 1
            if isinstance(response, dict) and "error" in response:
                counts["tool_error"] += 1
            scalar = {name:value for name,value in args.items() if type(value) in (str,int,float,bool)}
            if len(scalar) == len(args) and len(args) >= 2 and any(r["role"]=="tool" for r in history):
                call_outcomes.append({
                    "id":case["id"], "split":split, "turn":turn, "step":step,
                    "tool":tool, "args":scalar, "history":history.copy(),
                    "properties":docs[tool]["parameters"].get("properties",{}),
                })
            for name, value in args.items():
                if type(value) not in (str, int) or len(str(value)) < (3 if type(value) is str else 4):
                    continue
                text_indices = [
                    i for i, event in enumerate(history)
                    if event["role"] != "tool" and contains(event["content"], value)
                ]
                tool_indices = [
                    i for i, event in enumerate(history)
                    if event["role"] == "tool" and contains(event["content"], value)
                ]
                if tool_indices:
                    counts["seen_in_prior_response"] += 1
                if not tool_indices or text_indices:
                    continue
                counts["only_prior_response"] += 1
                outcomes.append({
                    "id": case["id"], "split": split, "turn": turn, "step": step,
                    "tool": tool, "field": name, "truth": value, "support": tool_indices,
                    "history": history.copy(),
                    "schema": docs[tool]["parameters"].get("properties", {}).get(name, {}),
                })
            history.append({"role":"assistant","content":action,"turn":turn})
            history.append({"role":"tool","name":tool,"content":serialize(response),"turn":turn})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    result = {}
    result_rows = []
    call_rows = []
    for split in ("base","long_context"):
        cases = dataset(args.datasets/f"_{split}.json")
        golds = dataset(args.datasets/f"possible_answer_{split}.json")
        assert cases.keys() == golds.keys()
        counter = Counter()
        failures = []
        for key, case in cases.items():
            try:
                counts, rows, completed_calls = Counter(), [], []
                replay(case, golds[key], args.source, split, counts, rows, completed_calls)
            except (KeyError, ValueError, TypeError, AssertionError, ImportError, AttributeError) as ex:
                failures.append({"id":key, "type":type(ex).__name__, "reason":str(ex)[:120]})
                continue
            result_rows.extend(rows)
            call_rows.extend(completed_calls)
            counter.update(counts)
            counter["cases_complete"] += 1
        result[split] = {"cases_total":len(cases), **counter, "failures":failures}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"audit.json").write_text(json.dumps(result, indent=2)+"\n")
    with (args.out/"evidence_cases.jsonl").open("w") as stream:
        for row in result_rows:
            stream.write(serialize(row)+"\n")
    with (args.out/"call_cases.jsonl").open("w") as stream:
        for row in call_rows:
            stream.write(serialize(row)+"\n")
    print(serialize({k:{name: val for name,val in info.items() if name!="failures"}
                     for k,info in result.items()}))


if __name__ == "__main__":
    main()
