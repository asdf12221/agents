#!/usr/bin/env python3
"""Fixed T+G communication for matched private-view SpatialCRDT QA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

SYSTEM = ("You are a debater in a spatial QA team. Inspect only your own frames. "
          "Assess peer claims critically; a peer claim is not proof of visibility in your camera.")
MODE = "aim_fixed_tg"
UPSTREAM_COMMIT = "fc031b0"
ROUNDS = 2
CAP = 512


def pack(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def obj(**props):
    return dict(type="object", properties=props, required=list(props), additionalProperties=False)


def string(limit):
    return dict(type="string", minLength=1, maxLength=limit)


def array(item, count):
    return dict(type="array", items=item, maxItems=count)


def schema(options):
    node = obj(id=string(8), name=string(44), attributes=array(string(29), 2))
    edge = obj(subject=string(8), predicate=string(32), object=string(8))
    return dict(name="fixed_tg", strict=True, schema=obj(
        answer=dict(type="string", enum=[*sorted(options), "?"]), reasoning=string(235),
        graph=obj(objects=array(node, 6), relationships=array(edge, 8))))


def normalize(raw, validator):
    try:
        packet = json.loads(raw)
    except ValueError:
        return None
    if not validator.is_valid(packet):
        return None
    graph = packet["graph"]
    nodes = {node["id"]: node for node in reversed(graph["objects"])}
    graph["objects"] = list(reversed(list(nodes.values())))
    graph["relationships"] = [edge for edge in graph["relationships"]
                              if edge["subject"] in nodes and edge["object"] in nodes
                              and edge["subject"] != edge["object"]]
    return packet


def protocol(sample, generate, validate):
    from spatial_crdt.coordinator import FINAL_SYSTEM_PROMPT, extract_mcq_letter_strict, format_options
    from spatial_crdt.patches import get_final_answer_json_schema
    agents = sample.agents
    base = f"Question: {sample.question}\nOptions:\n{format_options(sample.options)}"
    latest, calls = {}, []
    spec = schema(sample.options)
    for phase in range(ROUNDS):
        for agent in agents:
            peers = {a: p for a, p in latest.items() if a != agent.agent_id}
            role = "Propose a provisional answer from your view" if agent is agents[0] else (
                "Cross-check the current answers against your own view; retain them if supported")
            prompt = (f"You are {agent.agent_id}, debate round {phase + 1}. {role}.\n{base}\n"
                      f"Latest peer evidence, each graph local to its sender: {pack(peers)}\n"
                      "Return a JSON object (answer, reasoning, graph). Use a choice letter, or '?' if you cannot tell. "
                      "Give a brief reason. In graph, list up to six observed objects with id, name, and up to two attributes, "
                      "and up to eight spatial relationships (subject id, predicate, object id). "
                      "Treat temporal and camera frames as local; never add a node or edge from a peer unless supported by your own frames.")
            raw = generate(SYSTEM, prompt, agent.image_paths, 0., CAP, spec)
            packet = normalize(raw, validate)
            if packet is not None:
                latest[agent.agent_id] = packet
            calls.append(dict(role="tg_turn", agent=agent.agent_id, round=phase, images=agent.image_paths,
                              user_prompt=prompt, raw=raw, artifact=packet, context=peers,
                              wire=pack({agent.agent_id: packet}) if packet is not None else ""))
    prompt = (f"You judge the debate as {agents[0].agent_id}; only your camera frames are attached. "
              "The reports may disagree. Weigh graph and text against your view, and do not interpret view-local "
              "left/right or depth as measurements in a shared frame. Use the attached images and evidence to choose.\n"
              f"Latest T+G reports: {pack(latest)}\n\n{base}")
    final_spec = get_final_answer_json_schema(sorted(sample.options))
    raw = generate(FINAL_SYSTEM_PROMPT, prompt, agents[0].image_paths, 0., 256, final_spec)
    pred = extract_mcq_letter_strict(raw, sorted(sample.options))
    calls.append(dict(role="final_answer", agent=agents[0].agent_id, images=agents[0].image_paths,
                      user_prompt=prompt, raw=raw, context=latest))
    return dict(sample_id=sample.sample_id, category=sample.category, mode=MODE, predicted_answer=pred,
                ground_truth=sample.answer, correct=pred == sample.answer, missing_answer=pred is None, calls=calls)


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "manifest", "output", "model"):
        p.add_argument(f"--{key}", required=True, type=Path)
    p.add_argument("--dataset", required=True, choices=("egoteam", "rendered_gt"))
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--hf-schema-batch", type=int, default=2)
    a = p.parse_args()
    sys.path.insert(0, str(a.source.resolve()))
    from jsonschema import Draft7Validator
    from spatial_crdt.datasets import load_mario_jsonl
    from spatial_crdt.vlm_backend import HFQwen3VLBackend
    from spatial_crdt_v2_hf_schema import BatchedSchemaDecoder
    import torch
    from importlib.metadata import version
    if torch.cuda.device_count() != 1 or "RTX 4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Each process must see exactly one RTX 4090")
    data = load_mario_jsonl(str(a.manifest), dataset_name=a.dataset)
    if not data or len({s.sample_id for s in data}) != len(data):
        raise ValueError("Invalid manifest")
    for s in data:
        if s.answer not in s.options or any(not ag.image_paths or not all(Path(p).is_file() for p in ag.image_paths)
                                         for ag in s.agents):
            raise ValueError(f"Invalid sample: {s.sample_id}")
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config.update(mode=MODE, upstream=UPSTREAM_COMMIT, rounds=ROUNDS, max_turn_tokens=CAP,
                  manifest_sha256=digest(a.manifest), backend_sha256=digest(Path(__file__).with_name("spatial_crdt_v2_hf_schema.py")),
                  runner_sha256=digest(__file__), versions={k: version(k) for k in ("torch", "transformers", "xgrammar")},
                  model_config_sha256={p.name: digest(p) for p in a.model.glob("*.json") if p.is_file()},
                  source_sha256={p.name: digest(p) for p in (a.source/"spatial_crdt").glob("*.py")})
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output/"config.json").write_text(json.dumps(config, indent=2)+"\n")
    decoder = BatchedSchemaDecoder(HFQwen3VLBackend(str(a.model)), a.hf_schema_batch)

    def evaluate(s):
        row = protocol(s, decoder.generate, Draft7Validator(schema(s.options)["schema"]))
        print(s.sample_id, flush=True)
        return row

    try:
        with ThreadPoolExecutor(max_workers=a.jobs) as pool, (a.output/"traces.jsonl").open("x") as f:
            for row in pool.map(evaluate, data):
                f.write(pack(row)+"\n")
                f.flush()
    finally:
        decoder.close()
    (a.output/"done.json").write_text(pack(dict(rows=len(data)))+"\n")


if __name__ == "__main__":
    main()
