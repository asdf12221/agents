#!/usr/bin/env python3
"""Resumable batched HF inference for the controlled COSMIC CRDT pilot."""
import argparse
import base64
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
from queue import Empty, Queue
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "evaluation/cosmic_crdt_v1"
sys.path.insert(0, str(PACKAGE))
from cosmic_loader import load_official_subset, sample_plan
from runner import ALL_MODES, BaseBackend, run_board_mode, run_sample, summarize
from author_dialogue import authors, run_author_dialogue
from request_board import REQUEST_MODES, collect_request, score_request

AUTHOR_MODES = ("nl_author_matched", "nl_author_official", "nl_author_one_exchange")
ALIGNED_BOARDS = ("board_lww_aligned", "board_crdt_aligned", "board_lww_r0", "board_crdt_r0")


def hash_file(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class SampleBackend(BaseBackend):
    def __init__(self, queue):
        self.queue = queue
        self.calls = []
        self.cache = {}

    def generate(self, system_prompt, user_prompt, images=(), max_tokens=256, json_schema=None, metadata=None):
        meta = metadata or {}
        role = meta.get("role")
        key = (system_prompt, user_prompt, tuple(images), max_tokens)
        reused = role == "board_r0" and key in self.cache
        if reused:
            text = self.cache[key]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    *[{"type": "image_url", "image_url": {"url": i}} for i in images],
                    {"type": "text", "text": user_prompt},
                ]},
            ]
            text = self.request(messages, max_tokens, 0.0)
            if role == "board_r0":
                self.cache[key] = text
        self.calls.append({**meta, "images": len(images), "reused": reused, "raw": text})
        return text

    def request(self, messages, max_tokens, temperature):
        f = Future()
        self.queue.put((f, messages, max_tokens, temperature))
        return f.result()

    def generate_history(self, query, metadata):
        messages = query["messages"]
        text = self.request(messages, query["max_completion_tokens"], query["temperature"])
        urls = [part["image_url"]["url"] for msg in messages if isinstance(msg["content"], list)
                for part in msg["content"] if part["type"] == "image_url"]
        self.calls.append({**metadata, "images": len(urls), "reused": False, "raw": text})
        return text


def sample_job(q, sample, modes, nl_turns):
    backend = SampleBackend(q)
    rows = []
    exchange, exchange_calls = None, None
    for mode in modes:
        backend.calls.clear()
        t = time.monotonic()
        if mode in AUTHOR_MODES:
            row = run_author_dialogue(backend, sample, native=mode == "nl_author_official",
                                      one_exchange=mode == "nl_author_one_exchange")
        elif mode in REQUEST_MODES:
            if exchange is None:
                exchange = collect_request(backend, sample)
                exchange_calls = list(backend.calls)
            else:
                backend.calls.extend(dict(call, reused=True) for call in exchange_calls)
            row = score_request(backend, sample, exchange, mode)
        elif mode in ALIGNED_BOARDS:
            row = run_board_mode(backend, sample, use_crdt=mode.startswith("board_crdt"),
                                 mode=mode, restrict_helper=True, round0_only=mode.endswith("_r0"))
        else:
            row = run_sample(backend, sample, mode, nl_turns)
        row.update(scene_id=sample.scene_id, row_index=sample.row_index,
                   answerer_role=sample.answerer_role, elapsed=round(time.monotonic()-t, 3),
                   calls=list(backend.calls))
        rows.append(row)
    return rows


def decoded_image(url, max_pixels):
    from PIL import Image
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
        return image.convert("RGB")


def infer_batch(group, proc, model, max_pixels):
    import torch
    prompts, images = [], []
    for _, history, _, _ in group:
        messages = []
        for msg in history:
            parts = msg["content"]
            if isinstance(parts, str):
                parts = [{"type": "text", "text": parts}]
            content = []
            for part in parts:
                if part["type"] == "image_url":
                    im = decoded_image(part["image_url"]["url"], max_pixels)
                    images.append(im)
                    content.append({"type": "image", "image": im})
                else:
                    content.append(part)
            messages.append({"role": msg["role"], "content": content})
        prompts.append(proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    with torch.inference_mode():
        enc = proc(text=prompts, images=images if images else None, padding=True,
                   max_pixels=max_pixels, return_tensors="pt").to("cuda")
        limit, temperature = group[0][-2:]
        kwargs = dict(temperature=temperature) if temperature else {}
        out = model.generate(**enc, max_new_tokens=limit, do_sample=temperature > 0, **kwargs)
        return proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def serve(futures, q, model, proc, limit, max_pixels):
    waiting = deque()
    while waiting or not all(f.done() for f in futures) or not q.empty():
        if waiting:
            first = waiting.popleft()
        else:
            try:
                first = q.get(timeout=.05)
            except Empty:
                continue
        batch, deferred = [first], deque()
        t_end = time.monotonic() + .025
        while len(batch) < limit:
            try:
                nxt = waiting.popleft() if waiting else q.get(timeout=max(0, t_end-time.monotonic()))
            except Empty:
                break
            if nxt[-2:] == first[-2:]:
                batch.append(nxt)
            else:
                deferred.append(nxt)
        waiting.extendleft(reversed(deferred))
        try:
            outputs = infer_batch(batch, proc, model, max_pixels)
        except Exception as exc:
            for request in batch:
                request[0].set_exception(exc)
        else:
            for request, output in zip(batch, outputs):
                request[0].set_result(output.strip())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "datasets/cosmic")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--per-task", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--nl-turns", type=int, default=2)
    p.add_argument("--max-image-pixels", type=int, default=200704)
    p.add_argument("--modes", nargs="+", choices=[*ALL_MODES, *AUTHOR_MODES, *ALIGNED_BOARDS, *REQUEST_MODES], default=ALL_MODES)
    p.add_argument("--match-manifest", type=Path)
    a = p.parse_args()
    if not (1 <= a.shards <= 4 and 0 <= a.shard < a.shards and 1 <= a.batch <= 8):
        p.error("Require 1–4 shards and 1–8 requests in a batch")
    if len(set(a.modes)) != len(a.modes):
        p.error("Each mode may appear only once")
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if torch.cuda.device_count() != 1 or "RTX 4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Each shard must see exactly one RTX 4090")
    torch.manual_seed(a.seed + a.shard)
    if any(mode in (*AUTHOR_MODES, *REQUEST_MODES) for mode in a.modes):
        authors()
    plan = list(sample_plan(a.data, a.per_task, a.seed))
    plan = plan[a.shard::a.shards]
    samples = load_official_subset(a.data, plan)
    if len({s.sample_id for s in samples}) != len(samples) or not samples:
        raise RuntimeError("Duplicate COSMIC IDs or empty shard")
    a.output.mkdir(parents=True, exist_ok=True)
    cfg = {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}
    cfg.update(
        plan=[dict(task=s.task,row_index=s.row_index,sample_id=s.sample_id,scene_id=s.scene_id,
                   answer=s.answer,answerer_role=s.answerer_role) for s in samples],
        code={f.name:hash_file(f) for f in [*PACKAGE.glob("*.py"),Path(__file__)] if not f.name.startswith("test_")},
        torch=torch.__version__, transformers=transformers.__version__,
        data_sources_sha256=hash_file(a.data/"sources.json"),
        model_index_sha256=hash_file(Path(a.model)/"model.safetensors.index.json"),
        decoding="greedy HF; JSON prompt without decoding constraints")
    if any(mode in (*AUTHOR_MODES, *REQUEST_MODES) for mode in a.modes):
        vendor = ROOT / "third_party/cosmic"
        cfg["author_source"] = {str(f.relative_to(vendor)): hash_file(f) for f in [
            vendor / "main.py", *sorted((vendor / "src").glob("*.py")),
            *sorted((vendor / "scripts/eval").glob("qwen_8B_eval_*.sh"))]}
        cfg["native_decoding"] = "HF sampling at temperature 1.0; other sampling values from model generation_config"
    if a.match_manifest:
        expected = {(r["task"], r["row_index"]): r for r in read_jsonl(a.match_manifest)}
        if (set(expected) != set(sample_plan(a.data, a.per_task, a.seed))
                or any(expected.get((r["task"], r["row_index"])) != r for r in cfg["plan"])):
            raise ValueError("Requested samples do not match the frozen manifest")
        cfg["match_manifest_sha256"] = hash_file(a.match_manifest)
    config = a.output / "config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("Output belongs to a different run configuration")
    config.write_text(json.dumps(cfg, indent=2) + "\n")
    paths = {mode: a.output/f"traces_{mode}.jsonl" for mode in a.modes}
    done = {mode: {row["sample_id"] for row in read_jsonl(path)} if path.exists() else set()
            for mode,path in paths.items()}
    jobs = [(sample, [m for m in a.modes if sample.sample_id not in done[m]]) for sample in samples]
    jobs = [(s,m) for s,m in jobs if m]
    start = time.monotonic()
    if jobs:
        proc = AutoProcessor.from_pretrained(a.model, local_files_only=True)
        proc.tokenizer.padding_side = "left"
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            a.model, dtype=torch.bfloat16, device_map={"":0}, attn_implementation="sdpa",
            local_files_only=True).eval()
        q = Queue()
        torch.cuda.reset_peak_memory_stats()
        with ThreadPoolExecutor(max_workers=a.batch) as pool:
            # Keep the model on the main thread and record each finished question immediately.
            for start_i in range(0, len(jobs), a.batch):
                current = jobs[start_i:start_i+a.batch]
                futures = [pool.submit(sample_job, q, s, ms, a.nl_turns) for s,ms in current]
                serve(futures, q, model, proc, a.batch, a.max_image_pixels)
                for future in as_completed(futures):
                    for row in future.result():
                        mode = row["mode"]
                        with paths[mode].open("a", encoding="utf-8") as f:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"shard {a.shard} {min(start_i+a.batch,len(jobs))}/{len(jobs)}; "
                      f"{time.monotonic()-start:.1f}s", flush=True)
    stats = {mode:summarize(read_jsonl(pth)) for mode,pth in paths.items()}
    (a.output/"summary.json").write_text(json.dumps(
        dict(modes=stats, peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,1),
             wall_seconds=round(time.monotonic()-start,2)), indent=2) + "\n")


if __name__ == "__main__":
    main()
