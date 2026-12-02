#!/usr/bin/env python3
"""Controlled 4-group (+ centralized reference) pilot runner for COSMIC."""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from board import CRDTBoard, LWWBoard, merge_crdt
from cosmic_loader import COSMIC_TASKS, CosmicSample, build_mock_cosmic_samples, load_cosmic_pilot
from protocol import (
    BOARD_ROUND0_SYSTEM_PROMPT,
    BOARD_ROUND1_SYSTEM_PROMPT,
    FINAL_MCQ_SYSTEM_PROMPT,
    AgentPatch,
    apply_patch_to_board,
    get_board_json_schema,
    parse_agent_patch,
)

ALL_MODES = ["single_view", "nl_dialogue", "board_lww", "board_crdt", "both_views"]


class BaseBackend:
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Sequence[str] = (),
        max_tokens: int = 256,
        json_schema: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        raise NotImplementedError


class OpenAICompatibleVLMBackend(BaseBackend):
    """Calls a local vLLM OpenAI-compatible server (e.g., Qwen/Qwen3-VL-8B-Instruct on 4090)."""

    def __init__(
        self,
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        base_url: str = "http://127.0.0.1:8000/v1",
        temperature: float = 0.0,
        use_guided_json: bool = True,
        timeout: int = 120,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.use_guided_json = use_guided_json
        self.timeout = timeout

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Sequence[str] = (),
        max_tokens: int = 256,
        json_schema: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        content: List[Dict[str, Any]] = []
        for img in images:
            if img:
                content.append({"type": "image_url", "image_url": {"url": img}})
        content.append({"type": "text", "text": user_prompt})
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        if self.use_guided_json and json_schema is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": json_schema}

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])


class MockBackend(BaseBackend):
    """Deterministic mock backend for CPU end-to-end verification."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Sequence[str] = (),
        max_tokens: int = 256,
        json_schema: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        meta = metadata or {}
        role = meta.get("role", "")
        agent = meta.get("agent", "")
        if role == "board_r0":
            if agent == "answerer":
                return json.dumps(
                    {
                        "ops": [
                            {"op": "obs", "key": "brown_desk", "desc": "brown wood desk in front", "loc": "front"},
                            {"op": "obs", "key": "chair", "desc": "white chair beside brown desk", "loc": "front"},
                            {"op": "ask", "to": "helper", "q": "Do you see the brown desk or any other chairs?"},
                        ]
                    }
                )
            return json.dumps(
                {
                    "ops": [
                        {"op": "obs", "key": "brown_desk", "desc": "brown wood desk on right", "loc": "right"},
                        {"op": "obs", "key": "chair", "desc": "white chair beside brown desk", "loc": "right"},
                        {"op": "obs", "key": "chair_2", "desc": "black chair by left wall", "loc": "left"},
                    ]
                }
            )
        if role == "board_r1":
            return json.dumps(
                {
                    "ops": [
                        {"op": "link", "a": "A-r0-0", "b": "H-r0-0", "rel": "same_as", "st": "verified"},
                        {"op": "link", "a": "A-r0-1", "b": "H-r0-1", "rel": "same_as", "st": "verified"},
                        {"op": "reply", "qid": "Q-A-r0-2", "ans": "Same brown desk and white chair, plus 1 black chair."},
                    ]
                }
            )
        if role == "nl_turn":
            if agent == "answerer":
                return "I see a brown desk and a white chair in front of me. What do you see?"
            return "I also see the brown desk and white chair on my right, plus a black chair on the left."
        # Final answer readout
        if "How many chairs" in user_prompt:
            if "black chair" in user_prompt and "white chair" in user_prompt:
                return json.dumps({"rationale": "One shared white chair plus one black chair = 2.", "answer": "B"})
            return json.dumps({"rationale": "Only one chair visible.", "answer": "A"})
        return json.dumps({"rationale": "Both see the brown desk.", "answer": "A"})


def format_options(options: Dict[str, str]) -> str:
    if not options:
        return ""
    return "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))


def extract_answer(raw_text: str, options: Dict[str, str]) -> str:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*(.*?)\s*```$", r"\1", cleaned, flags=re.DOTALL)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        ans = cleaned
    else:
        ans = obj.get("answer", "") if isinstance(obj, dict) else obj
    if not isinstance(ans, str):
        return ""
    ans = ans.strip()
    if not options:
        return ans[:64]
    if ans.upper() in options:
        return ans.upper()
    matches = [k for k, text in options.items() if ans.casefold() == text.strip().casefold()]
    return matches[0] if len(matches) == 1 else ""


def is_correct(pred: str, gt: str, options: Dict[str, str]) -> bool:
    p = pred.strip().lower()
    g = gt.strip().lower()
    if p == g:
        return True
    if options and g.upper() in options and p == options[g.upper()].strip().lower():
        return True
    return False


def _final_schema(options: Dict[str, str]) -> Optional[Dict[str, Any]]:
    if not options:
        return None
    return {
        "name": "cosmic_final_mcq",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "rationale": {"type": "string", "maxLength": 200},
                "answer": {"type": "string", "enum": sorted(options.keys())},
            },
            "required": ["rationale", "answer"],
            "additionalProperties": False,
        },
    }


def _ask_final(
    backend: BaseBackend,
    sample: CosmicSample,
    context_block: str,
    images: Sequence[str],
    mode: str,
) -> str:
    opt_block = f"\nOptions:\n{format_options(sample.options)}" if sample.options else ""
    map_note = ("\nThe last image is the candidate top-down map to judge."
                if sample.map_image_b64 else "")
    prompt = f"{context_block}{map_note}\nQuestion: {sample.question}{opt_block}"
    raw = backend.generate(
        system_prompt=FINAL_MCQ_SYSTEM_PROMPT,
        user_prompt=prompt,
        images=images,
        max_tokens=160,
        json_schema=_final_schema(sample.options),
        metadata={"role": "final_answer", "mode": mode, "sample_id": sample.sample_id},
    )
    return extract_answer(raw, sample.options)


def run_board_mode(
    backend: BaseBackend,
    sample: CosmicSample,
    use_crdt: bool,
    *,
    mode: str = "",
    restrict_helper: bool = False,
    round0_only: bool = False,
) -> Dict[str, Any]:
    """Run Board-CRDT or Board-LWW under BOTH forward (A->H) and reverse (H->A) arrival orders."""
    mode = mode or ("board_crdt" if use_crdt else "board_lww")
    opt_block = f"\nOptions:\n{format_options(sample.options)}" if sample.options else ""
    r0_prompt = (
        f"Question: {sample.question}{opt_block}\n"
        f"Emit compact JSON ops with the visual observations, links, or 1 question needed to solve this."
    )

    a_note = ("The second attached image is the candidate map, not another agent's view.\n"
              if sample.map_image_b64 else "")
    if restrict_helper:
        from author_dialogue import authors
        _, helper_desc = authors().get_two_agent_task_descriptions(f"{sample.task}/test-00000.parquet")
        helper_context = (
            f"Goal: {sample.helper_goal}\n{helper_desc.strip()}\n"
            "You have no direct access to the answerer's question, options, or images."
        )
        helper_r0 = f"{helper_context}\nEmit compact JSON ops describing useful observations in your own view."
    else:
        helper_context = f"Question: {sample.question}{opt_block}"
        helper_r0 = r0_prompt

    # Round 0: parallel private-view observation
    raw_a0 = backend.generate(
        BOARD_ROUND0_SYSTEM_PROMPT,
        f"You are the answerer.\n{a_note}{r0_prompt}",
        images=sample.images("answerer"),
        max_tokens=256,
        json_schema=get_board_json_schema(0),
        metadata={"role": "board_r0", "agent": "answerer", "sample_id": sample.sample_id},
    )
    raw_h0 = backend.generate(
        BOARD_ROUND0_SYSTEM_PROMPT,
        f"You are the helper.\n{helper_r0}",
        images=sample.images("helper"),
        max_tokens=256,
        json_schema=get_board_json_schema(0),
        metadata={"role": "board_r0", "agent": "helper", "sample_id": sample.sample_id},
    )
    patch_a0 = parse_agent_patch("answerer", 0, raw_a0)
    patch_h0 = parse_agent_patch("helper", 0, raw_h0)
    comm_tokens = patch_a0.estimated_tokens() + patch_h0.estimated_tokens()
    comm_words = len(raw_a0.split()) + len(raw_h0.split())

    def _build_r0(order: str):
        if use_crdt:
            base = CRDTBoard(scene_id=sample.sample_id)
            st_a, _ = apply_patch_to_board(base, patch_a0)
            st_h, _ = apply_patch_to_board(base, patch_h0)
            return merge_crdt(st_a, st_h) if order == "forward" else merge_crdt(st_h, st_a)
        b = LWWBoard(scene_id=sample.sample_id)
        seq = [patch_a0, patch_h0] if order == "forward" else [patch_h0, patch_a0]
        for p in seq:
            b, _ = apply_patch_to_board(b, p)
        return b

    board_fwd = _build_r0("forward")
    board_rev = _build_r0("reverse")
    rounds_used = 1

    # Round 1: triggered ONLY if open queries or proposed links exist
    if not round0_only and board_fwd.needs_followup():
        rounds_used = 2
        r1_prompt = (
            f"Current Shared Board:\n{board_fwd.render_board()}\n\n"
            f"{helper_context}\n"
            f"Verify/reject proposed links or answer open queries addressed to you."
        )
        raw_h1 = backend.generate(
            BOARD_ROUND1_SYSTEM_PROMPT,
            f"You are the helper.\n{r1_prompt}",
            images=sample.images("helper"),
            max_tokens=256,
            json_schema=get_board_json_schema(1),
            metadata={"role": "board_r1", "agent": "helper", "sample_id": sample.sample_id},
        )
        patch_h1 = parse_agent_patch("helper", 1, raw_h1)
        comm_tokens += patch_h1.estimated_tokens()
        comm_words += len(raw_h1.split())
        if use_crdt:
            delta_h1, _ = apply_patch_to_board(board_fwd, patch_h1)
            board_fwd = merge_crdt(board_fwd, delta_h1)
            delta_h1_rev, _ = apply_patch_to_board(board_rev, patch_h1)
            board_rev = merge_crdt(board_rev, delta_h1_rev)
        else:
            board_fwd, _ = apply_patch_to_board(board_fwd, patch_h1)
            board_rev, _ = apply_patch_to_board(board_rev, patch_h1)

    state_same = board_fwd.state_hash() == board_rev.state_hash()
    text_fwd = board_fwd.render_board()
    text_rev = board_rev.render_board()

    ans_imgs = sample.images("answerer")
    pred_fwd = _ask_final(backend, sample, f"You see your own image.\n{text_fwd}", ans_imgs, mode)
    if text_rev == text_fwd:
        pred_rev = pred_fwd
    else:
        pred_rev = _ask_final(backend, sample, f"You see your own image.\n{text_rev}", ans_imgs, mode + "_rev")

    return {
        "sample_id": sample.sample_id,
        "task": sample.task,
        "mode": mode,
        "pred": pred_fwd,
        "pred_reverse": pred_rev,
        "gt": sample.answer,
        "correct": is_correct(pred_fwd, sample.answer, sample.options),
        "correct_reverse": is_correct(pred_rev, sample.answer, sample.options),
        "order_state_identical": state_same,
        "answer_flipped_on_reverse": pred_fwd != pred_rev,
        "comm_tokens": comm_tokens,
        "comm_words": comm_words,
        "rounds_used": rounds_used,
        "lww_overwrites": 0 if use_crdt else board_fwd.overwrite_count,
        "patch_parse": [patch_a0.parse_ok, patch_h0.parse_ok],
        "patch_ops": [len(patch_a0.ops), len(patch_h0.ops)],
        "board_forward": text_fwd,
        "board_reverse": text_rev,
    }


def run_sample(backend: BaseBackend, sample: CosmicSample, mode: str, nl_turns: int = 2) -> Dict[str, Any]:
    ans_imgs = sample.images("answerer")
    hlp_imgs = sample.images("helper")

    if mode == "single_view":
        pred = _ask_final(backend, sample, "You see only your own image.", ans_imgs, mode)
        return {
            "sample_id": sample.sample_id, "task": sample.task, "mode": mode,
            "pred": pred, "gt": sample.answer, "correct": is_correct(pred, sample.answer, sample.options),
            "comm_tokens": 0, "comm_words": 0, "rounds_used": 0,
        }
    if mode == "both_views":
        both = [x for x in (sample.answerer_image_b64, sample.helper_image_b64, sample.map_image_b64) if x]
        pred = _ask_final(backend, sample, "Both egocentric views of the room are attached.", both, mode)
        return {
            "sample_id": sample.sample_id, "task": sample.task, "mode": mode,
            "pred": pred, "gt": sample.answer, "correct": is_correct(pred, sample.answer, sample.options),
            "comm_tokens": 0, "comm_words": 0, "rounds_used": 1,
        }
    if mode == "nl_dialogue":
        transcript: List[str] = []
        comm_tokens, comm_words = 0, 0
        opt_block = f"\nOptions:\n{format_options(sample.options)}" if sample.options else ""
        for turn in range(nl_turns):
            for ag, imgs in [("answerer", ans_imgs), ("helper", hlp_imgs)]:
                hist = "\n".join(transcript) if transcript else "(none)"
                msg = backend.generate(
                    "You are collaborating with a partner who sees a different view of the same room. Reply concisely.",
                    (f"You are {ag}. "
                     + ("The second attached image is the candidate map to judge. "
                        if ag == "answerer" and sample.map_image_b64 else "")
                     + f"Question: {sample.question}{opt_block}\nHistory:\n{hist}"),
                    images=imgs,
                    max_tokens=256,
                    metadata={"role": "nl_turn", "agent": ag, "turn": turn, "sample_id": sample.sample_id},
                )
                transcript.append(f"[{ag} t{turn}]: {msg}")
                comm_words += len(msg.split())
                comm_tokens += max(1, (len(msg.encode("utf-8")) + 3) // 4)
        pred = _ask_final(backend, sample, "Dialogue:\n" + "\n".join(transcript), ans_imgs, mode)
        return {
            "sample_id": sample.sample_id, "task": sample.task, "mode": mode,
            "pred": pred, "gt": sample.answer, "correct": is_correct(pred, sample.answer, sample.options),
            "comm_tokens": comm_tokens, "comm_words": comm_words, "rounds_used": nl_turns,
        }
    if mode == "board_lww":
        return run_board_mode(backend, sample, use_crdt=False)
    if mode == "board_crdt":
        return run_board_mode(backend, sample, use_crdt=True)
    raise ValueError(f"Unknown mode: {mode}")


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    by_task: Dict[str, Dict[str, Any]] = {}
    for t in sorted({r["task"] for r in rows}):
        sub = [r for r in rows if r["task"] == t]
        by_task[t] = {
            "n": len(sub),
            "acc": round(sum(1 for r in sub if r["correct"]) / len(sub), 4),
        }
    out: Dict[str, Any] = {
        "n": n,
        "acc": round(sum(1 for r in rows if r["correct"]) / n, 4),
        "avg_comm_tokens": round(sum(r.get("comm_tokens", 0) for r in rows) / n, 1),
        "avg_comm_words": round(sum(r.get("comm_words", 0) for r in rows) / n, 1),
        "by_task": by_task,
    }
    if "order_state_identical" in rows[0]:
        out["order_state_identical_rate"] = round(sum(1 for r in rows if r["order_state_identical"]) / n, 4)
        out["answer_flip_rate"] = round(sum(1 for r in rows if r["answer_flipped_on_reverse"]) / n, 4)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="COSMIC 100-question controlled pilot runner.")
    p.add_argument("--data-dir", type=str, default=None, help="Path to mair-lab/Cosmic data dir (omit with --backend mock).")
    p.add_argument("--per-task", type=int, default=20, help="Stratified questions per COSMIC task (20 x 5 = 100).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", choices=["mock", "vllm"], default="mock")
    p.add_argument("--model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--nl-turns", type=int, default=2)
    p.add_argument("--modes", nargs="+", default=["single_view", "nl_dialogue", "board_lww", "board_crdt"], choices=ALL_MODES)
    p.add_argument("--output-dir", type=str, default="outputs/cosmic_pilot")
    args = p.parse_args()

    samples = (
        load_cosmic_pilot(args.data_dir, per_task=args.per_task, seed=args.seed)
        if args.data_dir
        else build_mock_cosmic_samples()
    )
    backend: BaseBackend = (
        MockBackend()
        if args.backend == "mock"
        else OpenAICompatibleVLMBackend(model=args.model, base_url=args.base_url, temperature=args.temperature)
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_all: Dict[str, Any] = {}

    for mode in args.modes:
        rows = [run_sample(backend, s, mode=mode, nl_turns=args.nl_turns) for s in samples]
        summary_all[mode] = summarize(rows)
        with (out_dir / f"traces_{mode}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    (out_dir / "summary.json").write_text(json.dumps(summary_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary_all, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
