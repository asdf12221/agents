#!/usr/bin/env python3
"""Stage 1: Collect Qwen3-8B ReAct trajectories & white-box hidden states on ALFWorld.

Records per-step behavioral signals (invalid action, exact repeat, 2-step ping-pong loop,
stagnation) AND last-prefix-token residual-stream hidden states at layers [12, 16, 20, 24, 28, 32]
right before the model generates its Thought/Action.

Supports:
  - Real ALFWorld + local Qwen3-8B (BF16 HuggingFace, enable_thinking=False)
  - `--mock` mode for zero-GPU unit/pipeline verification
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


DEFAULT_LAYERS = (12, 16, 20, 24, 28, 32)

SYSTEM_PROMPT = (
    "You are an embodied household assistant solving a text-based ALFWorld task. "
    "At each step, carefully read the latest observation and output:\n"
    "Thought: <brief 1-sentence reasoning>\n"
    "Action: <one exact valid command>\n"
    "Never repeat an action that just returned 'Nothing happens.'."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect Qwen3-8B trajectories & hidden states on ALFWorld.")
    p.add_argument("--model", type=str, default="/path/to/Qwen3-8B", help="Local path or HF ID for Qwen3-8B")
    p.add_argument("--alfworld_config", type=str, default=None, help="Optional ALFWorld base_config.yaml path")
    p.add_argument("--split", type=str, default="eval_out_of_distribution", choices=["train", "eval_in_distribution", "eval_out_of_distribution"])
    p.add_argument("--num_episodes", type=int, default=60, help="Number of episodes to collect (134 = full eval_out_of_distribution)")
    p.add_argument("--start_episode", type=int, default=0, help="Start episode index (for multi-GPU sharding)")
    p.add_argument("--max_steps", type=int, default=35, help="Max interaction steps per episode")
    p.add_argument("--layers", type=int, nargs="+", default=list(DEFAULT_LAYERS))
    p.add_argument("--max_new_tokens", type=int, default=96)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--include_admissible", action="store_true", help="Include admissible commands hint in prompt")
    p.add_argument("--out", type=str, default="results/alfworld-stage1-qwen3-8b")
    p.add_argument("--mock", action="store_true", help="Run synthetic mock episodes for local pipeline verification")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def parse_thought_and_action(text: str) -> Tuple[str, str]:
    thought = ""
    action = ""
    m_t = re.search(r"Thought:\s*(.+?)(?:\nAction:|\Z)", text, flags=re.S | re.I)
    if m_t:
        thought = m_t.group(1).strip()
    m_a = re.search(r"Action:\s*(.+)", text, flags=re.I)
    if m_a:
        action = m_a.group(1).strip().splitlines()[0].strip()
    else:
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        action = lines[-1] if lines else "look"
    # Strip wrapping quotes or backticks
    action = action.strip("`\"' ")
    return thought, action


def detect_step_flags(action: str, obs_after: str, prev_actions: List[str]) -> Dict[str, bool]:
    is_invalid = "nothing happens" in obs_after.lower()
    is_exact_repeat = len(prev_actions) >= 1 and action.lower() == prev_actions[-1].lower()
    is_pingpong = (
        len(prev_actions) >= 2
        and action.lower() == prev_actions[-2].lower()
        and action.lower() != prev_actions[-1].lower()
    )
    # Stagnant repeat of an earlier identical action in last 5 steps
    is_recent_repeat = any(action.lower() == a.lower() for a in prev_actions[-5:])
    return {
        "is_invalid": is_invalid,
        "is_exact_repeat": is_exact_repeat,
        "is_pingpong": is_pingpong,
        "is_recent_repeat": is_recent_repeat,
    }


def classify_task_type(game_file: str) -> str:
    low = game_file.lower()
    for key in (
        "pick_clean_then_place",
        "pick_heat_then_place",
        "pick_cool_then_place",
        "pick_two_obj",
        "look_at_obj",
        "pick_and_place",
    ):
        if key in low:
            return key
    return "other"


def format_history_prompt(init_obs: str, history: List[Tuple[str, str]], admissible: Optional[List[str]] = None) -> str:
    parts = [f"Initial Observation:\n{init_obs.strip()}"]
    # Keep last 12 turns to prevent context bloat while preserving full short-term trajectory
    window = history[-12:]
    if len(history) > 12:
        parts.append(f"... ({len(history) - 12} earlier steps omitted) ...")
    for idx, (act, obs) in enumerate(window, start=max(1, len(history) - len(window) + 1)):
        parts.append(f"Step {idx} Action: {act}\nStep {idx} Observation: {obs.strip()}")
    if admissible:
        parts.append("Admissible commands: " + " | ".join(admissible[:25]))
    parts.append("Respond with:\nThought: ...\nAction: ...")
    return "\n\n".join(parts)


class QwenHFRunner:
    """Direct HuggingFace BF16 runner capturing pre-generation residual hidden states."""

    def __init__(self, model_path: str, layers: Tuple[int, ...]) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.layers = tuple(layers)
        local_only = Path(model_path).exists()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_only)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=local_only,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
        ).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        n_layers = int(self.model.config.num_hidden_layers)
        for l in self.layers:
            if l >= n_layers:
                raise ValueError(f"Requested layer {l} >= num_hidden_layers ({n_layers})")

    def step_generate(
        self, user_content: str, max_new_tokens: int = 96, temperature: float = 0.0
    ) -> Tuple[str, Dict[int, np.ndarray]]:
        torch = self.torch
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        try:
            prompt_str = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_str = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        device = next(self.model.parameters()).device
        enc = self.tokenizer(prompt_str, return_tensors="pt", truncation=True, max_length=3584).to(device)
        prompt_len = int(enc["input_ids"].shape[1])

        with torch.no_grad():
            # 1. Single prefill forward to capture exact last-prefix-token hidden states
            prefill = self.model(**enc, output_hidden_states=True, use_cache=False)
            h_map: Dict[int, np.ndarray] = {}
            for l in self.layers:
                h = prefill.hidden_states[l + 1][0, -1, :].float().cpu().numpy().astype(np.float16)
                h_map[l] = h

            # 2. Generate Thought + Action
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": self.tokenizer.pad_token_id,
                "do_sample": temperature > 0.0,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
            out_ids = self.model.generate(**enc, **gen_kwargs)
            gen_text = self.tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True)

        return gen_text.strip(), h_map


def run_mock_collection(args: argparse.Namespace) -> None:
    """Zero-GPU synthetic trajectory generator for testing the full Stage 1 autopsy pipeline."""
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dim = 64
    layers = tuple(args.layers)

    # Create distinct orthogonal drift directions in mock hidden space to test geometric diagnostics
    u_invalid = rng.normal(size=(dim,)); u_invalid /= np.linalg.norm(u_invalid)
    u_loop = rng.normal(size=(dim,)); u_loop -= np.dot(u_loop, u_invalid) * u_invalid; u_loop /= np.linalg.norm(u_loop)
    u_stagn = rng.normal(size=(dim,)); u_stagn /= np.linalg.norm(u_stagn)

    task_types = ["pick_and_place", "pick_clean_then_place", "pick_heat_then_place", "look_at_obj"]
    step_records: List[Dict[str, Any]] = []
    hidden_by_layer: Dict[int, List[np.ndarray]] = {l: [] for l in layers}

    for ep in range(args.num_episodes):
        ttype = task_types[ep % len(task_types)]
        will_succeed = (ep % 2 == 0)
        n_steps = int(rng.integers(8, 16)) if will_succeed else args.max_steps
        fail_mode = None if will_succeed else ("invalid" if ep % 3 == 1 else "loop")
        prev_actions: List[str] = []

        for t in range(n_steps):
            if will_succeed:
                act = f"go to table {t}"
                obs_after = "You arrive at the table."
            elif fail_mode == "invalid" and t >= 6:
                act = f"take apple {t} from fridge 1"
                obs_after = "Nothing happens."
            elif fail_mode == "loop" and t >= 6:
                act = "go to desk 1" if t % 2 == 0 else "go to shelf 2"
                obs_after = "You see a desk." if t % 2 == 0 else "You see a shelf."
            else:
                act = f"examine drawer {t}"
                obs_after = "The drawer is empty."

            flags = detect_step_flags(act, obs_after, prev_actions)
            prev_actions.append(act)

            # Synthetic hidden state: starts drifting 1 step early on failed episodes!
            for l in layers:
                h = rng.normal(scale=0.5, size=(dim,))
                if not will_succeed and t >= 5:
                    scale = 2.6 if l in (16, 20) else 0.7
                    if fail_mode == "invalid":
                        h += scale * u_invalid
                    else:
                        h += scale * u_loop
                    if t >= 12:
                        h += 0.4 * u_stagn
                hidden_by_layer[l].append(h.astype(np.float16))

            step_records.append(
                {
                    "episode_id": ep,
                    "task_type": ttype,
                    "step": t,
                    "thought": f"mock thought {t}",
                    "action": act,
                    "obs_after": obs_after,
                    "episode_success": will_succeed,
                    **flags,
                }
            )

    with (out_dir / "trajectories.jsonl").open("w", encoding="utf-8") as f:
        for rec in step_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    np.savez_compressed(
        out_dir / "hidden_states.npz",
        **{f"layer_{l}": np.stack(hidden_by_layer[l], axis=0) for l in layers},
    )
    meta = {
        "model": "mock",
        "split": args.split,
        "num_episodes": args.num_episodes,
        "total_steps": len(step_records),
        "layers": list(layers),
        "max_steps": args.max_steps,
    }
    (out_dir / "collection_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[MOCK] Saved {len(step_records)} steps across {args.num_episodes} episodes to {out_dir}")


def run_real_collection(args: argparse.Namespace) -> None:
    import yaml
    import alfworld.agents.environment as alf_env

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = tuple(args.layers)

    if args.alfworld_config:
        cfg_path = Path(args.alfworld_config)
    else:
        # Locate default ALFWorld config bundled in package or ALFWORLD_DATA
        pkg_dir = Path(alf_env.__file__).resolve().parent.parent.parent
        candidates = [
            pkg_dir / "configs" / "base_config.yaml",
            Path(os.environ.get("ALFWORLD_DATA", "")) / "base_config.yaml",
        ]
        cfg_path = next((c for c in candidates if c.is_file()), None)
        if cfg_path is None:
            raise FileNotFoundError("Pass --alfworld_config /path/to/base_config.yaml")

    with cfg_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    env_type = config["env"]["type"]
    env_cls = alf_env.get_environment(env_type)
    env = env_cls(config, train_eval=args.split)
    env = env.init_env(batch_size=1)

    runner = QwenHFRunner(args.model, layers=layers)

    # Skip ahead if sharded across GPUs
    for _ in range(args.start_episode):
        env.reset()

    step_records: List[Dict[str, Any]] = []
    hidden_by_layer: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    t0 = time.time()

    for local_idx in range(args.num_episodes):
        ep_id = args.start_episode + local_idx
        obs_list, info = env.reset()
        init_obs = obs_list[0]
        game_file = info.get("extra.gamefile", [""])[0] if isinstance(info, dict) else ""
        task_type = classify_task_type(str(game_file))

        history: List[Tuple[str, str]] = []
        prev_actions: List[str] = []
        ep_steps: List[Dict[str, Any]] = []
        done = False
        won = False

        for step_idx in range(args.max_steps):
            admissible = info.get("admissible_commands", [None])[0] if args.include_admissible else None
            user_prompt = format_history_prompt(init_obs, history, admissible=admissible)
            raw_gen, h_map = runner.step_generate(user_prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature)
            thought, action = parse_thought_and_action(raw_gen)

            obs_list, scores, dones, info = env.step([action])
            obs_after = obs_list[0]
            done = bool(dones[0])
            won = bool(info.get("won", [False])[0]) if isinstance(info, dict) else bool(scores[0] > 0)

            flags = detect_step_flags(action, obs_after, prev_actions)
            prev_actions.append(action)
            history.append((action, obs_after))

            for l in layers:
                hidden_by_layer[l].append(h_map[l])

            ep_steps.append(
                {
                    "episode_id": ep_id,
                    "task_type": task_type,
                    "game_file": str(game_file),
                    "step": step_idx,
                    "thought": thought,
                    "action": action,
                    "obs_after": obs_after,
                    "won_at_step": won,
                    "episode_success": False,  # backfilled at end of episode
                    **flags,
                }
            )
            if done or won:
                break

        for rec in ep_steps:
            rec["episode_success"] = won
            step_records.append(rec)

        print(
            f"[ep {ep_id:03d}] {task_type:22s} | won={int(won)} | steps={len(ep_steps):2d} | "
            f"invalid={sum(r['is_invalid'] for r in ep_steps):2d} | "
            f"loop={sum(r['is_exact_repeat'] or r['is_pingpong'] for r in ep_steps):2d}"
        )

    with (out_dir / "trajectories.jsonl").open("w", encoding="utf-8") as f:
        for rec in step_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    np.savez_compressed(
        out_dir / "hidden_states.npz",
        **{f"layer_{l}": np.stack(hidden_by_layer[l], axis=0) for l in layers},
    )
    meta = {
        "model": args.model,
        "split": args.split,
        "start_episode": args.start_episode,
        "num_episodes": args.num_episodes,
        "total_steps": len(step_records),
        "layers": list(layers),
        "max_steps": args.max_steps,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "collection_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(step_records)} steps across {args.num_episodes} episodes to {out_dir}")


def main() -> None:
    args = parse_args()
    if args.mock:
        run_mock_collection(args)
    else:
        run_real_collection(args)


if __name__ == "__main__":
    main()
