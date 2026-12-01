"""Pluggable VLM backends for SpatialCRDT v2 (vLLM JSON-Schema guided decoding, HF Qwen3-VL, and Mock)."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


class BaseVLMBackend(ABC):
    """Abstract interface for a multimodal agent backend."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: Sequence[str] = (),
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_schema: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate a text/JSON response given prompts, images, and optional JSON Schema."""


def _encode_image_data_url(image_path: str) -> str:
    path = Path(image_path)
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/jpeg"
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


class OpenAICompatibleVLMBackend(BaseVLMBackend):
    """Calls a local vLLM / SGLang OpenAI-compatible `/v1/chat/completions` endpoint with guided JSON."""

    def __init__(
        self,
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: Optional[str] = None,
        timeout_s: int = 120,
        use_guided_json: bool = True,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.timeout_s = timeout_s
        self.use_guided_json = use_guided_json

    def _post_payload(self, payload: Dict[str, Any]) -> str:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"]).strip()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: Sequence[str] = (),
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_schema: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        content: List[Dict[str, Any]] = []
        for img in image_paths:
            if img.startswith("http://") or img.startswith("https://"):
                url = img
            else:
                url = _encode_image_data_url(img)
            content.append({"type": "image_url", "image_url": {"url": url}})
        content.append({"type": "text", "text": user_prompt})

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.use_guided_json and json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": json_schema,
            }
            try:
                return self._post_payload(payload)
            except urllib.error.HTTPError:
                # Fallback to generic json_object if backend rejects strict json_schema
                payload["response_format"] = {"type": "json_object"}
                try:
                    return self._post_payload(payload)
                except urllib.error.HTTPError:
                    payload.pop("response_format", None)

        return self._post_payload(payload)


class HFQwen3VLBackend(BaseVLMBackend):
    """Direct local HuggingFace `transformers` backend for Qwen3-VL-4B / 8B-Instruct."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        device_map: str = "auto",
        dtype: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_name = model_name
        self.processor = AutoProcessor.from_pretrained(model_name)
        torch_dtype: Any = "auto" if dtype == "auto" else getattr(torch, dtype)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            dtype=torch_dtype,
            device_map=device_map,
        )
        self.model.eval()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: Sequence[str] = (),
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_schema: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        import torch
        from PIL import Image

        content: List[Dict[str, Any]] = []
        pil_images = []
        for p in image_paths:
            img = Image.open(p).convert("RGB")
            pil_images.append(img)
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": user_prompt})

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": content},
        ]
        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[prompt_text],
            images=pil_images if pil_images else None,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        trimmed = output_ids[:, inputs["input_ids"].shape[1]:]
        decoded = self.processor.batch_decode(trimmed, skip_special_tokens=True)
        return decoded[0].strip()


class MockSpatialBackend(BaseVLMBackend):
    """Deterministic synthetic backend supporting both `continuous_xy` and `discrete_bearing` schemas."""

    def __init__(self, inject_hallucination: bool = True) -> None:
        self.inject_hallucination = inject_hallucination

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: Sequence[str] = (),
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_schema: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        meta = metadata or {}
        role = meta.get("role", "patch_round0")

        if role == "patch_round0":
            agent_id = str(meta["agent_id"])
            scene_gt = meta.get("scene_gt") or {}
            ops = list(scene_gt.get("agent_round0_ops", {}).get(agent_id, []))
            if self.inject_hallucination:
                corrupted = scene_gt.get("corrupted_round0_ops", {}).get(agent_id)
                if corrupted is not None:
                    ops = list(corrupted)
            return json.dumps(
                {"view_summary": f"{agent_id} observed scene landmarks.", "ops": ops},
                indent=2,
            )

        if role == "patch_repair":
            agent_id = str(meta["agent_id"])
            scene_gt = meta.get("scene_gt") or {}
            repair_ops = list(scene_gt.get("agent_repair_ops", {}).get(agent_id, []))
            return json.dumps(
                {"view_summary": f"{agent_id} verified transform after geometric audit.", "ops": repair_ops},
                indent=2,
            )

        if role == "nl_debate_turn":
            agent_id = str(meta["agent_id"])
            scene_gt = meta.get("scene_gt") or {}
            if self.inject_hallucination and agent_id in (scene_gt.get("corrupted_round0_ops") or {}):
                wrong = scene_gt.get("distractor_answer", "B")
                return f"From my viewpoint ({agent_id}), the target appears on the opposite side -> {wrong}."
            ans = scene_gt.get("gt_answer", "A")
            return f"From my viewpoint ({agent_id}), the spatial arrangement points to option {ans}."

        if role == "final_answer":
            scene_gt = meta.get("scene_gt") or {}
            mode = meta.get("mode", "spatial_crdt_full")
            crdt_state = meta.get("crdt_state")
            if crdt_state is not None:
                pred = self._answer_from_crdt_state(crdt_state, scene_gt)
                if pred is not None:
                    return json.dumps({"rationale": "Derived from merged CRDT geometry.", "answer": pred})
            if mode == "single_view":
                ans = scene_gt.get("single_view_answer", scene_gt.get("distractor_answer", "B"))
                return json.dumps({"rationale": "Single-view estimate.", "answer": ans})
            if self.inject_hallucination and mode in ("centralized_concat", "nl_debate"):
                if scene_gt.get("has_conflict", False):
                    ans = scene_gt.get("distractor_answer", "B")
                    return json.dumps({"rationale": "Unresolved multi-view conflict.", "answer": ans})
            ans = scene_gt.get("gt_answer", "A")
            return json.dumps({"rationale": "Consistent multi-view answer.", "answer": ans})

        return json.dumps({"rationale": "Default.", "answer": "A"})

    @staticmethod
    def _answer_from_crdt_state(crdt_state: Any, scene_gt: Dict[str, Any]) -> Optional[str]:
        query = scene_gt.get("geometric_query")
        if not query:
            return None
        positions = crdt_state.canonical_entity_positions()
        sub = crdt_state.resolve_entity_id(query["subject"])
        obj = crdt_state.resolve_entity_id(query["object"])
        if sub in positions and obj in positions:
            sx, sy = positions[sub]
            ox, oy = positions[obj]
            dx, dy = sx - ox, sy - oy
            if abs(dx) >= abs(dy):
                rel = "right_of" if dx > 0 else "left_of"
            else:
                rel = "in_front_of" if dy > 0 else "behind"
            return query.get("relation_to_option", {}).get(rel, scene_gt.get("distractor_answer", "B"))
        return scene_gt.get("distractor_answer", "B")
