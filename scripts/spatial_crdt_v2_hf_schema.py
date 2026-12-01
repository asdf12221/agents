"""Local Qwen3-VL inference with xgrammar and small batches on one GPU."""
from concurrent.futures import Future
from functools import lru_cache
import json
from queue import Empty, Queue
from threading import Thread
from time import monotonic

from PIL import Image
import torch
import xgrammar as xg
from xgrammar.contrib.hf import LogitsProcessor


class BatchedSchemaDecoder:
    def __init__(self, backend, batch_size):
        self.processor, self.model = backend.processor, backend.model
        self.processor.tokenizer.padding_side = "left"
        vocab_size = self.model.get_output_embeddings().weight.shape[0]
        stop = self.model.generation_config.eos_token_id
        self.compiler = xg.GrammarCompiler(xg.TokenizerInfo.from_huggingface(
            self.processor.tokenizer, vocab_size=vocab_size,
            stop_token_ids=stop if isinstance(stop, list) else [stop],
        ))
        self.batch_size = batch_size
        self.queue = Queue()
        self.worker = Thread(target=self._serve, daemon=True)
        self.worker.start()

    def close(self):
        self.queue.put(None)
        self.worker.join()

    def generate(self, system, prompt, images, temperature, max_tokens, schema):
        if temperature != 0:
            raise ValueError("Batched runner only supports greedy decoding")
        future = Future()
        self.queue.put((future, system, prompt, images, (max_tokens, json.dumps(schema))))
        return future.result()

    def _serve(self):
        pending = []
        while True:
            if not pending:
                job = self.queue.get()
                if job is None:
                    return
                pending.append(job)
            deadline = monotonic() + 0.030
            key = pending[0][-1]
            while len(pending) < 2 * self.batch_size and sum(r[-1] == key for r in pending) < self.batch_size:
                try:
                    job = self.queue.get(timeout=max(0, deadline - monotonic()))
                except Empty:
                    break
                if job is None:
                    raise RuntimeError("Decoder shutdown before all evaluations completed")
                pending.append(job)
            batch, remaining = [], []
            for job in pending:
                (batch if len(batch) < self.batch_size and job[-1] == key else remaining).append(job)
            pending = remaining
            try:
                outputs = self._generate(batch, *key)
            except Exception as exc:
                for future, *_ in batch:
                    future.set_exception(exc)
            else:
                for (future, *_), output in zip(batch, outputs, strict=True):
                    future.set_result(output)

    @lru_cache(maxsize=32)
    def _compile(self, schema):
        return self.compiler.compile_json_schema(json.loads(schema)["schema"], any_whitespace=False)

    @torch.inference_mode()
    def _generate(self, batch, max_tokens, schema):
        prompts, images = [], []
        for _, system, prompt, paths, _ in batch:
            group = []
            for path in paths:
                with Image.open(path) as img:
                    group.append(img.convert("RGB"))
            images.extend(group)
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [
                    *({"type": "image", "image": img} for img in group),
                    {"type": "text", "text": prompt},
                ]},
            ]
            prompts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        inputs = self.processor(text=prompts, images=images or None, padding=True, return_tensors="pt").to(self.model.device)
        kwargs = {"max_new_tokens": max_tokens, "do_sample": False}
        if schema != "null":
            kwargs["logits_processor"] = [LogitsProcessor(self._compile(schema))]
        ids = self.model.generate(**inputs, **kwargs)
        decoded = self.processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return [d.strip() for d in decoded]
