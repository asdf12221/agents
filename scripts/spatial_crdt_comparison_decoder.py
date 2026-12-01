"""Preserve the existing generation path and add text-only next-letter scoring."""
from concurrent.futures import Future
from functools import cached_property

import torch
from spatial_crdt_v2_hf_schema import BatchedSchemaDecoder


class ComparisonDecoder(BatchedSchemaDecoder):
    def score_abcd(self, system, prompt):
        future = Future()
        self.queue.put((future, system, prompt, (), (0, "score_abcd")))
        return future.result()

    @cached_property
    def choice_ids(self):
        tok = self.processor.tokenizer
        choices = {}
        for letter in "ABCD":
            variants = {tuple(tok.encode(p+letter, add_special_tokens=False)) for p in ("", " ", "\n")}
            choices[letter] = [v[0] for v in variants if len(v)==1 and tok.decode(v).strip()==letter]
            if not choices[letter]:
                raise ValueError(f"No single token for {letter}")
        assert len(set.union(*(set(v) for v in choices.values())))==sum(map(len,choices.values()))
        return choices

    @torch.inference_mode()
    def _generate(self, batch, max_tokens, schema):
        if schema != "score_abcd":
            return super()._generate(batch, max_tokens, schema)
        prompts = [self.processor.apply_chat_template(
            [{"role":"system","content":system},{"role":"user","content":prompt}],
            tokenize=False, add_generation_prompt=True) for _, system, prompt, _, _ in batch]
        inputs = self.processor(text=prompts, padding=True, return_tensors="pt").to(self.model.device)
        probs = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1].float().softmax(-1)
        matrix = torch.stack([probs[:, self.choice_ids[k]].sum(-1) for k in "ABCD"], dim=-1)
        return [dict(zip("ABCD", row)) for row in matrix.cpu().tolist()]
