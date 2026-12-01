"""Preserve the existing generation path and add text-only next-letter scoring."""
from concurrent.futures import Future
from functools import cached_property

import torch
from spatial_crdt_v2_hf_schema import BatchedSchemaDecoder


def abcd_log_odds(logits, choice_ids):
    """One-vs-rest log odds within A-D, summing single-token variants in log space."""
    values = torch.stack([logits[..., choice_ids[k]].float().logsumexp(-1) for k in "ABCD"], dim=-1)
    return torch.stack([values[..., i] - values[..., [j for j in range(4) if j != i]].logsumexp(-1)
                        for i in range(4)], dim=-1)


class ComparisonDecoder(BatchedSchemaDecoder):
    def score_abcd(self, system, prompt, *, legacy=False):
        future = Future()
        self.queue.put((future, system, prompt, (), (0, "score_abcd_legacy" if legacy else "score_abcd")))
        return future.result()

    @cached_property
    def choice_ids(self):
        tok = self.processor.tokenizer
        choices = {}
        for letter in "ABCD":
            variants = {tuple(tok.encode(p+letter, add_special_tokens=False)) for p in ("", " ", "\n")}
            choices[letter] = sorted(v[0] for v in variants if len(v)==1 and tok.decode(v).strip()==letter)
            if not choices[letter]:
                raise ValueError(f"No single token for {letter}")
        assert len(set.union(*(set(v) for v in choices.values())))==sum(map(len,choices.values()))
        return choices

    @torch.inference_mode()
    def _generate(self, batch, max_tokens, schema):
        if schema not in ("score_abcd", "score_abcd_legacy"):
            return super()._generate(batch, max_tokens, schema)
        prompts = [self.processor.apply_chat_template(
            [{"role":"system","content":system},{"role":"user","content":prompt}],
            tokenize=False, add_generation_prompt=True) for _, system, prompt, _, _ in batch]
        inputs = self.processor(text=prompts, padding=True, return_tensors="pt").to(self.model.device)
        logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1]
        if schema == "score_abcd_legacy":
            probs = logits.float().softmax(-1)
            matrix = torch.stack([probs[:, self.choice_ids[k]].sum(-1) for k in "ABCD"], dim=-1)
        else:
            matrix = abcd_log_odds(logits, self.choice_ids)
        return [dict(zip("ABCD", row)) for row in matrix.cpu().tolist()]
