#!/usr/bin/env python3
"""Verify exact native chat-template span alignment across CP, BFCL, IPI, Inj for Qwen3 & Llama-3.2."""
import json
from pathlib import Path
from transformers import AutoTokenizer
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_native import align_decision_turn, build_event_metadata, render_native_spans

datasets = {
    "cp": "third_party/Contextpollute/data/test_ood_600.jsonl",
    "bfcl": "results/histoflow_v4_slim/data/bfcl_mt_test.jsonl",
    "ipi": "results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_distractor_test.jsonl",
    "inj": "results/histoflow_security_ipi/data/injecagent/injecagent_test.jsonl",
}
models = [
    "models/Qwen3-1.7B",
    "/home/jingyue/icml2027/models/Llama-3.2-3B-Instruct",
]

for mp in models:
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=True, trust_remote_code=True)
    print(f"=== Tokenizer: {mp} ===")
    for dname, dp in datasets.items():
        rows = [json.loads(l) for l in open(dp, encoding="utf-8") if l.strip()][:15]
        ok = 0
        for r in rows:
            msgs, cand = align_decision_turn(r["polluted_context"])
            ids, spans = render_native_spans(tok, msgs, r.get("current_tools") or r.get("tools") or None)
            if ids and len(spans) == len(msgs) and all(spans[i][1] > spans[i][0] for i in cand):
                ok += 1
        print(f"  {dname:5s}: {ok}/{len(rows)} valid native spans (sample0 tok_len={len(ids)}, cand={len(cand)})")
