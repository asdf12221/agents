"""CPU integration smoke only. Look for a live trigger on short validation prompts without tuning."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from run_wed_locator_plus_d5 import WedModel, ARMS, free_kv

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"contextpollute_dual_gate_v3"))
from run_contextpollute_dual_gate_probe import render_chat, infer_is_call_sample


def main():
    args=SimpleNamespace(model="models/Qwen3-4B", cpu_pilot=True, offload_base_kv=True,
        bundle="results/contextpollute_dual_gate_v3_qwen4b/dual_gate_bundle.pt", max_length=0,
        call_threshold=.50, tau=.55, margin=.08, max_masked_units=2,
        delta_pos=-4096., d5_start_layer_frac=.15, gamma_suppress=.85, max_prefix_tokens=36)
    runner=WedModel(args)
    val=[json.loads(l) for l in Path("third_party/Contextpollute/data/val.jsonl").read_text().splitlines()]
    def prompt_size(r):
        return len(render_chat(runner.tokenizer, r["polluted_context"], r.get("current_tools") or r.get("tools"),
                               add_generation_prompt=True))
    # A branch test only. Prefer validation cases that opened the prior OOF gate.
    prior=Path("results/contextpollute_gated_eval_v3_qwen4b/val1121_oof.jsonl")
    candidates=[r for r in val if infer_is_call_sample(r)]
    if prior.exists():
        prev=[json.loads(line) for line in prior.read_text().splitlines()]
        active={x["id"] for x in prev if x["call_gate_open"] and len(x["pred_hard_spans"])==1}
        candidates=[r for r in candidates if r["id"] in active] or candidates
    for r in sorted(candidates,key=prompt_size)[:4]:
        tools=r.get("current_tools") or r.get("tools")
        limit=24
        base,last,selected,trace=runner.prefill(r["polluted_context"],tools,limit)
        print("validation diagnostic",r["id"],"tokens",trace["prompt_tokens"],
              "p_call",round(trace["p_call"],5),"selected",len(selected),flush=True)
        try:
            if not selected:
                continue
            snapshot=[(x.keys.clone(),x.values.clone()) for x in base.layers]
            for arm in ARMS:
                text=runner.decode(base,last,selected,arm,limit)
                assert all(k.equal(x.keys) and v.equal(x.values) for x,(k,v) in zip(base.layers,snapshot))
                print(arm, "returned", len(text), "chars; original KV unchanged",flush=True)
            print("PASS live trigger, 5 arms, shared KV integrity. No score from truncated diagnostic.")
            return
        finally:
            free_kv(base)
    print("No natural trigger in validation diagnostic.")


if __name__=="__main__":
    main()
